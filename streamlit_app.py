"""
Analyseur d'actions — « méthode Buffett » (vidéo Vinley / TotalEnergies)

Entrée : un ticker (ex. TTE.PA, AAPL) ou un ISIN (ex. FR0000120271).
Sortie : une analyse sur ~5 ans en 6 étapes, avec un avis par critère et un avis global.

    1. L'actu            -> résultats récents : combien reste-t-il de bénéfice pour 100 € de ventes ?
    2. La question éthique -> secteur sensible ? (information, non noté : « les chiffres ≠ l'éthique »)
    3. La solidité       -> dette / fonds propres + dividende (rendement, hausse chaque année)
    4. Le cash           -> free cash flow chaque année (pas un bon trimestre : toutes les années)
    5. Les concurrents   -> P/E comparé à celui des concurrents
    6. La vraie valeur   -> DCF (tout le cash futur actualisé), scénarios 0 % / 3 % / 5 % de croissance
    7. Marge de sécurité -> prix d'achat visé = valeur × (1 − 30 %)
    +  « En résumé »     -> une boîte cyclique paraît pas chère quand ses profits sont au plus haut
    +  Banques / assurances -> ROE + valorisation APPROXIMATIVE (P/B justifié + dividende actualisé), signalée « moins fiable »

Lancement :  streamlit run analyse_action.py
Ceci n'est pas un conseil en investissement.
"""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# Constantes
# --------------------------------------------------------------------------------------
ISIN_RE = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")

# Cotations en sous-unités (pence, cents…) : on les ramène à la devise principale.
SUBUNIT = {"GBp": ("GBP", 100.0), "GBX": ("GBP", 100.0), "ZAc": ("ZAR", 100.0), "ILA": ("ILS", 100.0)}
CUR_SYMBOL = {"EUR": "€", "USD": "$", "GBP": "£", "CHF": "CHF", "JPY": "¥", "CAD": "C$", "SEK": "kr", "NOK": "kr", "DKK": "kr"}

CYCLICAL_SECTORS = {"Energy", "Basic Materials", "Industrials", "Consumer Cyclical"}
FINANCIAL_KEYWORDS = ("bank", "insurance", "capital markets", "credit services", "mortgage", "asset management")

# Secteurs « sensibles » (mots-clés Yahoo, en minuscules) -> libellé affiché
ETHICS_FLAGS = [
    (("oil & gas", "thermal coal", "coal"), "énergies fossiles"),
    (("uranium",), "uranium / nucléaire"),
    (("tobacco",), "tabac"),
    (("aerospace & defense",), "défense / armement"),
    (("gambling", "resorts & casinos"), "jeux d'argent"),
    (("wineries", "distilleries", "brewers"), "alcool"),
]

# Seuils de la méthode (modifiables ici)
DE_GOOD, DE_OK = 0.5, 1.0                 # dette / fonds propres : 0,48 = « boîte solide » dans la vidéo
MARGIN_GOOD, MARGIN_OK = 10.0, 4.0        # bénéfice net pour 100 € de ventes
PE_CHEAP, PE_FAIR = 0.85, 1.15            # P/E vs médiane des concurrents
DCF_TERMINAL_GROWTH_CAP = 0.02            # croissance à l'infini plafonnée à 2 %
DCF_YEARS = 10
RISK_FREE, EQUITY_RISK_PREMIUM = 0.03, 0.055

STATUS_LABEL = {
    "good": "✅ Bon",
    "ok": "🟠 Moyen",
    "bad": "❌ Faible",
    "na": "➖ Non évaluable",
    "info": "ℹ️ Info",
}


# --------------------------------------------------------------------------------------
# Modèles de données
# --------------------------------------------------------------------------------------
@dataclass
class Params:
    years: int = 5
    margin_of_safety: float = 0.30
    discount_rate: float | None = None   # None = automatique
    growth_ref: float = 0.03             # scénario de référence (3 % dans la vidéo)
    fcf_base: str = "avg3"               # "last" | "avg3" | "avg5"
    peers_manual: list[str] = field(default_factory=list)


@dataclass
class Peer:
    symbol: str
    name: str
    pe: float | None
    approx: bool = False            # P/E estimé par nos soins (fiche Yahoo indisponible)


@dataclass
class Company:
    symbol: str
    name: str
    sector: str = ""
    industry: str = ""
    industry_key: str = ""
    quote_type: str = "EQUITY"
    currency: str = "EUR"           # devise de cotation
    fin_currency: str = "EUR"       # devise des états financiers
    fx: float | None = 1.0          # 1 unité de fin_currency en devise de cotation
    price: float | None = None
    shares: float | None = None
    market_cap: float | None = None
    beta: float | None = None
    trailing_pe: float | None = None
    annual: pd.DataFrame = field(default_factory=pd.DataFrame)
    quarterly: pd.DataFrame = field(default_factory=pd.DataFrame)
    dividends: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    prices: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    news: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    asof: pd.Timestamp = field(default_factory=pd.Timestamp.now)
    force_financial: bool = False   # case cochée par l'utilisateur quand le secteur n'a pas pu être détecté
    degraded: bool = False          # Yahoo n'a pas renvoyé la fiche détaillée de la société

    @property
    def is_financial(self) -> bool:
        if self.force_financial:
            return True
        ind = (self.industry or "").lower()
        return any(k in ind for k in FINANCIAL_KEYWORDS)


@dataclass
class Criterion:
    key: str
    title: str
    status: str                     # good | ok | bad | na | info
    headline: str
    verdict: str
    block: str | None = None        # "qualite" | "valeur" | None (non noté)
    weight: float = 1.0
    data: dict = field(default_factory=dict)
    details: list = field(default_factory=list)


@dataclass
class Opinion:
    level: str                      # good | ok | bad | na
    title: str
    text: str
    quality: float | None
    valuation: float | None
    buy_price: float | None
    warnings: list = field(default_factory=list)
    buy_price_eur: float | None = None   # prix d'achat visé converti en euros (si cotée dans une autre devise)
    eur_rate: float | None = None        # devise de cotation pour 1 €
    rate_source: str = ""


# --------------------------------------------------------------------------------------
# Formatage (nombres à la française)
# --------------------------------------------------------------------------------------
def _isnum(x) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x)) and np.isfinite(x)


def fnum(x, nd: int = 1) -> str:
    if not _isnum(x):
        return "n/d"
    return f"{x:,.{nd}f}".replace(",", " ").replace(".", ",")


def fmoney(x, cur: str, nd: int = 2) -> str:
    if not _isnum(x):
        return "n/d"
    sym = CUR_SYMBOL.get(cur, cur)
    return f"{fnum(x, nd)} {sym}"


def fbig(x, cur: str = "") -> str:
    """23 000 000 000 -> « 23,0 Md € »."""
    if not _isnum(x):
        return "n/d"
    sym = CUR_SYMBOL.get(cur, cur)
    ax = abs(x)
    if ax >= 1e9:
        s = f"{fnum(x / 1e9, 1)} Md"
    elif ax >= 1e6:
        s = f"{fnum(x / 1e6, 0)} M"
    else:
        s = fnum(x, 0)
    return f"{s} {sym}".strip()


def fpct(x, nd: int = 1) -> str:
    return "n/d" if not _isnum(x) else f"{fnum(x, nd)} %"


def _down(status: str) -> str:
    return {"good": "ok", "ok": "bad"}.get(status, status)


# --------------------------------------------------------------------------------------
# Taux de change officiels (Banque centrale européenne)
# --------------------------------------------------------------------------------------
ECB_URL = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-daily.xml"


def fdate(iso: str) -> str:
    """2026-12-04 -> 04/12/2026."""
    parts = (iso or "").split("-")
    return "/".join(reversed(parts)) if len(parts) == 3 else (iso or "date inconnue")


def parse_ecb_xml(content: bytes) -> dict:
    """Lit le flux « eurofxref-daily » : 1 € = x devise, par date de publication."""
    root = ET.fromstring(content)
    rates, date = {"EUR": 1.0}, ""
    for el in root.iter():
        if "time" in el.attrib and not date:
            date = el.attrib["time"]
        if "currency" in el.attrib and "rate" in el.attrib:
            v = float(el.attrib["rate"])
            if v > 0:
                rates[el.attrib["currency"].upper()] = v
    if len(rates) < 5:
        raise ValueError("Flux BCE inattendu.")
    return {"date": date, "rates": rates, "source": "BCE"}


def fetch_ecb_rates(timeout: float = 8.0) -> dict | None:
    """Taux de référence officiels de la BCE, publiés chaque jour ouvré vers 16 h (heure de Paris).
    Appelé à chaque lancement d'analyse : le week-end ou avant 16 h, c'est le dernier taux publié. None si injoignable."""
    import requests

    for _ in range(2):
        try:
            r = requests.get(ECB_URL, timeout=timeout, headers={"User-Agent": "analyseur-actions"})
            r.raise_for_status()
            return parse_ecb_xml(r.content[:500_000])
        except Exception:
            continue
    return None


def per_eur(cur: str, table: dict | None) -> tuple[float | None, str]:
    """Combien de `cur` pour 1 € ; (taux, source). BCE d'abord, Yahoo (non officiel) en secours."""
    if cur == "EUR":
        return 1.0, "—"
    if table and cur in table["rates"]:
        return table["rates"][cur], f"BCE du {fdate(table['date'])}"
    try:
        import yfinance as yf

        h = yf.Ticker(f"EUR{cur}=X").history(period="5d")
        if h is not None and not h.empty:
            return float(h["Close"].dropna().iloc[-1]), "Yahoo (non officiel)"
    except Exception:
        pass
    return None, ""


def apply_official_rates(c: "Company", table: dict | None) -> tuple["Company", dict | None]:
    """Remplace le taux comptes -> cours par le taux officiel et prépare la conversion en euros du cours.
    Retourne (société, {"rate": devise de cotation pour 1 €, "source": ...} ou None si cotée en euros / taux introuvable)."""
    notes = list(c.notes)
    eur, fx = None, c.fx
    qrate, qsrc = per_eur(c.currency, table)
    if c.currency != "EUR":
        if qrate:
            eur = {"rate": qrate, "source": qsrc}
        else:
            notes.append(f"Taux de change {c.currency}/EUR indisponible : le prix d'achat visé n'est pas converti en euros.")
    if c.fin_currency != c.currency:
        frate, fsrc = per_eur(c.fin_currency, table)
        if frate and qrate:
            fx = qrate / frate           # 1 unité de devise des comptes = qrate/frate unités de devise du cours
            src = fsrc if qsrc == "—" else (qsrc if qsrc == fsrc else f"{fsrc} / {qsrc}")
            notes = [n for n in notes if not n.startswith(("Taux de change", "États financiers en"))]
            notes.append(f"Comptes en {c.fin_currency}, cours en {c.currency} : conversion au taux {src} "
                         f"(1 {c.fin_currency} = {fnum(fx, 4)} {c.currency}).")
    return replace(c, fx=fx, notes=notes), eur


# --------------------------------------------------------------------------------------
# Récupération des données (Yahoo Finance via yfinance)
# --------------------------------------------------------------------------------------
def resolve_symbol(query: str, notes: list) -> str:
    """Ticker ou ISIN -> ticker Yahoo."""
    import yfinance as yf
    from yfinance import utils as yfu

    q = (query or "").strip()
    if not q:
        raise ValueError("Saisis un ticker ou un ISIN.")
    qu = q.upper().replace(" ", "")
    if ISIN_RE.match(qu):
        sym = None
        try:
            quotes = yf.Search(qu, max_results=8, news_count=0, lists_count=0).quotes
            equities = [r for r in quotes if r.get("symbol") and r.get("quoteType", "EQUITY") == "EQUITY"]
            if equities:
                sym = equities[0]["symbol"]
        except Exception:
            sym = None
        if not sym:
            try:
                sym = yfu.get_ticker_by_isin(qu)
            except Exception:
                sym = None
        if not sym:
            raise ValueError(f"ISIN {qu} introuvable sur Yahoo Finance. Essaie avec le ticker (ex. TTE.PA).")
        notes.append(f"ISIN {qu} → ticker {sym}. Si ce n'est pas la bonne place de cotation, saisis directement le ticker voulu.")
        return sym
    return qu


TICKER_RE = re.compile(r"^[A-Z0-9^][A-Z0-9.\-=^]{0,14}$")


def search_companies(query: str, limit: int = 10) -> list[dict] | None:
    """Recherche Yahoo par nom d'entreprise (ou ticker). Retourne les titres trouvés, ou None si la recherche est indisponible."""
    import yfinance as yf

    try:
        quotes = yf.Search(query, max_results=limit, news_count=0, lists_count=0).quotes
    except Exception:
        return None
    out, seen = [], set()
    for r in quotes or []:
        sym = r.get("symbol")
        if not sym or sym in seen:
            continue
        seen.add(sym)
        out.append({"symbol": sym, "name": r.get("longname") or r.get("shortname") or sym,
                    "exchange": r.get("exchDisp") or r.get("exchange") or "", "kind": r.get("quoteType") or "",
                    "sector": r.get("sector") or "", "industry": r.get("industry") or ""})
    return out


def interpret_query(text: str) -> tuple[str, object]:
    """Que veut dire ce que l'utilisateur a saisi ?
    ("symbol", ticker_ou_isin) : analyser directement · ("choices", [sociétés]) : proposer un choix ·
    ("error", message) : rien d'exploitable."""
    t = (text or "").strip()
    compact = t.upper().replace(" ", "")
    if ISIN_RE.match(compact):
        return "symbol", t
    found = search_companies(t)
    tickerish = bool(TICKER_RE.match(compact)) and " " not in t
    if found is None:                                    # recherche Yahoo indisponible
        if tickerish:
            return "symbol", t
        return "error", ("La recherche par nom est momentanément indisponible (Yahoo Finance ne répond pas). "
                         "Réessaie dans une minute ou saisis directement le ticker (ex. TTE.PA).")
    if found and found[0]["symbol"].upper() == compact:   # c'est déjà un ticker exact
        return "symbol", found[0]["symbol"]
    shares = [r for r in found if r["kind"] == "EQUITY"]
    if len(shares) == 1:
        return "symbol", shares[0]["symbol"]
    if shares:
        return "choices", shares
    if any(r["symbol"].upper() == compact for r in found) or tickerish:
        return "symbol", t                               # ticker que la recherche ne connaît pas : on tente tel quel
    return "error", (f"Aucune action trouvée pour « {t} ». Essaie le nom complet (ex. LVMH, Air Liquide), "
                     "le ticker (ex. MC.PA) ou l'ISIN. Les fonds et ETF ne sont pas analysés par cette méthode.")


def _pick(df, *names):
    if df is None or getattr(df, "empty", True):
        return None
    for n in names:
        if n in df.index:
            return pd.to_numeric(df.loc[n], errors="coerce")
    return None


def build_frame(inc, bal, cf, by_year: bool) -> pd.DataFrame:
    """Normalise les états financiers Yahoo en un tableau simple (une ligne par période)."""
    spec = {
        "revenue": (inc, ("TotalRevenue", "OperatingRevenue")),
        "operating_income": (inc, ("OperatingIncome", "EBIT")),
        "net_income": (inc, ("NetIncomeCommonStockholders", "NetIncome")),
        "eps": (inc, ("DilutedEPS", "BasicEPS")),
        "total_debt": (bal, ("TotalDebt",)),
        "cash": (bal, ("CashCashEquivalentsAndShortTermInvestments", "CashAndCashEquivalents")),
        "equity": (bal, ("StockholdersEquity", "CommonStockEquity")),
        "common_equity": (bal, ("CommonStockEquity", "StockholdersEquity")),
        "shares_bs": (bal, ("OrdinarySharesNumber", "ShareIssued")),
        "ocf": (cf, ("OperatingCashFlow",)),
        "capex": (cf, ("CapitalExpenditure",)),
        "fcf": (cf, ("FreeCashFlow",)),
    }
    data = {}
    for key, (df, names) in spec.items():
        s = _pick(df, *names)
        if s is not None:
            s = s.copy()
            s.index = pd.to_datetime(s.index)
            data[key] = s
    if not data:
        return pd.DataFrame()
    frame = pd.DataFrame(data).sort_index().dropna(how="all")
    if "fcf" not in frame.columns or frame["fcf"].isna().all():
        if "ocf" in frame.columns and "capex" in frame.columns:
            frame["fcf"] = frame["ocf"] - frame["capex"].abs()
    if by_year:
        frame["period_end"] = frame.index
        frame.index = frame.index.year
        frame = frame[~frame.index.duplicated(keep="last")]
        frame.index.name = "year"
    return frame


def _stmt(t, name: str, freq: str):
    try:
        df = getattr(t, name)(freq=freq)
        return df if df is not None and not df.empty else None
    except Exception:
        return None


def _parse_news(raw) -> list:
    out = []
    for item in raw or []:
        try:
            content = item.get("content", item)
            title = content.get("title")
            url = (content.get("canonicalUrl") or {}).get("url") or content.get("link") or item.get("link")
            src = (content.get("provider") or {}).get("displayName") or content.get("publisher") or ""
            date = content.get("pubDate") or content.get("displayTime") or ""
            if title:
                out.append({"title": title, "url": url, "source": src, "date": str(date)[:10]})
        except Exception:
            continue
    return out[:6]


def _get_info(t) -> dict:
    """Fiche société Yahoo, avec une 2e tentative : sur un serveur en ligne, Yahoo la refuse souvent."""
    import time

    for attempt in range(2):
        try:
            info = t.get_info() or {}
            if len(info) >= 5:
                return info
        except Exception:
            pass
        if attempt == 0:
            time.sleep(1.5)
    return {}


def _fast(t, key: str):
    """Donnée de secours via fast_info (autre point d'accès Yahoo, plus fiable) ; None si indisponible."""
    try:
        v = t.fast_info[key]
        return v if v is not None else None
    except Exception:
        return None


def _history_currency(t):
    try:
        return (t.get_history_metadata() or {}).get("currency")
    except Exception:
        return None


def _search_profile(symbol: str) -> dict:
    """Nom / secteur / industrie via la recherche Yahoo (secours quand la fiche société est refusée)."""
    try:
        import yfinance as yf

        for q in yf.Search(symbol, max_results=8, news_count=0, lists_count=0).quotes:
            if str(q.get("symbol", "")).upper() == symbol.upper():
                return q
    except Exception:
        pass
    return {}


def _industry_key(industry: str) -> str:
    """« Oil & Gas Integrated » -> « oil-gas-integrated » (clé d'industrie Yahoo)."""
    return re.sub(r"[^a-z0-9]+", "-", (industry or "").lower().replace("&", " ")).strip("-")


def fetch_company(query: str, years: int = 5) -> Company:
    import yfinance as yf

    notes: list = []
    symbol = resolve_symbol(query, notes)
    t = yf.Ticker(symbol)

    info = _get_info(t)
    degraded = len(info) < 5
    if degraded:
        notes.append("Yahoo n'a pas renvoyé la fiche détaillée de cette société (fréquent depuis un serveur en ligne). "
                     "Nom, secteur, capitalisation ou concurrents peuvent manquer : clique de nouveau sur Analyser dans une minute pour réessayer.")

    # Prix (5 ans de cours pour le graphique et le P/E historique)
    prices = pd.Series(dtype=float)
    try:
        h = t.history(period=f"{max(years, 1)}y", auto_adjust=False)
        if h is not None and not h.empty:
            prices = h["Close"].dropna()
            prices.index = pd.to_datetime(prices.index).tz_localize(None)
    except Exception:
        pass
    if prices.empty and not info.get("currentPrice") and not info.get("regularMarketPrice"):
        raise ValueError(
            f"Aucune donnée pour « {symbol} ». Vérifie le ticker : les places européennes ont un suffixe "
            "(.PA Paris, .DE Xetra, .AS Amsterdam, .MI Milan, .L Londres…). Tu peux aussi saisir l'ISIN."
        )

    currency = info.get("currency") or _fast(t, "currency") or _history_currency(t)
    if not currency:
        currency = "EUR"
        notes.append("Devise de cotation inconnue : supposée en euros.")
    price = (info.get("currentPrice") or info.get("regularMarketPrice") or (float(prices.iloc[-1]) if not prices.empty else None)
             or _fast(t, "lastPrice"))
    div_scale = 1.0
    if currency in SUBUNIT:
        currency, div_scale = SUBUNIT[currency]
        if price is not None:
            price = price / div_scale
        prices = prices / div_scale
    fin_currency = info.get("financialCurrency")
    if not fin_currency:
        fin_currency = currency
        if degraded:
            notes.append("Devise des comptes inconnue : supposée identique à celle du cours. À vérifier "
                         "(par exemple TotalEnergies publie ses comptes en dollars) : une erreur fausserait la valorisation.")

    fx = 1.0
    if fin_currency != currency:
        fx = None
        try:
            fh = yf.Ticker(f"{fin_currency}{currency}=X").history(period="5d")
            if fh is not None and not fh.empty:
                fx = float(fh["Close"].dropna().iloc[-1])
                notes.append(f"États financiers en {fin_currency}, cours en {currency} : conversion nécessaire.")
        except Exception:
            fx = None
        if fx is None:
            notes.append(f"Taux de change {fin_currency}/{currency} indisponible : valorisation par action impossible.")

    # États financiers annuels / trimestriels
    inc = _stmt(t, "get_income_stmt", "yearly")
    bal = _stmt(t, "get_balance_sheet", "yearly")
    cf = _stmt(t, "get_cashflow", "yearly")
    annual = build_frame(inc, bal, cf, by_year=True)
    if not annual.empty:
        annual = annual.tail(years)
    if len(annual) < years:
        notes.append(f"Yahoo ne fournit que {len(annual)} exercice(s) annuel(s) (au lieu de {years}) : l'historique est plus court que prévu.")
    qinc = _stmt(t, "get_income_stmt", "quarterly")
    quarterly = build_frame(qinc, None, None, by_year=False)

    # Dividendes
    divs = pd.Series(dtype=float)
    try:
        d = t.get_dividends()
        if d is not None and len(d):
            divs = d.copy() / div_scale
            divs.index = pd.to_datetime(divs.index).tz_localize(None)
    except Exception:
        pass

    # Actualité
    try:
        news = _parse_news(t.get_news(count=6))
    except Exception:
        news = []

    shares = info.get("sharesOutstanding") or info.get("impliedSharesOutstanding") or _fast(t, "shares")
    mcap = info.get("marketCap") or _fast(t, "marketCap")
    if not shares and mcap and price:
        shares = mcap / price
    if not shares and not annual.empty and "shares_bs" in annual.columns and annual["shares_bs"].notna().any():
        shares = float(annual["shares_bs"].dropna().iloc[-1])   # dernier recours : nombre d'actions du bilan
    if not mcap and shares and price:
        mcap = shares * price

    profile = {} if (info.get("sector") and info.get("industry")) else _search_profile(symbol)
    sector = info.get("sector") or profile.get("sector") or profile.get("sectorDisp") or ""
    industry = info.get("industry") or profile.get("industry") or profile.get("industryDisp") or ""
    name = info.get("longName") or info.get("shortName") or profile.get("longname") or profile.get("shortname") or symbol
    if degraded and not industry:
        notes.append("Secteur inconnu : la détection banque / assurance ne peut pas fonctionner. "
                     "Si c'est une banque, coche « Traiter comme banque / assurance » dans la barre latérale.")

    return Company(
        symbol=symbol,
        name=name,
        sector=sector,
        industry=industry,
        industry_key=info.get("industryKey") or _industry_key(industry),
        quote_type=info.get("quoteType") or "EQUITY",
        currency=currency,
        fin_currency=fin_currency,
        fx=fx,
        price=price,
        shares=shares,
        market_cap=mcap,
        beta=info.get("beta"),
        trailing_pe=info.get("trailingPE"),
        annual=annual,
        quarterly=quarterly,
        dividends=divs,
        prices=prices,
        news=news,
        notes=notes,
        asof=pd.Timestamp.now(),
        degraded=degraded,
    )


# Listes de secours (grandes sociétés connues) quand Yahoo ne fournit pas la liste des concurrents.
# Clé = industrie Yahoo (slug) ; les tickers inexistants ou sans P/E sont simplement ignorés.
PEER_LISTS = {
    "oil-gas-integrated": "XOM CVX SHEL.L BP.L ENI.MI EQNR.OL REP.MC TTE.PA",
    "oil-gas-e-p": "COP EOG OXY DVN FANG APA",
    "oil-gas-refining-marketing": "VLO MPC PSX",
    "banks-diversified": "JPM BAC C WFC HSBA.L BNP.PA GLE.PA ACA.PA SAN.MC BBVA.MC INGA.AS UCG.MI DBK.DE",
    "banks-regional": "USB PNC TFC FITB KEY RF HBAN",
    "insurance-diversified": "CS.PA ALV.DE ZURN.SW G.MI BRK-B AIG",
    "insurance-life": "MET PRU AFL CS.PA G.MI",
    "insurance-property-casualty": "CB TRV ALL PGR MUV2.DE",
    "asset-management": "BLK BX KKR BAM",
    "luxury-goods": "MC.PA RMS.PA KER.PA CFR.SW",
    "apparel-manufacturing": "NKE ADS.DE PUM.DE RMS.PA MC.PA",
    "consumer-electronics": "AAPL SONY 005930.KS",
    "software-infrastructure": "MSFT ORCL ADBE CRM NOW PANW",
    "software-application": "SAP.DE ADBE CRM INTU DSY.PA WDAY",
    "semiconductors": "NVDA TSM AVGO AMD ASML.AS INTC QCOM",
    "internet-content-information": "GOOGL META",
    "internet-retail": "AMZN BABA EBAY ETSY",
    "auto-manufacturers": "TM TSLA F GM STLA RNO.PA VOW3.DE BMW.DE MBG.DE",
    "drug-manufacturers-general": "LLY JNJ MRK PFE ABBV AZN.L NVS SAN.PA GSK.L",
    "biotechnology": "AMGN GILD VRTX REGN",
    "medical-devices": "MDT SYK BSX ABT",
    "utilities-regulated-electric": "NEE DUK SO IBE.MC ENEL.MI ENGI.PA",
    "utilities-diversified": "ENGI.PA VIE.PA SRE",
    "telecom-services": "VZ T TMUS ORA.PA DTE.DE TEF.MC VOD.L",
    "grocery-stores": "WMT COST KR CA.PA AD.AS TSCO.L",
    "discount-stores": "WMT COST TGT DG",
    "aerospace-defense": "RTX LMT BA GD AIR.PA SAF.PA HO.PA BA.L",
    "beverages-non-alcoholic": "KO PEP KDP",
    "beverages-wineries-distilleries": "RI.PA DGE.L BF-B STZ",
    "beverages-brewers": "BUD ABI.BR HEIA.AS",
    "specialty-chemicals": "LIN APD SHW ECL AI.PA SY1.DE",
    "building-materials": "SGO.PA HOLN.SW CRH HEI.DE",
    "engineering-construction": "DG.PA ACS.MC FER.MC",
    "packaged-foods": "NESN.SW MDLZ GIS BN.PA K",
    "household-personal-products": "PG OR.PA ULVR.L CL KMB",
    "restaurants": "MCD SBUX CMG YUM",
    "railroads": "UNP CSX NSC",
    "airlines": "DAL UAL LUV AF.PA LHA.DE",
    "steel": "NUE STLD MT.AS",
    "gold": "NEM GOLD AEM",
    "reit-diversified": "WPC VICI",
    "specialty-retail": "HD LOW TJX",
}
SECTOR_PEER_LISTS = {
    "Energy": PEER_LISTS["oil-gas-integrated"],
    "Financial Services": PEER_LISTS["banks-diversified"],
    "Technology": "AAPL MSFT NVDA SAP.DE ASML.AS ORCL",
    "Healthcare": PEER_LISTS["drug-manufacturers-general"],
    "Consumer Defensive": "PG KO PEP NESN.SW BN.PA OR.PA",
    "Consumer Cyclical": "AMZN TSLA MC.PA HD MCD NKE",
    "Industrials": "CAT HON GE SU.PA SIE.DE AIR.PA",
    "Utilities": PEER_LISTS["utilities-regulated-electric"],
    "Communication Services": "GOOGL META NFLX DIS VZ ORA.PA",
    "Basic Materials": "LIN BHP RIO.L AI.PA SGO.PA",
    "Real Estate": "PLD AMT EQIX O",
}


def _estimate_pe(t) -> float | None:
    """P/E de secours quand la fiche Yahoo est refusée : cours (fast_info) ÷ bénéfice par action du dernier exercice.
    Approximatif si la devise des comptes diffère de celle du cours."""
    px = _fast(t, "lastPrice")
    cur = _fast(t, "currency")
    if not _isnum(px) or px <= 0:
        return None
    if cur in SUBUNIT:
        px = px / SUBUNIT[cur][1]
    try:
        inc = t.get_income_stmt(freq="yearly")
    except Exception:
        return None
    eps = _pick(inc, "DilutedEPS", "BasicEPS")
    if eps is None:
        return None
    eps = eps.dropna()
    if eps.empty:
        return None
    last = float(eps.sort_index().iloc[-1])
    return float(px) / last if last > 0 else None


def fetch_peers(symbol: str, name: str, industry_key: str, manual: tuple = (), max_peers: int = 6,
                sector: str = "") -> tuple[list[Peer], str]:
    """Concurrents : saisie manuelle, sinon industrie Yahoo, sinon liste intégrée (industrie puis secteur).
    Le P/E vient de la fiche Yahoo, sinon il est estimé (cours ÷ bénéfice par action)."""
    import yfinance as yf

    syms = [x.strip().upper() for x in manual if x and x.strip()]
    sources: list[tuple[str, list[str]]] = []
    if syms:
        sources.append(("manuelle", syms))
    else:
        if industry_key:
            try:
                top = yf.Industry(industry_key).top_companies
                found = [x for x in top.index.tolist() if x != symbol][: max_peers + 3] if top is not None else []
                if found:
                    sources.append((f"auto (industrie Yahoo « {industry_key} »)", found))
            except Exception:
                pass
            if industry_key in PEER_LISTS:
                sources.append((f"liste intégrée (industrie « {industry_key} »)", PEER_LISTS[industry_key].split()))
        if sector in SECTOR_PEER_LISTS:
            sources.append((f"liste intégrée (secteur « {sector} »)", SECTOR_PEER_LISTS[sector].split()))
    if not sources:
        return [], "aucune"

    def one(sym: str):
        try:
            t = yf.Ticker(sym)
            try:
                inf = t.get_info() or {}
            except Exception:
                inf = {}
            if len(inf) < 5:
                inf = {}
            nm = inf.get("longName") or inf.get("shortName") or sym
            if nm == name or sym == symbol:      # même société (autre place de cotation)
                return None
            pe = inf.get("trailingPE")
            if not _isnum(pe):
                eps, px = inf.get("trailingEps"), inf.get("currentPrice") or inf.get("regularMarketPrice")
                pe = px / eps if _isnum(eps) and eps > 0 and _isnum(px) else None
            approx = False
            if not _isnum(pe):
                pe, approx = _estimate_pe(t), True
            return Peer(sym, nm, float(pe) if _isnum(pe) and 0 < pe < 200 else None, approx and _isnum(pe))
        except Exception:
            return None

    peers: list[Peer] = []
    used: list[str] = []
    seen = {symbol}
    for origin_i, group in sources:
        group = [x for x in group if x not in seen][: max_peers + 3]
        seen.update(group)
        with ThreadPoolExecutor(max_workers=6) as ex:
            got = [p for p in ex.map(one, group) if p]
        peers += got
        used.append(origin_i)
        if len([p for p in peers if p.pe]) >= 3 or syms:
            break
    ok = [p for p in peers if p.pe]
    peers = ok[:max_peers] if ok else peers[:max_peers]
    origin = " + ".join(used)
    if any(p.approx for p in peers):
        origin += " ; P/E estimé (~) pour certains"
    return peers, origin


# --------------------------------------------------------------------------------------
# Valorisation (DCF)
# --------------------------------------------------------------------------------------
def auto_discount_rate(beta: float | None) -> float:
    """Coût du capital simple : taux sans risque + bêta × prime de risque, borné entre 9 % et 11 %
    (la vidéo utilise 9,62 % pour TotalEnergies ; un plancher élevé garde le calcul prudent)."""
    b = beta if _isnum(beta) else 1.0
    return float(min(max(RISK_FREE + b * EQUITY_RISK_PREMIUM, 0.09), 0.11))


def dcf_per_share(base_fcf: float, net_debt: float, shares: float, r: float, g: float,
                  years: int = DCF_YEARS, terminal_cap: float = DCF_TERMINAL_GROWTH_CAP) -> float | None:
    """Valeur par action : FCF qui croît de g pendant `years` ans, puis croissance min(g, 2 %) à l'infini."""
    tg = min(g, terminal_cap)
    if r <= tg or not shares:
        return None
    pv, f = 0.0, base_fcf
    for t in range(1, years + 1):
        f *= 1 + g
        pv += f / (1 + r) ** t
    pv += f * (1 + tg) / (r - tg) / (1 + r) ** years
    return (pv - net_debt) / shares


def _roe_series(c: Company) -> pd.Series:
    """ROE par exercice (fraction) = résultat net / fonds propres ordinaires."""
    a = c.annual
    col = "common_equity" if "common_equity" in a.columns else "equity"
    if a.empty or col not in a.columns or "net_income" not in a.columns:
        return pd.Series(dtype=float)
    d = a[[col, "net_income"]].dropna()
    return (d["net_income"] / d[col].where(d[col] > 0)).dropna()


def compute_bank_valuation(c: Company, p: Params) -> dict:
    """Valorisation APPROXIMATIVE d'une banque / assurance (le DCF sur free cash flow ne s'y applique pas).

    1) P/B justifié : valeur = valeur comptable par action × (ROE − g) / (r − g)
    2) Dividende actualisé : valeur = dividende × (1 + g) / (r − g)
    Valeur de référence = moyenne des méthodes disponibles ; g plafonné à 2 %.
    """
    out: dict = {"ok": False, "reason": "", "method": "bank"}
    a = c.annual
    if a.empty or not c.shares or not c.price or c.fx is None:
        out["reason"] = "Fonds propres, nombre d'actions, prix ou taux de change indisponible."
        return out
    roes = _roe_series(c)
    col = "common_equity" if "common_equity" in a.columns else "equity"
    if roes.empty:
        out["reason"] = "ROE non calculable (résultat net ou fonds propres indisponibles)."
        return out
    roe = float({"last": roes.iloc[-1], "avg3": roes.tail(3).mean(), "avg5": roes.mean()}[p.fcf_base])
    equity = float(a[col].dropna().iloc[-1]) * c.fx
    bvps = equity / c.shares
    r = p.discount_rate if p.discount_rate else auto_discount_rate(c.beta)
    g = min(p.growth_ref, DCF_TERMINAL_GROWTH_CAP)
    if r <= g or bvps <= 0:
        out["reason"] = "Fonds propres négatifs ou coût du capital trop proche de la croissance : calcul impossible."
        return out
    pb_just = (roe - g) / (r - g)
    methods = {}
    if pb_just > 0:
        methods["Valeur comptable × P/B justifié"] = bvps * pb_just
    by_year = _complete_year_dividends(c)
    if not by_year.empty and float(by_year.iloc[-1]) > 0:
        methods["Dividende actualisé"] = float(by_year.iloc[-1]) * (1 + g) / (r - g)
    if not methods:
        out["reason"] = f"ROE normalisé ({fpct(roe * 100)}) inférieur à la croissance supposée et pas de dividende : aucune valeur positive."
        return out
    ref = float(np.mean(list(methods.values())))
    out.update(ok=True, ref=ref, buy_price=ref * (1 - p.margin_of_safety), r=r, g=g, roe=roe, bvps=bvps,
               pb_just=pb_just, pb_now=c.price / bvps, methods=methods, scenarios={}, base=None, net_debt=None)
    return out


def compute_valuation(c: Company, p: Params) -> dict:
    if c.is_financial:
        return compute_bank_valuation(c, p)
    out: dict = {"ok": False, "reason": ""}
    a = c.annual
    if a.empty or "fcf" not in a.columns or a["fcf"].dropna().empty:
        out["reason"] = "Free cash flow indisponible chez Yahoo pour cette société."
        return out
    if c.fx is None or not c.shares or not c.price:
        out["reason"] = "Nombre d'actions, prix ou taux de change indisponible."
        return out

    fcf = a["fcf"].dropna()
    base_raw = {"last": fcf.iloc[-1], "avg3": fcf.tail(3).mean(), "avg5": fcf.mean()}[p.fcf_base]
    base = float(base_raw) * c.fx
    if base <= 0:
        out["reason"] = f"Le free cash flow de base est négatif ({fbig(base, c.currency)}) : pas de DCF possible."
        return out

    r = p.discount_rate if p.discount_rate else auto_discount_rate(c.beta)
    debt = float(a["total_debt"].dropna().iloc[-1]) if "total_debt" in a.columns and a["total_debt"].notna().any() else 0.0
    cash = float(a["cash"].dropna().iloc[-1]) if "cash" in a.columns and a["cash"].notna().any() else 0.0
    net_debt = (debt - cash) * c.fx

    growths = sorted({0.0, 0.03, 0.05, round(p.growth_ref, 4)})
    scen = {g: dcf_per_share(base, net_debt, c.shares, r, g) for g in growths}
    ref = scen[round(p.growth_ref, 4)]
    if ref is None or ref <= 0:
        out["reason"] = "La dette nette dépasse la valeur des flux futurs : valeur par action nulle ou négative."
        return out
    out.update(ok=True, base=base, r=r, net_debt=net_debt, scenarios=scen, ref=ref,
               buy_price=ref * (1 - p.margin_of_safety), reason="")
    return out


# --------------------------------------------------------------------------------------
# Les critères
# --------------------------------------------------------------------------------------
def crit_profitability(c: Company, p: Params) -> Criterion:
    key, title = "actu", "1 · L'actu — que reste-t-il de bénéfice ?"
    a = c.annual
    if a.empty or "revenue" not in a.columns or "net_income" not in a.columns:
        return Criterion(key, title, "na", "n/d", "Chiffre d'affaires ou résultat net indisponible.", "qualite", 1.0)
    m = (a["net_income"] / a["revenue"] * 100).dropna()
    mo = (a["operating_income"] / a["revenue"] * 100).dropna() if "operating_income" in a.columns else pd.Series(dtype=float)
    if m.empty:
        return Criterion(key, title, "na", "n/d", "Marge nette non calculable.", "qualite", 1.0)
    latest, yr = float(m.iloc[-1]), int(m.index[-1])
    status = "good" if latest >= MARGIN_GOOD else "ok" if latest >= MARGIN_OK else "bad"
    level = {"good": "solide", "ok": "correcte", "bad": "faible"}[status]
    parts = [f"Sur 100 € de ventes, il reste {fnum(latest)} € de bénéfice net (exercice {yr}) : marge {level}."]
    prev_avg = float(m.iloc[:-1].mean()) if len(m) > 1 else None
    if prev_avg is not None:
        d = latest - prev_avg
        word = "au-dessus" if d >= 0 else "en dessous"
        parts.append(f"C'est {fnum(abs(d))} pt {word} de la moyenne des exercices précédents ({fnum(prev_avg)} €).")
        if d <= -3:
            status = _down(status)
            parts.append("Dégradation marquée : avis abaissé d'un cran.")
    # Dynamique récente : dernier trimestre vs même trimestre un an plus tôt
    qd = None
    q = c.quarterly
    if not q.empty and {"revenue", "net_income"} <= set(q.columns) and len(q.dropna(subset=["revenue", "net_income"])) >= 5:
        qm = (q["net_income"] / q["revenue"] * 100).dropna()
        qd = float(qm.iloc[-1] - qm.iloc[-5])
        parts.append(f"Dernier trimestre : {fnum(float(qm.iloc[-1]))} € pour 100 € de ventes, contre {fnum(float(qm.iloc[-5]))} € un an plus tôt.")
    return Criterion(key, title, status, f"{fnum(latest)} € / 100 € de ventes", " ".join(parts), "qualite", 1.0,
                     data={"net_margin": m, "op_margin": mo, "quarter_delta": qd})


def crit_ethics(c: Company, p: Params) -> Criterion:
    key, title = "ethique", "2 · La question éthique"
    ind = (c.industry or "").lower()
    hits = [label for kws, label in ETHICS_FLAGS if any(k in ind for k in kws)]
    sector_txt = " / ".join(x for x in (c.sector, c.industry) if x) or "secteur inconnu"
    if hits:
        txt = (f"Secteur : {sector_txt}. Point sensible détecté : {', '.join(hits)}. "
               "Pas illégal, c'est le marché… mais les chiffres ≠ l'éthique : à toi de voir si tu es à l'aise avec cette entreprise.")
        head = f"Secteur sensible : {', '.join(hits)}"
    else:
        txt = (f"Secteur : {sector_txt}. Aucun secteur sensible détecté automatiquement. "
               "Vérifie quand même controverses, gouvernance et pratiques de l'entreprise : l'outil ne peut pas les juger.")
        head = "Aucun secteur sensible détecté"
    return Criterion(key, title, "info", head, txt, None, 0.0)


def crit_debt(c: Company, p: Params) -> Criterion:
    key, title = "dette", "3a · La solidité — dette"
    a = c.annual
    if c.is_financial:
        return Criterion(key, title, "na", "n/a", "Banque / assurance : le ratio dette / fonds propres n'est pas pertinent (le bilan est leur métier).", "qualite", 1.5)
    if a.empty or "total_debt" not in a.columns or "equity" not in a.columns:
        return Criterion(key, title, "na", "n/d", "Dette ou fonds propres indisponibles.", "qualite", 1.5)
    d = a[["total_debt", "equity"]].dropna()
    if d.empty:
        return Criterion(key, title, "na", "n/d", "Dette ou fonds propres indisponibles.", "qualite", 1.5)
    de = d["total_debt"] / d["equity"].where(d["equity"] > 0)
    last_equity = float(d["equity"].iloc[-1])
    if last_equity <= 0:
        return Criterion(key, title, "bad", "fonds propres ≤ 0",
                         "Les fonds propres sont nuls ou négatifs : la structure financière est fragile.", "qualite", 1.5, data={"de": de})
    latest = float(de.iloc[-1])
    status = "good" if latest <= DE_GOOD else "ok" if latest <= DE_OK else "bad"
    label = {"good": "boîte solide", "ok": "endettement correct, à surveiller", "bad": "endettement élevé"}[status]
    txt = f"{fnum(latest * 100, 0)} € de dettes pour 100 € de fonds propres (D/E = {fnum(latest, 2)}) : {label}."
    valid = de.dropna()
    if len(valid) > 1:
        first = float(valid.iloc[0])
        trend = "en baisse" if latest < first - 0.05 else "en hausse" if latest > first + 0.05 else "stable"
        txt += f" Sur la période, le ratio est {trend} ({fnum(first, 2)} → {fnum(latest, 2)})."
    return Criterion(key, title, status, f"D/E {fnum(latest, 2)}", txt, "qualite", 1.5, data={"de": de})


def crit_roe(c: Company, p: Params) -> Criterion:
    key, title = "roe", "3c · La solidité — rentabilité des fonds propres (ROE)"
    roes = _roe_series(c) * 100
    if roes.empty:
        return Criterion(key, title, "na", "n/d", "ROE non calculable : résultat net ou fonds propres indisponibles.", "qualite", 1.5)
    last, mean_ = float(roes.iloc[-1]), float(roes.mean())
    status = "good" if mean_ >= 10 else "ok" if mean_ >= 6 else "bad"
    coe = auto_discount_rate(c.beta) * 100
    txt = (f"Pour 100 € de fonds propres, la banque gagne en moyenne {fnum(mean_)} € par an (dernier exercice : {fnum(last)} €). "
           f"Repère : au-dessus du coût des fonds propres (≈ {fnum(coe, 0)} %), elle crée de la valeur ; en dessous, elle en détruit.")
    return Criterion(key, title, status, f"ROE moyen {fnum(mean_)} %", txt, "qualite", 1.5, data={"roe": roes})


def _complete_year_dividends(c: Company) -> pd.Series:
    if c.dividends is None or c.dividends.empty:
        return pd.Series(dtype=float)
    by_year = c.dividends.groupby(c.dividends.index.year).sum()
    return by_year[by_year.index < c.asof.year].tail(6)


def crit_dividend(c: Company, p: Params) -> Criterion:
    key, title = "dividende", "3b · La solidité — dividende"
    by_year = _complete_year_dividends(c)
    ttm = float(c.dividends[c.dividends.index > c.asof - pd.Timedelta(days=365)].sum()) if len(c.dividends) else 0.0
    recent = float(c.dividends[c.dividends.index > c.asof - pd.Timedelta(days=400)].sum()) if len(c.dividends) else 0.0
    paid_before = float(by_year.sum()) > 0 if not by_year.empty else False
    if recent <= 0 and paid_before:
        return Criterion(key, title, "bad", "dividende suspendu",
                         "L'entreprise versait un dividende mais n'en a plus versé depuis plus d'un an : dividende suspendu ou supprimé, "
                         "signal d'alerte.", "qualite", 1.0, data={"by_year": by_year})
    if by_year.empty or ttm <= 0 or not c.price:
        return Criterion(key, title, "na", "pas de dividende",
                         "Aucun dividende versé sur les 12 derniers mois : critère neutre (ni bonus, ni malus).", "qualite", 1.0)
    yld = ttm / c.price * 100
    n_tr = len(by_year) - 1
    if n_tr < 1:
        return Criterion(key, title, "na", f"rendement {fnum(yld)} %",
                         f"Rendement {fnum(yld)} % mais historique de dividendes trop court pour juger la régularité.", "qualite", 1.0)
    ch = by_year.pct_change().dropna()
    raises, cuts = int((ch > 0.005).sum()), int((ch < -0.05).sum())
    cagr = float((by_year.iloc[-1] / by_year.iloc[0]) ** (1 / n_tr) - 1) * 100 if by_year.iloc[0] > 0 else None
    if cuts > 0:
        status = "bad"
    elif raises == n_tr or (cagr is not None and cagr >= 3):
        status = "good"
    else:
        status = "ok"
    parts = [f"Rendement {fnum(yld)} % par an."]
    parts.append(f"Dividende en hausse {raises} année(s) sur {n_tr}" + (f", baisse {cuts} fois" if cuts else "") +
                 (f", croissance moyenne {fnum(cagr)} % par an." if cagr is not None else "."))
    # Le dividende est-il couvert par le free cash flow ?
    payout = None
    a = c.annual
    if c.shares and c.fx and not a.empty and "fcf" in a.columns and a["fcf"].notna().any():
        fcf_last = float(a["fcf"].dropna().iloc[-1]) * c.fx
        if fcf_last > 0:
            payout = float(by_year.iloc[-1]) * c.shares / fcf_last * 100
            parts.append(f"Dividende ≈ {fnum(payout, 0)} % du free cash flow.")
            if payout > 100 and status == "good":
                status = "ok"
                parts.append("Il dépasse le cash généré : avis abaissé d'un cran (durabilité).")
    if cuts:
        parts.append("Une baisse du dividende est un signal d'alerte.")
    return Criterion(key, title, status, f"rendement {fnum(yld)} %", " ".join(parts), "qualite", 1.0,
                     data={"by_year": by_year, "yield": yld, "cagr": cagr, "payout": payout})


def crit_cash(c: Company, p: Params) -> Criterion:
    key, title = "cash", "4 · Le cash — free cash flow chaque année"
    a = c.annual
    if c.is_financial:
        return Criterion(key, title, "na", "n/a", "Banque / assurance : le free cash flow n'est pas pertinent.", "qualite", 1.5)
    if a.empty or "fcf" not in a.columns or a["fcf"].dropna().empty:
        return Criterion(key, title, "na", "n/d", "Free cash flow indisponible.", "qualite", 1.5)
    f = a["fcf"].dropna()
    fx = c.fx if c.fx else 1.0
    cur = c.currency if c.fx else c.fin_currency
    fd = f * fx
    n, pos = len(f), int((f > 0).sum())
    last, mean_ = float(f.iloc[-1]), float(f.mean())
    if last <= 0 or (n >= 3 and n - pos >= 2):
        status = "bad"
    elif pos == n and last >= 0.8 * mean_:
        status = "good"
    else:
        status = "ok"
    parts = [f"Free cash flow positif {pos} année(s) sur {n} (dernier : {fbig(float(fd.iloc[-1]), cur)} en {int(f.index[-1])})."]
    if n > 1:
        peak_year = int(f.idxmax())
        parts.append(f"Maximum en {peak_year} ({fbig(float(fd.max()), cur)}) ; dernière année à {fnum(last / float(f.max()) * 100, 0)} % de ce pic.")
    if c.market_cap and c.market_cap > 0 and fx:
        parts.append(f"Rendement FCF ≈ {fnum(float(fd.iloc[-1]) / c.market_cap * 100)} % de la capitalisation.")
    msg = {"good": "Le cash tombe de façon régulière : bon signe.",
           "ok": "Du cash, mais en retrait ou irrégulier : à surveiller.",
           "bad": "Le cash est insuffisant ou négatif : les profits ne se transforment pas assez en liquidités."}[status]
    parts.append(msg + " (Ce qui compte : pas un bon trimestre, mais toutes les années.)")
    return Criterion(key, title, status, f"{pos}/{n} années positives", " ".join(parts), "qualite", 1.5,
                     data={"fcf": fd, "currency": cur})


def _own_pe_history(c: Company) -> pd.Series:
    a, px = c.annual, c.prices
    if a.empty or px.empty or "eps" not in a.columns or "period_end" not in a.columns or not c.fx:
        return pd.Series(dtype=float)
    out = {}
    for yr, row in a.iterrows():
        eps = row.get("eps")
        if not _isnum(eps) or eps <= 0:
            continue
        sub = px.loc[:row["period_end"]]
        if sub.empty:
            continue
        out[int(yr)] = float(sub.iloc[-1]) / (float(eps) * c.fx)
    return pd.Series(out, dtype=float)


def current_pe(c: Company) -> float | None:
    if _isnum(c.trailing_pe) and c.trailing_pe > 0:
        return float(c.trailing_pe)
    a = c.annual
    if c.price and c.fx and not a.empty and "eps" in a.columns and a["eps"].notna().any():
        eps = float(a["eps"].dropna().iloc[-1]) * c.fx
        if eps > 0:
            return c.price / eps
    return None


def crit_peers(c: Company, p: Params, peers: list[Peer], origin: str = "") -> Criterion:
    key, title = "concurrents", "5 · Les concurrents — est-elle chère ?"
    pe = current_pe(c)
    if pe is None:
        return Criterion(key, title, "na", "P/E n/d", "Pas de bénéfice positif : le P/E n'est pas calculable (entreprise déficitaire).", "valeur", 1.0)
    valid = [x for x in peers if x.pe and 0 < x.pe < 200]
    hist = _own_pe_history(c)
    parts = [f"P/E = {fnum(pe)} : il faut {fnum(pe, 0)} ans de bénéfices pour récupérer ta mise."]
    status, med = "na", None
    if len(valid) >= 2:
        med = float(np.median([x.pe for x in valid]))
        ratio = pe / med
        status = "good" if ratio <= PE_CHEAP else "ok" if ratio <= PE_FAIR else "bad"
        word = {"good": "moins chère", "ok": "au même niveau", "bad": "plus chère"}[status]
        parts.append(f"Médiane des concurrents : {fnum(med)} → la société est {word} que ses pairs ({fnum((ratio - 1) * 100, 0)} %).")
    elif not peers:
        parts.append("Aucun concurrent n'a pu être récupéré (Yahoo Finance bloque parfois ces requêtes, surtout depuis un serveur en ligne). "
                     "Clique de nouveau sur Analyser dans une minute, ou saisis 2 à 5 tickers dans « Concurrents » (barre latérale), ex. SHEL.L, XOM, BP.L.")
    else:
        parts.append(f"{len(peers)} concurrent(s) trouvé(s) mais moins de 2 avec un P/E exploitable : comparaison impossible. "
                     "Saisis des tickers dans « Concurrents » (barre latérale) ou réessaie dans une minute.")
    if any(x.approx for x in valid):
        parts.append("Les P/E marqués « ~ » sont estimés (cours ÷ bénéfice par action du dernier exercice) car Yahoo n'a pas fourni la fiche détaillée.")
    if len(hist) >= 2:
        h = float(hist.mean())
        parts.append(f"Son propre P/E moyen sur la période : {fnum(h)}.")
    parts.append("Attention : un P/E bas peut être trompeur si les profits sont exceptionnels (voir « En résumé »), "
                 "et un P/E de pair gonflé par des bénéfices temporairement faibles fausse la comparaison.")
    return Criterion(key, title, status, f"P/E {fnum(pe)}", " ".join(parts), "valeur", 1.0,
                     data={"pe": pe, "peers": valid, "median": med, "hist": hist, "origin": origin})


BANK_WARNING = ("⚠️ Calcul moins fiable : méthode simplifiée pour banque / assurance, à prendre comme un ordre de grandeur, "
                "pas comme une valeur précise.")


def _crit_dcf_bank(c: Company, p: Params, val: dict) -> Criterion:
    key, title = "vraie_valeur", "6 · La vraie valeur — méthode banques (⚠️ moins fiable)"
    if not val.get("ok"):
        return Criterion(key, title, "na", "n/d", f"{val.get('reason', 'Valorisation indisponible.')} {BANK_WARNING}", "valeur", 1.0)
    ref, price, cur = val["ref"], c.price, c.currency
    upside = ref / price - 1
    status = "good" if upside >= 0.15 else "ok" if upside >= -0.10 else "bad"
    txt = (f"{BANK_WARNING} Valeur de référence ≈ {fmoney(ref, cur)} (moyenne de {len(val['methods'])} méthode(s)), "
           f"contre un cours de {fmoney(price, cur)} ({'+' if upside >= 0 else ''}{fnum(upside * 100, 0)} % de potentiel). "
           f"Hypothèses : ROE normalisé {fpct(val['roe'] * 100)}, coût des fonds propres {fpct(val['r'] * 100)}, croissance {fpct(val['g'] * 100, 0)}. "
           f"Le cours vaut {fnum(val['pb_now'], 2)}× la valeur comptable (justifié : {fnum(val['pb_just'], 2)}×).")
    lines = [f"{k} → {fmoney(v, cur)}" for k, v in val["methods"].items()]
    return Criterion(key, title, status, f"valeur ≈ {fmoney(ref, cur, 0)} (approx.)", txt, "valeur", 1.0,
                     data={"methods": val["methods"], "scenarios": {}, "price": price, "ref": ref, "r": val["r"]}, details=lines)


def crit_dcf(c: Company, p: Params, val: dict) -> Criterion:
    if c.is_financial:
        return _crit_dcf_bank(c, p, val)
    key, title = "vraie_valeur", "6 · La vraie valeur — DCF"
    if not val.get("ok"):
        return Criterion(key, title, "na", "n/d", val.get("reason", "DCF indisponible."), "valeur", 2.0)
    ref, price, cur = val["ref"], c.price, c.currency
    upside = ref / price - 1
    status = "good" if upside >= 0.15 else "ok" if upside >= -0.10 else "bad"
    s = val["scenarios"]
    lines = [f"{fnum(g * 100, 0)} % de croissance/an → {fmoney(v, cur)}" for g, v in s.items() if v is not None]
    txt = (f"Valeur = tout le cash que l'entreprise va gagner dans le futur, ramené à aujourd'hui (coût du capital {fnum(val['r'] * 100)} %, "
           f"FCF de base {fbig(val['base'], cur)}). Scénario de référence ({fnum(p.growth_ref * 100, 0)} %/an) : {fmoney(ref, cur)}, "
           f"contre un cours de {fmoney(price, cur)} ({'+' if upside >= 0 else ''}{fnum(upside * 100, 0)} % de potentiel).")
    return Criterion(key, title, status, f"valeur ≈ {fmoney(ref, cur, 0)}", txt, "valeur", 2.0,
                     data={"scenarios": s, "price": price, "ref": ref, "r": val["r"], "base": val["base"]}, details=lines)


def crit_mos(c: Company, p: Params, val: dict, eur: dict | None = None) -> Criterion:
    key, title = "marge", f"7 · Marge de sécurité ({fnum(p.margin_of_safety * 100, 0)} %)"
    bank = val.get("method") == "bank"
    w = 1.0 if bank else 2.0
    if not val.get("ok"):
        return Criterion(key, title, "na", "n/d", "Sans valeur intrinsèque, pas de prix d'achat visé.", "valeur", w)
    buy, price, cur = val["buy_price"], c.price, c.currency
    gap = price / buy - 1
    status = "good" if price <= buy else "ok" if price <= buy * 1.15 else "bad"
    if status == "good":
        txt = f"Le cours ({fmoney(price, cur)}) est sous le prix d'achat visé ({fmoney(buy, cur)}) : la marge de sécurité est là."
    elif status == "ok":
        txt = f"Le cours ({fmoney(price, cur)}) est proche du prix d'achat visé ({fmoney(buy, cur)}, +{fnum(gap * 100, 0)} %) : presque là."
    else:
        txt = (f"Prix d'achat visé : {fmoney(val['ref'], cur)} × (1 − {fnum(p.margin_of_safety * 100, 0)} %) = {fmoney(buy, cur)}. "
               f"Le cours est {fnum(gap * 100, 0)} % au-dessus : sans marge de sécurité, tu paies le prix fort.")
    head = f"achat visé {fmoney(buy, cur, 0)}"
    if eur and eur.get("rate") and cur != "EUR":
        in_eur = buy / eur["rate"]
        txt += f" Soit ≈ {fmoney(in_eur, 'EUR')} (taux {eur['source']} : 1 € = {fnum(eur['rate'], 4)} {cur})."
        head += f" ≈ {fmoney(in_eur, 'EUR', 0)}"
    if bank:
        txt += " ⚠️ Prix issu d'une méthode approximative pour banque : à considérer comme un ordre de grandeur."
    return Criterion(key, title, status, head + (" (approx.)" if bank else ""), txt, "valeur", w,
                     data={"buy": buy, "price": price, "ref": val["ref"]})


def crit_peak(c: Company, p: Params) -> Criterion:
    key, title = "resume", "En résumé — profits au plus haut ?"
    a = c.annual
    if a.empty or "net_income" not in a.columns or a["net_income"].dropna().shape[0] < 3:
        return Criterion(key, title, "na", "n/d", "Moins de 3 exercices : impossible de juger si les profits sont au plus haut.", None, 0.0)
    ni = a["net_income"].dropna()
    latest, others = float(ni.iloc[-1]), ni.iloc[:-1]
    med = float(others.median())
    is_peak = latest >= float(ni.max()) and med > 0 and latest >= 1.3 * med
    cyclical = c.sector in CYCLICAL_SECTORS
    if is_peak and cyclical:
        status = "bad"
        txt = (f"Résultat net {fbig(latest, c.fin_currency)}, plus haut de la période et {fnum(latest / med, 1)}× la médiane des autres années, "
               f"dans un secteur cyclique ({c.sector}). Une boîte cyclique a l'air pas chère quand ses profits sont au plus haut : "
               "le P/E est trompeur, base-toi sur le cash moyen.")
    elif is_peak:
        status = "ok"
        txt = (f"Résultat net {fbig(latest, c.fin_currency)}, plus haut de la période ({fnum(latest / med, 1)}× la médiane des autres années). "
               "Vérifie que cette hausse est durable et pas ponctuelle.")
    else:
        status = "good"
        txt = "Les profits ne sont pas à un sommet exceptionnel par rapport au reste de la période : le P/E actuel est plus fiable."
    return Criterion(key, title, status, "pic de profits" if is_peak else "pas de pic", txt, None, 0.0,
                     data={"net_income": ni, "is_peak": is_peak, "cyclical": cyclical})


def crit_price(c: Company, p: Params) -> Criterion:
    key, title = "cours", "Contexte — le cours sur 5 ans"
    px = c.prices
    if px.empty:
        return Criterion(key, title, "na", "n/d", "Historique de cours indisponible.", None, 0.0)
    last = float(px.iloc[-1])
    perf = (last / float(px.iloc[0]) - 1) * 100
    dd = (last / float(px.max()) - 1) * 100
    sma = px.rolling(200).mean()
    parts = [f"Performance sur la période : {'+' if perf >= 0 else ''}{fnum(perf, 0)} % (hors dividendes)."]
    parts.append(f"{fnum(abs(dd), 0)} % sous le plus haut." if dd < -0.5 else "Au plus haut de la période.")
    if sma.notna().any():
        above = last >= float(sma.dropna().iloc[-1])
        parts.append("Au-dessus de sa moyenne 200 jours." if above else "Sous sa moyenne 200 jours.")
    return Criterion(key, title, "info", f"{'+' if perf >= 0 else ''}{fnum(perf, 0)} % sur la période", " ".join(parts), None, 0.0,
                     data={"prices": px, "sma": sma})


# --------------------------------------------------------------------------------------
# Prix de vente et niveaux de résistance / support (analyse technique simple)
# --------------------------------------------------------------------------------------
LEVEL_TOL = 0.025          # niveaux à moins de 2,5 % l'un de l'autre = une même zone
PIVOT_WEEKS = 6            # un sommet / creux = extrême sur ±6 semaines
SELL_PREMIUM = 0.15        # « zone de survalorisation » : valeur estimée + 15 %
FIB_RATIOS = (0.382, 0.5, 0.618)


def find_pivots(px: pd.Series, weeks: int = PIVOT_WEEKS) -> tuple[list[tuple], list[tuple]]:
    """Sommets et creux de cours hebdomadaires : (date, prix). Les `weeks` dernières semaines ne comptent pas (pas assez de recul)."""
    w = px.resample("W-FRI").last().dropna()
    if len(w) < 2 * weeks + 1:
        return [], []
    win = 2 * weeks + 1
    hi = w.where(w == w.rolling(win, center=True, min_periods=win).max())
    lo = w.where(w == w.rolling(win, center=True, min_periods=win).min())
    return [(d, float(v)) for d, v in hi.dropna().items()], [(d, float(v)) for d, v in lo.dropna().items()]


def _cluster(points: list[dict], tol: float = LEVEL_TOL) -> list[dict]:
    """Regroupe les repères proches (en %) en zones ; le score additionne leurs poids, les libellés se cumulent (confluence)."""
    zones: list[dict] = []
    for pt in sorted(points, key=lambda x: x["price"]):
        z = zones[-1] if zones else None
        if z and pt["price"] <= z["mean"] * (1 + tol):
            z["items"].append(pt)
            z["mean"] = float(np.mean([i["price"] for i in z["items"]]))
        else:
            zones.append({"mean": pt["price"], "items": [pt]})
    out = []
    for z in zones:
        labels = []
        for i in z["items"]:
            if i["label"] not in labels:
                labels.append(i["label"])
        pivots = [i for i in z["items"] if i["label"].startswith(("sommet", "creux"))]
        if len(pivots) >= 2:
            labels = [l for l in labels if not l.startswith(("sommet", "creux"))]
            labels.insert(0, f"{'sommet' if pivots[0]['label'].startswith('sommet') else 'creux'} touché {len(pivots)} fois")
        out.append({"price": z["mean"], "score": float(sum(i["weight"] for i in z["items"])), "labels": labels,
                    "last": max((i["date"] for i in z["items"] if i.get("date") is not None), default=None)})
    return out


def _strength(score: float) -> str:
    return "forte" if score >= 4 else "moyenne" if score >= 2 else "faible"


def compute_levels(c: Company, p: Params, val: dict, criteria: list[Criterion], eur: dict | None = None) -> dict:
    """Niveaux de prix autour du cours (résistances au-dessus, supports en dessous) et repères de prix de vente.
    Rien de ceci n'est noté : c'est une aide à la décision, pas une prévision."""
    px = c.prices.dropna() if c.prices is not None else pd.Series(dtype=float)
    if len(px) < 120 or not c.price:
        return {"ok": False, "reason": "Historique de cours insuffisant pour repérer des niveaux (il faut au moins 6 mois)."}
    price = float(c.price)
    last_date = px.index[-1]
    year = px[px.index > last_date - pd.Timedelta(days=365)]
    hi52, lo52 = float(year.max()), float(year.min())
    hi_all, lo_all = float(px.max()), float(px.min())
    ma50 = float(px.tail(50).mean()) if len(px) >= 50 else None
    ma200 = float(px.tail(200).mean()) if len(px) >= 200 else None

    pts: list[dict] = []
    highs, lows = find_pivots(px)
    pts += [{"price": v, "weight": 1.0, "label": "sommet passé", "date": d} for d, v in highs]
    pts += [{"price": v, "weight": 1.0, "label": "creux passé", "date": d} for d, v in lows]
    pts.append({"price": hi52, "weight": 2.0, "label": "plus haut 52 sem.", "date": year.idxmax()})
    pts.append({"price": lo52, "weight": 2.0, "label": "plus bas 52 sem.", "date": year.idxmin()})
    if hi_all > hi52 * 1.01:
        pts.append({"price": hi_all, "weight": 2.0, "label": f"plus haut sur {max(1, round((last_date - px.index[0]).days / 365))} ans", "date": px.idxmax()})
    if lo_all < lo52 * 0.99:
        pts.append({"price": lo_all, "weight": 2.0, "label": f"plus bas sur {max(1, round((last_date - px.index[0]).days / 365))} ans", "date": px.idxmin()})
    if ma50:
        pts.append({"price": ma50, "weight": 1.0, "label": "moyenne 50 j", "date": None})
    if ma200:
        pts.append({"price": ma200, "weight": 1.5, "label": "moyenne 200 j", "date": None})
    if hi52 > lo52 * 1.1:
        for r in FIB_RATIOS:
            pts.append({"price": hi52 - r * (hi52 - lo52), "weight": 1.0, "label": f"Fibonacci {fnum(r * 100, 1)} %", "date": None})

    zones = _cluster(pts)
    res, sup = [], []
    for z in zones:
        gap = z["price"] / price - 1
        if gap > 0.01:
            res.append({**z, "pct": gap * 100})
        elif gap < -0.01:
            sup.append({**z, "pct": gap * 100})
    res.sort(key=lambda z: z["price"])
    sup.sort(key=lambda z: -z["price"])
    # on garde d'abord les zones solides ; les repères isolés ne complètent que s'il en manque
    def pick(zs, n=4):
        solid = [z for z in zs if z["score"] >= 2][:n]
        return solid if len(solid) >= 2 else zs[:n]
    res, sup = pick(res), pick(sup)
    projections = []
    if not res:                                           # cours à son plus haut : aucune résistance passée
        rng = hi52 - lo52
        for r, lab in ((1.272, "projection Fibonacci 127,2 %"), (1.618, "projection Fibonacci 161,8 %")):
            lvl = lo52 + r * rng
            if lvl > price * 1.01:
                projections.append({"price": lvl, "score": 1.0, "labels": [lab + " (zone inexplorée, spéculatif)"], "pct": (lvl / price - 1) * 100, "last": None})

    # --- repères de prix de vente
    targets: list[dict] = []
    first_res = next((z for z in res if z["score"] >= 2), res[0] if res else None)
    if first_res:
        targets.append({"label": "Résistance technique la plus proche", "price": first_res["price"], "kind": "technique",
                        "why": "Zone où le cours a déjà buté : une partie des investisseurs vend à ce niveau."})
    elif projections:
        targets.append({"label": "Projection technique (cours à son plus haut)", "price": projections[0]["price"], "kind": "technique",
                        "why": "Pas de résistance passée à ce prix : repère théorique, à prendre avec prudence."})
    if val.get("ok") and val.get("ref"):
        ref = float(val["ref"])
        tag = " (approx.)" if c.is_financial else ""
        targets.append({"label": f"Valeur estimée{tag}", "price": ref, "kind": "fondamental",
                        "why": "Prix « raisonnable » selon la méthode de la vidéo. Au-dessus, tu paies plus que ce que l'entreprise devrait rapporter."})
        targets.append({"label": f"Zone de survalorisation (valeur + {fnum(SELL_PREMIUM * 100, 0)} %)", "price": ref * (1 + SELL_PREMIUM), "kind": "fondamental",
                        "why": "Le prix dépasse nettement la valeur estimée : zone où beaucoup d'investisseurs « value » allègent ou vendent."})
    peers_cr = next((x for x in criteria if x.key == "concurrents"), None)
    pe_now = peers_cr.data.get("pe") if peers_cr and peers_cr.data else None
    if pe_now:
        med = peers_cr.data.get("median")
        if med:
            targets.append({"label": "Au P/E médian des concurrents", "price": price * float(med) / float(pe_now), "kind": "relatif",
                            "why": "Prix si l'action se payait autant que ses concurrents pour chaque euro de bénéfice (à bénéfice constant)."})
        hist = peers_cr.data.get("hist")
        if hist is not None and len(hist) >= 2:
            targets.append({"label": "Au P/E moyen de son historique", "price": price * float(hist.mean()) / float(pe_now), "kind": "relatif",
                            "why": "Prix si l'action retrouvait le niveau de valorisation qu'elle a eu en moyenne sur la période."})
    for t in targets:
        t["pct"] = (t["price"] / price - 1) * 100
        t["eur"] = t["price"] / eur["rate"] if eur and eur.get("rate") and c.currency != "EUR" else None
    targets.sort(key=lambda t: t["price"])
    above = [t for t in targets if t["pct"] > 0.5]

    # --- lecture simple
    reading = []
    near_res = res[0] if res else None
    near_sup = sup[0] if sup else None
    if near_res:
        reading.append(f"La résistance la plus proche est à {fmoney(near_res['price'], c.currency)} ({'+' if near_res['pct'] >= 0 else ''}{fnum(near_res['pct'], 1)} %).")
    else:
        reading.append("Le cours est à son plus haut de la période : aucune résistance passée au-dessus (zone inexplorée).")
    if near_sup:
        reading.append(f"Le support le plus proche est à {fmoney(near_sup['price'], c.currency)} ({fnum(near_sup['pct'], 1)} %) : "
                       "si le cours passe franchement dessous, la tendance se dégrade.")
    if ma200:
        reading.append("Le cours est au-dessus de sa moyenne 200 jours (tendance de fond haussière)." if price >= ma200
                       else "Le cours est sous sa moyenne 200 jours (tendance de fond baissière).")
    fundamentals = [t for t in targets if t["kind"] == "fondamental"]
    if fundamentals and price > fundamentals[0]["price"]:
        reading.append("⚠️ Le cours dépasse déjà la valeur estimée : d'un point de vue « Buffett », la prudence s'impose avant d'acheter plus.")
    if not above:
        reading.append("Tous les repères calculés sont sous le cours actuel : il n'y a pas de cible de vente au-dessus, mais le prix est déjà élevé par rapport à eux.")
    else:
        reading.append(f"{len(above)} repère(s) de vente au-dessus du cours, de {fmoney(above[0]['price'], c.currency)} à {fmoney(above[-1]['price'], c.currency)}.")
    return {"ok": True, "price": price, "resistances": res, "supports": sup, "projections": projections, "targets": targets,
            "ma50": ma50, "ma200": ma200, "hi52": hi52, "lo52": lo52, "reading": reading, "currency": c.currency,
            "buy_price": val.get("buy_price") if val.get("ok") else None, "ref": val.get("ref") if val.get("ok") else None}


CONFLUENCE_TOL = 0.08      # résistance forte à moins de 8 % de la valeur estimée = les deux méthodes concordent


def best_sale_price(lv: dict, c: Company, eur: dict | None = None, buy_price: float | None = None) -> dict:
    """Le « meilleur » prix de vente estimé, en croisant la valeur estimée (fondamental) et les résistances (technique).
    Règle : 1) valeur estimée au-dessus du cours + résistance forte proche (±8 %) → on vise cette résistance (concordance) ;
    2) valeur estimée seule → on vise la valeur estimée, avec un palier prudent à la première résistance forte rencontrée ;
    3) pas de valeur estimée → première résistance forte ; 4) cours déjà au-dessus de la valeur estimée → pas de cible fondamentale."""
    if not lv or not lv.get("ok"):
        return {"ok": False, "reason": lv.get("reason", "Niveaux indisponibles.") if lv else "Niveaux indisponibles."}
    price = lv["price"]
    strong = [z for z in lv["resistances"] if z["score"] >= 2]
    ref = lv.get("ref")
    target = prudent = ambitious = None
    mode, why = "", ""
    if ref and ref > price * 1.005:
        near = [z for z in strong if abs(z["price"] / ref - 1) <= CONFLUENCE_TOL]
        in_the_way = [z for z in strong if price * 1.005 < z["price"] < ref * (1 - CONFLUENCE_TOL)]
        if near:
            z = min(near, key=lambda z: abs(z["price"] / ref - 1))
            target, mode = z["price"], "concordance"
            why = (f"La valeur estimée ({fmoney(ref, c.currency, 0)}) et une résistance {_strength(z['score'])} "
                   f"({' + '.join(z['labels'])}) se trouvent au même endroit : c'est le prix de vente le mieux étayé.")
        else:
            target, mode = ref, "fondamental"
            why = f"Valeur estimée par l'analyse ({fmoney(ref, c.currency, 0)}) : au-delà, tu paies plus que ce que l'entreprise devrait rapporter."
        prudent = in_the_way[0]["price"] if in_the_way else None
        if prudent:
            why += f" Une résistance {_strength(in_the_way[0]['score'])} à {fmoney(prudent, c.currency, 0)} peut freiner la hausse avant : vendre par paliers est plus prudent."
        ambitious = ref * (1 + SELL_PREMIUM)
        if ambitious <= target * 1.005:
            ambitious = None
    elif strong or lv.get("projections"):
        z = strong[0] if strong else lv["projections"][0]
        target = z["price"]
        mode = "technique"
        if ref:
            why = ("Le cours dépasse déjà la valeur estimée : plus de cible « fondamentale ». Le seul repère au-dessus est technique "
                   f"({' + '.join(z['labels'])}) — à considérer comme une sortie prudente, pas comme un objectif.")
        else:
            why = f"Valeur estimée indisponible : on se base uniquement sur la première résistance ({' + '.join(z['labels'])})."
    else:
        return {"ok": False, "reason": ("Le cours dépasse déjà la valeur estimée et aucune résistance n'est détectée au-dessus : "
                                        "aucun prix de vente à viser, la prudence s'impose.") if ref else "Aucun repère de vente exploitable."}
    if prudent and prudent >= target:
        prudent = None
    res = {"ok": True, "price": target, "mode": mode, "why": why, "prudent": prudent, "ambitious": ambitious,
           "gain_pct": (target / price - 1) * 100, "gain_per_1000": 1000 * (target / price - 1), "current": price, "currency": c.currency}
    res["eur"] = target / eur["rate"] if eur and eur.get("rate") and c.currency != "EUR" else None
    if prudent:
        res["prudent_pct"] = (prudent / price - 1) * 100
    if ambitious:
        res["ambitious_pct"] = (ambitious / price - 1) * 100
    if buy_price:
        res["vs_buy_pct"] = (target / buy_price - 1) * 100
    return res


# --------------------------------------------------------------------------------------
# Avis global
# --------------------------------------------------------------------------------------
POINTS = {"good": 2, "ok": 1, "bad": 0}


def block_score(criteria: list[Criterion], block: str) -> float | None:
    num = den = 0.0
    for cr in criteria:
        if cr.block == block and cr.status in POINTS:
            num += cr.weight * POINTS[cr.status]
            den += cr.weight * 2
    return None if den == 0 else num / den * 100


def _global_opinion(c: Company, criteria: list[Criterion], val: dict, p: Params) -> Opinion:
    q, v = block_score(criteria, "qualite"), block_score(criteria, "valeur")
    by = {cr.key: cr for cr in criteria}
    buy = val.get("buy_price") if val.get("ok") else None
    warnings = list(c.notes)
    peak = by.get("resume")
    peak_bad = bool(peak and peak.status == "bad")
    if peak_bad:
        warnings.append("Profits au plus haut dans un secteur cyclique : ne te fie pas au P/E.")
    if c.is_financial:
        warnings.append("Banque / assurance : dette et cash non applicables. La valorisation utilise une méthode simplifiée, "
                        "moins fiable : le prix d'achat visé est un ordre de grandeur.")
    if c.quote_type not in ("EQUITY", ""):
        warnings.append(f"Ce titre est de type « {c.quote_type} » : la méthode est conçue pour des actions d'entreprises.")
    n_scored = sum(1 for cr in criteria if cr.status in POINTS)
    if n_scored < 4:
        warnings.append(f"Seulement {n_scored} critère(s) évaluable(s) : avis peu fiable.")

    target = f" Prix d'achat visé avec {fnum(p.margin_of_safety * 100, 0)} % de marge de sécurité : {fmoney(buy, c.currency)}." if buy else ""

    if q is None:
        return Opinion("na", "Avis impossible", "Pas assez de données pour juger la qualité de l'entreprise.", q, v, buy, warnings)
    strong, mid = q >= 65, q >= 40
    cheap = v is not None and v >= 65
    if not mid:
        level, title = "bad", "À éviter selon cette méthode"
        text = "L'entreprise ne passe pas les filtres de solidité et de cash."
        if cheap:
            text += " Elle semble bon marché, mais méfie-toi du piège : bon marché ≠ bonne affaire quand les fondamentaux sont fragiles."
    elif strong and cheap:
        level, title = "good", "Bonne boîte, à un prix intéressant"
        text = "Qualité solide et prix sous la valeur estimée avec marge de sécurité : le profil que recherche la méthode Buffett."
    elif strong and v is None:
        level, title = "ok", "Bonne boîte, valorisation non évaluable"
        text = "Qualité solide, mais pas de valeur intrinsèque calculable : évalue le prix par toi-même."
    elif strong:
        level, title = "ok", "Bonne boîte, mais pas au bon prix"
        text = "Qualité solide, mais le cours n'offre pas la marge de sécurité visée : patience."
    elif cheap:
        level, title = "ok", "Prix attractif, qualité moyenne"
        text = "La valorisation est intéressante mais les fondamentaux sont moyens : à creuser avant toute décision."
    else:
        level, title = "bad", "Peu attractive pour l'instant"
        text = "Qualité moyenne et prix sans marge de sécurité."
    if peak_bad and level == "good":
        level, title = "ok", "Attention : profits au plus haut"
        text = "Qualité et prix semblent bons, mais les profits sont à un pic dans un secteur cyclique : le prix peut être un mirage."
    return Opinion(level, title, text + target, q, v, buy, warnings)


def global_opinion(c: Company, criteria: list[Criterion], val: dict, p: Params, eur: dict | None = None) -> Opinion:
    op = _global_opinion(c, criteria, val, p)
    if eur and eur.get("rate") and op.buy_price:
        op = replace(op, buy_price_eur=op.buy_price / eur["rate"], eur_rate=eur["rate"], rate_source=eur["source"])
    return op


def analyze(c: Company, p: Params, peers: list[Peer], peers_origin: str = "",
            eur: dict | None = None) -> tuple[list[Criterion], dict, Opinion]:
    val = compute_valuation(c, p)
    criteria = [
        crit_profitability(c, p),
        crit_ethics(c, p),
        crit_debt(c, p),
        *([crit_roe(c, p)] if c.is_financial else []),
        crit_dividend(c, p),
        crit_cash(c, p),
        crit_peers(c, p, peers, peers_origin),
        crit_dcf(c, p, val),
        crit_mos(c, p, val, eur),
        crit_peak(c, p),
        crit_price(c, p),
    ]
    return criteria, val, global_opinion(c, criteria, val, p, eur)


# --------------------------------------------------------------------------------------
# Pédagogie : explications pour débutants (une fiche par critère + lexique)
# --------------------------------------------------------------------------------------
# Chaque fiche : quoi (c'est quoi ?), pourquoi (pourquoi ça compte), lire (comment lire le résultat),
# sens (ce que veut dire l'avis : good / ok / bad), piege (à se méfier), termes (mots à connaître).
EXPLAIN = {
    "actu": {
        "quoi": "On regarde combien l'entreprise garde de bénéfice une fois TOUTES ses dépenses payées (salaires, matières, impôts, intérêts…). "
                "C'est la « marge nette » : le bénéfice qui reste pour 100 € de ventes.",
        "pourquoi": "Deux entreprises qui vendent autant peuvent gagner très différemment. Une marge élevée et stable montre que l'entreprise sait "
                    "bien vendre et bien gérer ses coûts. Une marge qui s'effondre est un signal d'alerte, même si les ventes progressent.",
        "lire": f"À partir de {fnum(MARGIN_GOOD, 0)} € de bénéfice pour 100 € de ventes : bon. Entre {fnum(MARGIN_OK, 0)} et {fnum(MARGIN_GOOD, 0)} € : moyen. "
                f"Sous {fnum(MARGIN_OK, 0)} € : faible. On compare aussi à la moyenne des années précédentes et au dernier trimestre.",
        "sens": {"good": "L'entreprise garde une bonne part de ce qu'elle vend : son activité est rentable.",
                 "ok": "L'entreprise gagne de l'argent, mais la marge est modeste : peu de coussin si les coûts montent.",
                 "bad": "Il reste très peu (ou rien) sur chaque 100 € vendus : l'activité est fragile ou en difficulté."},
        "piege": "Les « bons » niveaux dépendent du métier : un supermarché vit avec 2-3 %, un éditeur de logiciels peut dépasser 20 %. "
                 "Compare surtout l'évolution dans le temps.",
        "termes": ["Chiffre d'affaires", "Résultat net", "Marge nette", "Exercice", "Trimestre"],
    },
    "ethique": {
        "quoi": "Un simple repérage : l'application signale si le secteur de l'entreprise est souvent jugé controversé (énergies fossiles, armement, tabac, jeux d'argent…).",
        "pourquoi": "Les chiffres ne disent rien de la morale. Une entreprise peut être très rentable et ne pas correspondre à tes valeurs. "
                    "C'est à toi de décider, c'est pourquoi ce point n'est pas noté.",
        "lire": "Pas de note : c'est une information. « Aucun secteur sensible détecté » veut seulement dire que les mots-clés du secteur ne correspondent à aucune liste, pas que l'entreprise est irréprochable.",
        "sens": {"info": "Information seulement : à toi de juger si ça te convient."},
        "piege": "La détection est automatique et repose sur le secteur Yahoo : fais tes propres recherches sur les pratiques de l'entreprise.",
        "termes": ["Secteur"],
    },
    "dette": {
        "quoi": "On compare ce que l'entreprise doit (ses dettes) à ce qui lui appartient vraiment (ses fonds propres). "
                "C'est le ratio dette / fonds propres, appelé « D/E ». Image : une maison achetée 100 000 € avec 50 000 € d'apport et 50 000 € de prêt a un D/E de 1.",
        "pourquoi": "Une entreprise très endettée doit rembourser quoi qu'il arrive, même quand ses affaires vont mal. Une entreprise peu endettée résiste mieux aux crises.",
        "lire": f"D/E sous {fnum(DE_GOOD, 1)} : solide. Entre {fnum(DE_GOOD, 1)} et {fnum(DE_OK, 1)} : correct mais à surveiller. Au-dessus de {fnum(DE_OK, 1)} : endettement élevé. "
                "Dans la vidéo, 0,48 est présenté comme « solide ». On regarde aussi si le ratio baisse ou monte sur 5 ans.",
        "sens": {"good": "Les dettes sont petites par rapport aux fonds propres : l'entreprise a de la marge de manœuvre.",
                 "ok": "L'endettement est acceptable, mais il faut surveiller qu'il n'augmente pas.",
                 "bad": "Les dettes pèsent lourd : en cas de coup dur, l'entreprise peut avoir du mal à suivre."},
        "piege": "Certains secteurs (immobilier, services publics) vivent normalement avec plus de dettes. Pour les banques et assurances, ce ratio n'a pas de sens : il est ignoré.",
        "termes": ["Dette", "Fonds propres", "D/E (dette / fonds propres)", "Banque / assurance"],
    },
    "dividende": {
        "quoi": "Le dividende est la part des bénéfices que l'entreprise verse à ses actionnaires, en argent. "
                "Le « rendement » est ce dividende annuel rapporté au prix de l'action (4,5 % = 4,50 € par an pour 100 € investis).",
        "pourquoi": "Un dividende versé chaque année, et qui augmente, montre que l'entreprise gagne vraiment de l'argent et qu'elle est confiante. "
                    "Un dividende réduit ou supprimé est un signal d'alerte.",
        "lire": "Bon : le dividende augmente d'année en année (ou d'au moins 3 % par an en moyenne). Moyen : versé mais irrégulier. "
                "Faible : baisse nette ou dividende suspendu. Sans dividende : critère neutre, ni bonus ni malus.",
        "sens": {"good": "Dividende régulier et en hausse : l'entreprise partage ses profits de façon durable.",
                 "ok": "Dividende versé, mais sans progression claire.",
                 "bad": "Dividende réduit ou supprimé : l'entreprise a peut-être des difficultés."},
        "piege": "Un rendement très élevé n'est pas forcément une bonne nouvelle : il peut venir d'un cours qui s'est effondré. Regarde la régularité, pas seulement le pourcentage.",
        "termes": ["Dividende", "Rendement du dividende"],
    },
    "roe": {
        "quoi": "Le ROE mesure combien l'entreprise gagne chaque année pour 100 € de fonds propres. Pour les banques et assurances, c'est LE critère de solidité, "
                "à la place de la dette (leur métier consiste justement à manier de la dette).",
        "pourquoi": "Un ROE élevé veut dire que chaque euro investi par les actionnaires est bien utilisé. Il doit dépasser le coût du capital, sinon l'entreprise détruit de la valeur.",
        "lire": "ROE moyen ≥ 10 % : bon. Entre 6 et 10 % : moyen. Sous 6 % : faible.",
        "sens": {"good": "La banque gagne bien sa vie avec l'argent des actionnaires.",
                 "ok": "Rentabilité correcte mais sans plus.",
                 "bad": "Rentabilité insuffisante par rapport à ce qu'exigent les actionnaires."},
        "piege": "Un ROE gonflé peut venir d'un fort endettement. Les banques sont très endettées par nature.",
        "termes": ["ROE", "Fonds propres", "Coût du capital", "Banque / assurance"],
    },
    "cash": {
        "quoi": "Le « free cash flow » (FCF) est l'argent réellement disponible après avoir payé l'activité ET les investissements (usines, machines…). "
                "C'est ce qui permet de payer dividendes, rembourser des dettes ou racheter des actions.",
        "pourquoi": "Un bénéfice comptable peut être « arrangé » ; le cash, lui, ne ment pas. Une entreprise qui génère du cash chaque année est saine. "
                    "Buffett s'intéresse surtout au cash que l'entreprise peut réellement distribuer.",
        "lire": "On compte le nombre d'années où le FCF est positif et on vérifie qu'il est cohérent avec le bénéfice. Toutes les années positives et stables : bon.",
        "sens": {"good": "Le cash tombe de façon régulière : bon signe.",
                 "ok": "Il y a du cash, mais il est en retrait ou irrégulier.",
                 "bad": "Les profits ne se transforment pas assez en liquidités : méfiance."},
        "piege": "Une année de FCF très élevée peut venir d'une baisse ponctuelle des investissements. Une entreprise qui investit beaucoup pour grandir peut avoir un FCF faible sans être mauvaise.",
        "termes": ["Free cash flow (FCF)", "Cash flow opérationnel", "Investissements (capex)", "Trésorerie"],
    },
    "concurrents": {
        "quoi": "On compare le « P/E » de l'entreprise à celui de ses concurrents. Le P/E (ou PER) dit combien tu paies pour 1 € de bénéfice annuel : "
                "un P/E de 10 = tu paies 10 ans de bénéfices actuels.",
        "pourquoi": "Pour savoir si une action est chère, il faut un point de comparaison. Une entreprise moins chère que ses concurrents, à qualité équivalente, est plus intéressante.",
        "lire": f"On compare au P/E médian des concurrents. Au moins {fnum((1 - PE_CHEAP) * 100, 0)} % sous la médiane (P/E ≤ {fnum(PE_CHEAP, 2)}× la médiane) : moins chère. "
                f"Jusqu'à {fnum(PE_FAIR, 2)}× : au même niveau. Au-delà : plus chère.",
        "sens": {"good": "Elle se paie moins cher que ses concurrents pour chaque euro de bénéfice.",
                 "ok": "Son prix est dans la norme de son secteur.",
                 "bad": "Elle est plus chère que ses concurrents : le marché en attend beaucoup."},
        "piege": "Un P/E bas peut être trompeur si les profits sont exceptionnellement hauts (voir « En résumé »). Les concurrents sont détectés automatiquement : tu peux les saisir toi-même dans les réglages.",
        "termes": ["P/E (PER)", "Médiane", "Concurrents (pairs)", "Résultat net par action (BPA)"],
    },
    "vraie_valeur": {
        "quoi": "On estime ce que l'entreprise « vaut vraiment » en additionnant tout le cash qu'elle devrait gagner dans les 10 prochaines années et au-delà, "
                "ramené à aujourd'hui. C'est la méthode « DCF » (flux de trésorerie actualisés).",
        "pourquoi": "Un prix de Bourse change tous les jours selon l'humeur du marché. La valeur intrinsèque est une estimation de ce que l'entreprise vaut par ses résultats : "
                    "c'est le prix « raisonnable » auquel comparer le cours.",
        "lire": "L'application calcule plusieurs scénarios de croissance du cash (0 %, 3 %…). Le scénario de référence se règle dans les réglages. "
                "Si le cours est nettement sous la valeur estimée : bon. À peu près égal : moyen. Au-dessus : faible.",
        "sens": {"good": "Le cours est nettement sous la valeur estimée : l'action semble bradée par rapport à ses résultats futurs.",
                 "ok": "Le cours est proche de la valeur estimée : ni bonne affaire, ni excès.",
                 "bad": "Le cours dépasse la valeur estimée : tu paies plus cher que ce que l'entreprise devrait rapporter."},
        "piege": "C'est une ESTIMATION qui repose sur des hypothèses : changer légèrement la croissance ou le coût du capital change beaucoup le résultat. Utilise-la comme un ordre de grandeur, jamais comme une vérité.",
        "termes": ["DCF (flux de trésorerie actualisés)", "Valeur intrinsèque", "Actualisation", "Coût du capital", "Bêta", "Croissance à l'infini"],
    },
    "vraie_valeur_banque": {
        "quoi": "Pour une banque ou une assurance, le DCF classique n'a pas de sens. L'application utilise deux méthodes simplifiées : "
                "(1) ce que vaut la banque selon sa rentabilité (« P/B justifié »), (2) la valeur de ses dividendes futurs. Elle fait la moyenne des deux.",
        "pourquoi": "Pour une banque, le cash est mélangé avec l'argent des clients : on ne peut pas le lire comme celui d'une usine. Mieux vaut regarder ses fonds propres, sa rentabilité et ses dividendes.",
        "lire": "Même lecture que le DCF (cours sous la valeur estimée = bon), mais le résultat est toujours marqué « moins fiable ».",
        "sens": {"good": "Le cours est sous la valeur estimée (à confirmer : calcul approximatif).",
                 "ok": "Le cours est proche de la valeur estimée.",
                 "bad": "Le cours est au-dessus de la valeur estimée."},
        "piege": "Calcul approximatif : à prendre comme une indication de prix, pas comme un chiffre précis.",
        "termes": ["Valeur comptable", "P/B (cours / valeur comptable)", "ROE", "Dividende"],
    },
    "marge": {
        "quoi": "On ne vise pas la valeur estimée, mais un prix plus bas : on retire une marge de sécurité (30 % dans la vidéo). "
                "Exemple : valeur estimée 86 € − 30 % = prix d'achat visé ≈ 60 €.",
        "pourquoi": "Toute estimation peut être fausse. Acheter avec une marge, c'est se protéger : si on s'est trompé de 20 %, on n'a quand même pas perdu d'argent. "
                    "C'est l'idée centrale de Buffett (et de son maître Benjamin Graham).",
        "lire": "Cours sous le prix d'achat visé : bon. Jusqu'à 15 % au-dessus : moyen, on peut attendre. Plus haut : faible, mieux vaut patienter. "
                "Pour une action cotée dans une autre devise, le prix d'achat est aussi converti en euros au taux officiel de la BCE.",
        "sens": {"good": "Le cours est déjà en dessous du prix d'achat visé : la marge de sécurité est là.",
                 "ok": "Le cours est un peu au-dessus du prix d'achat visé : la marge n'est pas encore là, mais on s'en approche.",
                 "bad": "Le cours est nettement au-dessus du prix visé : patience, attendre une baisse."},
        "piege": "Ce prix dépend de la valeur estimée, elle-même approximative. Ce n'est pas un ordre d'achat.",
        "termes": ["Marge de sécurité", "Valeur intrinsèque", "Taux de change (BCE)"],
    },
    "resume": {
        "quoi": "On vérifie si les bénéfices de la dernière année sont exceptionnellement hauts par rapport aux années précédentes, surtout dans un secteur « cyclique ».",
        "pourquoi": "Un secteur cyclique (énergie, matières premières, automobile…) gagne beaucoup certaines années et peu d'autres. "
                    "Au sommet du cycle, le P/E paraît bas et l'action « pas chère » alors que les profits vont probablement retomber. C'est un piège classique.",
        "lire": "Pic de profits = résultat de la dernière année au plus haut de la période et au moins 1,3× la médiane des autres années. "
                "Dans un secteur cyclique, c'est une alerte ; ailleurs, un simple point de vigilance.",
        "sens": {"good": "Pas de pic de profits : le P/E actuel est plus fiable.",
                 "ok": "Profits au plus haut, hors secteur cyclique : à vérifier que la hausse est durable.",
                 "bad": "Profits au plus haut dans un secteur cyclique : l'action paraît moins chère qu'elle ne l'est vraiment."},
        "piege": "Cette alerte n'a pas de note propre, mais elle peut abaisser l'avis global (« Bonne boîte à bon prix » devient « Attention »).",
        "termes": ["Secteur cyclique", "Médiane", "Résultat net"],
    },
    "cours": {
        "quoi": "Le graphique du cours sur 5 ans, avec la valeur estimée et le prix d'achat visé quand ils sont calculables.",
        "pourquoi": "Pour voir d'un coup d'œil où se situe le prix actuel par rapport à son histoire et par rapport au prix raisonnable.",
        "lire": "Ce point est un contexte : il n'est pas noté.",
        "sens": {},
        "piege": "Un cours qui a beaucoup monté ou baissé ne dit rien, à lui seul, sur la qualité de l'entreprise.",
        "termes": ["Action", "Capitalisation boursière"],
    },
}

LEVELS_HELP = {
    "quoi": "Un prix de **résistance** est un niveau au-dessus du cours où l'action a déjà « buté » plusieurs fois : des vendeurs s'y présentent, "
            "et la hausse s'arrête souvent. Un **support** est son contraire, un niveau en dessous où la baisse s'est déjà arrêtée parce que des acheteurs reviennent. "
            "Les repères de **prix de vente** regroupent ces niveaux et les valeurs issues de l'analyse (valeur estimée, P/E).",
    "pourquoi": "Dans la méthode de la vidéo, on achète sous la valeur estimée. Mais il faut aussi savoir à quel prix on envisage de vendre ou d'alléger : "
                "quand le cours dépasse nettement la valeur de l'entreprise, ou quand il atteint une zone où il a toujours été refoulé.",
    "lire": "Plus une zone a été touchée de fois (ou cumule plusieurs repères : plus haut, moyenne mobile, Fibonacci…), plus elle est **forte**. "
            "Les repères « fondamentaux » (valeur estimée) viennent des comptes ; les repères « techniques » viennent uniquement de l'historique du cours.",
    "piege": "Ce sont des probabilités, jamais des certitudes : un niveau peut être franchi. Un investisseur « Buffett » vend surtout si l'entreprise se dégrade "
             "ou si le prix devient très supérieur à la valeur, pas à chaque résistance. Ce n'est pas un conseil de vente.",
    "termes": ["Résistance", "Support", "Moyenne mobile (50 / 200 jours)", "Plus haut / plus bas 52 semaines", "Fibonacci", "Zone de survalorisation"],
}

GLOSSARY = {
    "Résistance": "Niveau de prix au-dessus du cours actuel où la hausse a déjà été stoppée plusieurs fois (des vendeurs s'y présentent).",
    "Support": "Niveau de prix sous le cours actuel où la baisse a déjà été stoppée plusieurs fois (des acheteurs reviennent).",
    "Moyenne mobile (50 / 200 jours)": "Moyenne des cours des 50 (ou 200) derniers jours de Bourse. Sert de repère de tendance : cours au-dessus = tendance plutôt haussière.",
    "Plus haut / plus bas 52 semaines": "Le prix le plus élevé / le plus bas atteint sur les 12 derniers mois. Repères très suivis par les investisseurs.",
    "Fibonacci": "Niveaux calculés à 38,2 %, 50 % et 61,8 % de l'écart entre le plus bas et le plus haut de l'année. Beaucoup d'investisseurs les surveillent, ce qui les rend parfois « auto-réalisateurs ».",
    "Zone de survalorisation": "Zone où le cours dépasse nettement la valeur estimée de l'entreprise (ici : valeur + 15 %). Signal de prudence, pas d'ordre de vente.",
    "Action": "Une petite part de propriété d'une entreprise. Acheter une action, c'est devenir copropriétaire (minuscule) de l'entreprise.",
    "Ticker": "Le « code court » d'une action en Bourse (ex. TTE.PA pour TotalEnergies à Paris, AAPL pour Apple). Le suffixe indique la place : .PA Paris, .L Londres.",
    "ISIN": "Code international à 12 caractères qui identifie un titre de façon unique (ex. FR0000120271).",
    "Capitalisation boursière": "Valeur totale de l'entreprise en Bourse : prix d'une action × nombre d'actions.",
    "Chiffre d'affaires": "Total des ventes de l'entreprise sur la période, avant de payer les dépenses.",
    "Résultat net": "Bénéfice final de l'entreprise, une fois tout payé (coûts, intérêts, impôts).",
    "Marge nette": "Résultat net ÷ chiffre d'affaires. Combien il reste de bénéfice pour 100 € de ventes.",
    "Résultat net par action (BPA)": "Le bénéfice divisé par le nombre d'actions : la part de bénéfice qui revient à chaque action.",
    "Exercice": "Une année comptable de l'entreprise (souvent l'année civile).",
    "Trimestre": "Période de 3 mois. Les entreprises cotées publient leurs résultats chaque trimestre.",
    "Secteur": "Le domaine d'activité de l'entreprise (énergie, banque, santé, technologie…).",
    "Secteur cyclique": "Secteur dont les profits montent et descendent avec la conjoncture économique (énergie, matières premières, automobile, construction…).",
    "Dette": "Ce que l'entreprise doit à des banques ou des prêteurs et doit rembourser avec intérêts.",
    "Fonds propres": "Ce qui appartient vraiment aux actionnaires : l'argent apporté + les bénéfices gardés. Ce que vaudrait l'entreprise si elle remboursait toutes ses dettes.",
    "D/E (dette / fonds propres)": "Dette ÷ fonds propres. À 0,5, l'entreprise doit 50 € pour 100 € qui lui appartiennent. Plus c'est bas, plus elle est prudente.",
    "Trésorerie": "L'argent disponible immédiatement sur les comptes de l'entreprise.",
    "Cash flow opérationnel": "L'argent généré par l'activité courante de l'entreprise (avant les gros investissements).",
    "Investissements (capex)": "Dépenses pour acheter ou renouveler des usines, machines, équipements. Elles réduisent le cash disponible.",
    "Free cash flow (FCF)": "Cash flow opérationnel − investissements. L'argent réellement libre pour payer les actionnaires, rembourser des dettes ou se développer.",
    "Dividende": "Part des bénéfices versée aux actionnaires, en argent, généralement une ou plusieurs fois par an.",
    "Rendement du dividende": "Dividende annuel ÷ cours de l'action. Un rendement de 4 % = 4 € par an pour 100 € investis.",
    "ROE": "Return On Equity = résultat net ÷ fonds propres. Mesure ce que rapporte chaque euro des actionnaires.",
    "Banque / assurance": "Ces entreprises ont un bilan très particulier (dettes = argent des clients) : dette et cash ne se lisent pas comme pour une usine, d'où une méthode adaptée, moins fiable.",
    "P/E (PER)": "Price / Earnings = cours ÷ bénéfice par action. Combien tu paies pour 1 € de bénéfice annuel. P/E 10 = 10 ans de bénéfices pour « rembourser » l'achat.",
    "Médiane": "La valeur du milieu d'une liste classée. Moins sensible aux valeurs extrêmes qu'une moyenne.",
    "Concurrents (pairs)": "Entreprises du même secteur, utilisées comme point de comparaison.",
    "DCF (flux de trésorerie actualisés)": "Méthode qui estime la valeur d'une entreprise en additionnant tout le cash futur qu'elle devrait produire, ramené à aujourd'hui.",
    "Actualisation": "Un euro reçu dans 10 ans vaut moins qu'un euro aujourd'hui. On réduit donc les flux futurs avec un taux (le coût du capital).",
    "Coût du capital": "Le rendement minimum qu'exigent les investisseurs pour accepter le risque. Ici : 3 % + bêta × 5,5 %, borné entre 9 et 11 % (la vidéo utilise 9,62 %). Plus il est haut, plus la valeur estimée baisse.",
    "Bêta": "Mesure à quel point une action bouge plus ou moins que le marché. 1 = comme le marché ; supérieur à 1 = plus nerveuse ; inférieur à 1 = plus stable.",
    "Croissance à l'infini": "Hypothèse de croissance du cash après les 10 ans de prévision. Ici plafonnée à 2 % (proche de la croissance de l'économie).",
    "Valeur intrinsèque": "Ce que l'entreprise vaut vraiment selon ses résultats, par opposition à son prix de Bourse du moment.",
    "Marge de sécurité": "Rabais exigé par rapport à la valeur estimée avant d'acheter (30 % ici). C'est un coussin contre les erreurs d'estimation.",
    "Valeur comptable": "Ce que valent les fonds propres d'une entreprise selon ses comptes, rapportée à une action.",
    "P/B (cours / valeur comptable)": "Prix de l'action ÷ valeur comptable par action. Sous 1, l'action coûte moins que ce qu'indique le bilan ; très utilisé pour les banques.",
    "Taux de change (BCE)": "Prix d'une devise en euros. L'application utilise le taux de référence publié chaque jour ouvré par la Banque centrale européenne pour convertir le prix d'achat visé en euros.",
    "Devise de cotation / des comptes": "La devise du cours (ex. € à Paris) peut différer de celle des comptes (ex. TotalEnergies publie en dollars). L'application convertit pour tout comparer.",
}


def explain_status(key: str, status: str) -> str:
    ex = EXPLAIN.get(key, {})
    return ex.get("sens", {}).get(status, "")


def explain_key(cr: Criterion, c: Company) -> str:
    """Clé de fiche : la valorisation des banques a sa propre explication."""
    return "vraie_valeur_banque" if cr.key == "vraie_valeur" and c.is_financial else cr.key


def glossary_search(query: str = "") -> list[tuple[str, str]]:
    q = _norm(query)
    items = sorted(GLOSSARY.items(), key=lambda kv: _norm(kv[0]))
    return [(t, d) for t, d in items if not q or q in _norm(t) or q in _norm(d)]


def _norm(s: str) -> str:
    import unicodedata
    return "".join(ch for ch in unicodedata.normalize("NFD", (s or "").lower()) if unicodedata.category(ch) != "Mn")


STATUS_HELP = ("✅ Bon · 🟠 Moyen · ❌ Faible : l'avis de l'application sur chaque point. "
               "« Qualité » = solidité de l'entreprise (rentabilité, dette, dividende, cash). "
               "« Attrait du prix » = le cours est-il intéressant (comparaison aux concurrents, valeur estimée, marge de sécurité).")


# --------------------------------------------------------------------------------------
# Interface Streamlit
# --------------------------------------------------------------------------------------
def _chart_layout(fig, height: int = 280):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", showlegend=False, font=dict(size=13))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.25)")
    return fig


def render_chart(cr: Criterion, c: Company, p: Params):
    """Dessine le graphique d'un critère ; ne plante jamais la page (critère non évaluable, donnée manquante)."""
    import streamlit as st

    if not cr.data:
        return
    try:
        _render_chart_unsafe(cr, c, p)
    except (KeyError, ValueError, TypeError, IndexError, AttributeError):
        st.caption("Graphique indisponible pour ce critère (données incomplètes).")


def _render_chart_unsafe(cr: Criterion, c: Company, p: Params):
    import plotly.graph_objects as go
    import streamlit as st

    ACC, GREY, GOOD, BAD = "#4C78A8", "#9AA0A6", "#2E9E5B", "#D64545"
    fig = None
    if cr.key == "actu":
        m, mo = cr.data["net_margin"], cr.data["op_margin"]
        fig = go.Figure()
        if len(mo):
            fig.add_bar(x=[str(i) for i in mo.index], y=mo.values, name="Marge opérationnelle", marker_color=GREY)
        fig.add_bar(x=[str(i) for i in m.index], y=m.values, name="Marge nette", marker_color=ACC,
                    text=[fnum(v) for v in m.values], textposition="outside")
        fig.update_layout(title="Bénéfice pour 100 € de ventes (%)", barmode="group", showlegend=True,
                          legend=dict(orientation="h", y=-0.2))
    elif cr.key == "dette":
        de = cr.data["de"].dropna()
        fig = go.Figure(go.Scatter(x=[str(i) for i in de.index], y=de.values, mode="lines+markers+text", line=dict(color=ACC),
                                   text=[fnum(v, 2) for v in de.values], textposition="top center"))
        fig.add_hline(y=DE_GOOD, line_dash="dash", line_color=GOOD, annotation_text="solide ≤ 0,5", annotation_position="top left")
        fig.add_hline(y=DE_OK, line_dash="dash", line_color=BAD, annotation_text="élevé > 1", annotation_position="top left")
        fig.update_layout(title="Dette / fonds propres")
    elif cr.key == "dividende":
        d = cr.data["by_year"]
        fig = go.Figure(go.Bar(x=[str(i) for i in d.index], y=d.values, marker_color=ACC,
                               text=[fnum(v, 2) for v in d.values], textposition="outside"))
        fig.update_layout(title=f"Dividende versé par action ({CUR_SYMBOL.get(c.currency, c.currency)})")
    elif cr.key == "cash":
        f = cr.data["fcf"]
        fig = go.Figure(go.Bar(x=[str(i) for i in f.index], y=f.values / 1e9, marker_color=[ACC if v > 0 else BAD for v in f.values],
                               text=[fnum(v / 1e9) for v in f.values], textposition="outside"))
        fig.update_layout(title=f"Free cash flow (Md {CUR_SYMBOL.get(cr.data['currency'], cr.data['currency'])})")
    elif cr.key == "concurrents":
        rows = [(c.name, cr.data["pe"], True)] + [(x.name, x.pe, False) for x in cr.data["peers"]]
        fig = go.Figure(go.Bar(x=[r[0][:22] for r in rows], y=[r[1] for r in rows], marker_color=[ACC if r[2] else GREY for r in rows],
                               text=[fnum(r[1]) for r in rows], textposition="outside"))
        if cr.data["median"]:
            fig.add_hline(y=cr.data["median"], line_dash="dash", line_color=GOOD, annotation_text="médiane des concurrents", annotation_position="top left")
        fig.update_layout(title="P/E (années de bénéfices)")
    elif cr.key == "roe":
        roes = cr.data["roe"]
        fig = go.Figure(go.Bar(x=[str(i) for i in roes.index], y=roes.values, marker_color=ACC,
                               text=[fnum(v) for v in roes.values], textposition="outside"))
        fig.add_hline(y=10, line_dash="dash", line_color=GOOD, annotation_text="bon ≥ 10 %", annotation_position="top left")
        fig.update_layout(title="ROE : bénéfice pour 100 € de fonds propres (%)")
    elif cr.key == "vraie_valeur" and cr.data.get("methods"):
        mth = dict(cr.data["methods"])
        names = ["P/B justifié" if "P/B" in k else "Dividende actualisé" for k in mth] + ["Moyenne (réf.)"]
        vals = list(mth.values()) + [cr.data["ref"]]
        fig = go.Figure(go.Bar(x=names, y=vals, marker_color=[ACC] * len(mth) + [GOOD], text=[fnum(v, 0) for v in vals], textposition="outside"))
        fig.add_hline(y=cr.data["price"], line_color=BAD, annotation_text=f"cours actuel {fnum(cr.data['price'], 0)}", annotation_position="top left")
        fig.update_layout(title=f"Valeur par action, méthode approximative ({CUR_SYMBOL.get(c.currency, c.currency)})")
    elif cr.key == "vraie_valeur":
        s = {g: v for g, v in cr.data["scenarios"].items() if v is not None}
        labels = ["0 % de croissance" if g == 0 else f"{fnum(g * 100, 0)} % par an" for g in s]
        fig = go.Figure(go.Bar(x=labels, y=list(s.values()), marker_color=ACC, text=[fnum(v, 0) for v in s.values()], textposition="outside"))
        fig.add_hline(y=cr.data["price"], line_color=BAD, annotation_text=f"cours actuel {fnum(cr.data['price'], 0)}", annotation_position="top left")
        fig.update_layout(title=f"Valeur par action ({CUR_SYMBOL.get(c.currency, c.currency)})")
    elif cr.key == "marge":
        d = cr.data
        names = ["Valeur (réf.)", "Prix d'achat visé", "Cours actuel"]
        vals = [d["ref"], d["buy"], d["price"]]
        fig = go.Figure(go.Bar(x=names, y=vals, marker_color=[ACC, GOOD, BAD], text=[fnum(v, 0) for v in vals], textposition="outside"))
        fig.update_layout(title=f"Marge de sécurité ({CUR_SYMBOL.get(c.currency, c.currency)})")
    elif cr.key == "resume" and "net_income" in cr.data:
        ni = cr.data["net_income"]
        fig = go.Figure(go.Bar(x=[str(i) for i in ni.index], y=ni.values / 1e9, marker_color=[BAD if v == ni.max() and cr.data["is_peak"] else ACC for v in ni.values],
                               text=[fnum(v / 1e9) for v in ni.values], textposition="outside"))
        fig.update_layout(title=f"Résultat net (Md {CUR_SYMBOL.get(c.fin_currency, c.fin_currency)})")
    elif cr.key == "cours":
        px, sma = cr.data["prices"], cr.data["sma"]
        fig = go.Figure()
        fig.add_scatter(x=px.index, y=px.values, mode="lines", line=dict(color=ACC, width=1.8), name="Cours")
        fig.add_scatter(x=sma.index, y=sma.values, mode="lines", line=dict(color=GREY, width=1.5, dash="dot"), name="Moyenne 200 j")
        fig.update_layout(title=f"Cours ({CUR_SYMBOL.get(c.currency, c.currency)})", showlegend=True, legend=dict(orientation="h", y=-0.2))
    if fig is not None:
        _chart_layout(fig, 300)
        if cr.key in ("actu", "cours"):
            fig.update_layout(showlegend=True)
        if cr.key != "cours":
            fig.update_xaxes(type="category")   # années = libellés, pas des nombres
        fig.update_layout(dragmode=False)   # sur mobile, glisser fait défiler la page au lieu de bouger le graphique
        st.plotly_chart(fig, width="stretch", key=f"chart_{cr.key}",
                        config={"displayModeBar": False, "scrollZoom": False})


def render_explanation(cr: Criterion, c: Company, expanded: bool = False):
    """Fiche « Comprendre ce point » : explications simples, lecture du résultat et mots à connaître."""
    import streamlit as st

    ex = EXPLAIN.get(explain_key(cr, c))
    if not ex:
        return
    with st.expander("📘 Comprendre ce point", expanded=expanded):
        st.markdown(f"**C'est quoi ?** {ex['quoi']}")
        st.markdown(f"**Pourquoi c'est important ?** {ex['pourquoi']}")
        st.markdown(f"**Comment lire le résultat ?** {ex['lire']}")
        meaning = explain_status(cr.key, cr.status)
        if meaning:
            st.info(f"**Dans ton analyse ({STATUS_LABEL[cr.status]}) :** {meaning}", icon="👉")
        st.markdown(f"**⚠️ À savoir :** {ex['piege']}")
        terms = [t for t in ex["termes"] if t in GLOSSARY]
        if terms:
            st.markdown("**Mots à connaître**")
            for t in terms:
                st.markdown(f"- **{t}** : {GLOSSARY[t]}")


def render_glossary():
    import streamlit as st

    with st.expander("📚 Lexique : tous les termes expliqués simplement"):
        q = st.text_input("Chercher un mot", key="glossary_q", placeholder="ex. dividende, P/E, DCF…")
        found = glossary_search(q)
        if not found:
            st.write("Aucun terme trouvé.")
        for t, d in found:
            st.markdown(f"**{t}** : {d}")


def render_choices(choices: list[dict]):
    """Liste de sociétés trouvées par nom : l'utilisateur choisit la bonne place de cotation."""
    import streamlit as st

    st.markdown("**Plusieurs sociétés correspondent à ta recherche : choisis la bonne.**")
    labels = [f"{r['name']} — {r['symbol']}" + (f" · {r['exchange']}" if r["exchange"] else "")
              + (f" · {r['industry']}" if r["industry"] else "") for r in choices]
    with st.form("pick"):
        idx = st.radio("Société", list(range(len(choices))), format_func=lambda i: labels[i], label_visibility="collapsed")
        ok = st.form_submit_button("Analyser cette société", type="primary")
    st.caption("Une même entreprise peut être cotée sur plusieurs places (ex. Paris et New York) : "
               "le cours, la devise et les concurrents changent selon la place choisie.")
    if ok:
        st.session_state["query"] = choices[idx]["symbol"]
        st.session_state["search_note"] = f"Recherche : {choices[idx]['name']} → {choices[idx]['symbol']}"
        st.session_state.pop("choices", None)
        st.rerun()


def render_levels(lv: dict, c: Company, p: Params, beginner: bool = False):
    import streamlit as st
    import plotly.graph_objects as go

    ACC, GREY, GOOD, BAD = "#4C78A8", "#9AA0A6", "#2E9E5B", "#D64545"
    st.markdown("### 🎯 Prix de vente & résistances")
    st.caption("Information complémentaire, **non notée** : où le cours risque de buter, et à quels prix envisager de vendre ou d'alléger. "
               "Ce ne sont pas des prévisions.")
    if not lv.get("ok"):
        st.info(lv.get("reason", "Niveaux indisponibles."))
        return
    cur = lv["currency"]
    show_eur = any(t.get("eur") for t in lv["targets"]) or c.currency != "EUR"
    for line in lv["reading"]:
        st.markdown(f"- {line}")

    # graphique : cours + moyennes + niveaux
    px = c.prices.dropna()
    fig = go.Figure()
    fig.add_scatter(x=px.index, y=px.values, mode="lines", line=dict(color=ACC, width=1.8), name="Cours")
    for n, col in ((50, GREY), (200, "#8E6BBF")):
        if len(px) >= n:
            ma = px.rolling(n).mean()
            fig.add_scatter(x=ma.index, y=ma.values, mode="lines", line=dict(color=col, width=1.2, dash="dot"), name=f"Moyenne {n} j")
    for z in lv["resistances"][:3] + lv["projections"][:1]:
        fig.add_hline(y=z["price"], line_dash="dash", line_color=BAD, line_width=1.3,
                      annotation_text=f"R {fnum(z['price'], 2 if z['price'] < 100 else 0)}", annotation_position="top left",
                      annotation_font_color=BAD)
    for z in lv["supports"][:3]:
        fig.add_hline(y=z["price"], line_dash="dash", line_color=GOOD, line_width=1.3,
                      annotation_text=f"S {fnum(z['price'], 2 if z['price'] < 100 else 0)}", annotation_position="bottom left",
                      annotation_font_color=GOOD)
    if lv.get("ref"):
        fig.add_hline(y=lv["ref"], line_dash="longdash", line_color=ACC, line_width=1.6,
                      annotation_text=f"Valeur estimée {fnum(lv['ref'], 0)}", annotation_position="top right", annotation_font_color=ACC)
    if lv.get("buy_price"):
        fig.add_hline(y=lv["buy_price"], line_dash="longdash", line_color=GOOD, line_width=1.6,
                      annotation_text=f"Achat visé {fnum(lv['buy_price'], 0)}", annotation_position="bottom right", annotation_font_color=GOOD)
    fig.update_layout(title=f"Cours, résistances (R) et supports (S) — {CUR_SYMBOL.get(cur, cur)}", showlegend=True,
                      legend=dict(orientation="h", y=-0.15))
    _chart_layout(fig, 380)
    fig.update_layout(showlegend=True, dragmode=False)
    st.plotly_chart(fig, width="stretch", key="chart_levels", config={"displayModeBar": False, "scrollZoom": False})

    # repères de prix de vente
    if lv["targets"]:
        st.markdown("**Repères de prix de vente** (du plus bas au plus haut)")
        rows = []
        for t in lv["targets"]:
            row = {"Repère": t["label"], "Prix": fmoney(t["price"], cur), "Écart / cours": f"{'+' if t['pct'] >= 0 else ''}{fnum(t['pct'], 1)} %",
                   "Type": t["kind"]}
            if show_eur:
                row["≈ en €"] = fmoney(t["eur"], "EUR") if t.get("eur") else "—"
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        with st.expander("Que veut dire chaque repère ?"):
            for t in lv["targets"]:
                st.markdown(f"- **{t['label']}** : {t['why']}")

    # niveaux
    for title, zs, icon in (("Résistances (au-dessus du cours)", lv["resistances"] + lv["projections"], "🔴"),
                            ("Supports (sous le cours)", lv["supports"], "🟢")):
        st.markdown(f"**{icon} {title}**")
        if not zs:
            st.caption("Aucun niveau marquant détecté.")
            continue
        rows = [{"Niveau": fmoney(z["price"], cur), "Écart": f"{'+' if z['pct'] >= 0 else ''}{fnum(z['pct'], 1)} %",
                 "Force": _strength(z["score"]), "Origine": " + ".join(z["labels"])} for z in zs]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    with st.expander("📘 Comprendre ces niveaux", expanded=beginner):
        st.markdown(f"**C'est quoi ?** {LEVELS_HELP['quoi']}")
        st.markdown(f"**Pourquoi c'est important ?** {LEVELS_HELP['pourquoi']}")
        st.markdown(f"**Comment lire le résultat ?** {LEVELS_HELP['lire']}")
        st.markdown(f"**⚠️ À savoir :** {LEVELS_HELP['piege']}")
        st.markdown("**Mots à connaître**")
        for t in LEVELS_HELP["termes"]:
            st.markdown(f"- **{t}** : {GLOSSARY[t]}")


def render_beginner_guide():
    import streamlit as st

    with st.expander("🎓 Comment lire cette analyse (guide débutant)", expanded=True):
        st.markdown(
            "L'application passe l'entreprise au crible en **7 étapes** (méthode « Buffett » de la vidéo) :\n\n"
            "1. **L'actu** : l'entreprise gagne-t-elle de l'argent sur ses ventes ?\n"
            "2. **L'éthique** : le secteur te convient-il ? (information, non noté)\n"
            "3. **La solidité** : dette, dividende (ou ROE pour une banque).\n"
            "4. **Le cash** : l'entreprise génère-t-elle de l'argent réel chaque année ?\n"
            "5. **Les concurrents** : est-elle chère ou bon marché comparée aux autres ?\n"
            "6. **La vraie valeur** : combien vaut-elle, selon ses résultats futurs ?\n"
            "7. **La marge de sécurité** : à quel prix serait-ce une bonne affaire ?\n\n"
            f"{STATUS_HELP}\n\n"
            "Sous chaque étape, ouvre **📘 Comprendre ce point** pour une explication simple. "
            "Les mots techniques sont dans le **📚 Lexique** en bas de page."
        )


def render_criterion(cr: Criterion, c: Company, p: Params, beginner: bool = False):
    import streamlit as st

    with st.container(border=True):
        top = st.columns([4, 1.4])
        top[0].markdown(f"#### {cr.title}")
        top[1].markdown(f"**{STATUS_LABEL[cr.status]}**")
        left, right = st.columns([1.1, 1])
        with left:
            st.markdown(f"**{cr.headline}**")
            st.write(cr.verdict)
            for line in cr.details:
                st.markdown(f"- {line}")
        with right:
            render_chart(cr, c, p)
        render_explanation(cr, c, expanded=beginner)


def render_synthesis(criteria: list[Criterion]):
    import streamlit as st

    rows = [{"Critère": cr.title, "Résultat": cr.headline, "Avis": STATUS_LABEL[cr.status]} for cr in criteria if cr.key != "cours"]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


LEVEL_BANNER = {"good": "success", "ok": "warning", "bad": "error", "na": "info"}


def render_best_sale(best: dict | None, c: Company):
    """Encadré « meilleur prix de vente estimé » sous les indicateurs du haut de page."""
    import streamlit as st

    if not best:
        return
    if not best.get("ok"):
        st.caption(f"🎯 Prix de vente : {best.get('reason', 'indisponible')}")
        return
    cur = best["currency"]
    sign = lambda v: f"{'+' if v >= 0 else ''}{fnum(v, 1)} %"
    eur_txt = f" (≈ {fmoney(best['eur'], 'EUR')})" if best.get("eur") else ""
    lines = [f"🎯 **Meilleur prix de vente estimé : {fmoney(best['price'], cur)}{eur_txt}** — plus-value potentielle **{sign(best['gain_pct'])}** "
             f"par rapport au cours actuel ({fmoney(best['current'], cur)}), soit **{'+' if best['gain_per_1000'] >= 0 else ''}{fnum(best['gain_per_1000'], 0)} € "
             f"pour 1 000 € investis** (hors frais, impôts et dividendes)."]
    if best.get("vs_buy_pct") is not None:
        lines.append(f"Si tu achètes au prix d'achat visé, la plus-value serait de **{sign(best['vs_buy_pct'])}**.")
    steps = []
    if best.get("prudent"):
        steps.append(f"palier prudent {fmoney(best['prudent'], cur, 0)} ({sign(best['prudent_pct'])})")
    steps.append(f"cible {fmoney(best['price'], cur, 0)} ({sign(best['gain_pct'])})")
    if best.get("ambitious"):
        steps.append(f"scénario ambitieux {fmoney(best['ambitious'], cur, 0)} ({sign(best['ambitious_pct'])})")
    lines.append("Paliers de vente possibles : " + " → ".join(steps) + ".")
    lines.append(best["why"])
    lines.append("_Estimation issue de l'analyse (valeur estimée, résistances, supports), pas une prévision ni un conseil de vente ; "
                 "détails dans la section « Prix de vente & résistances »._")
    (st.success if best["mode"] == "concordance" else st.info)("\n\n".join(lines))


def render_opinion(c: Company, op: Opinion, best: dict | None = None):
    import streamlit as st

    getattr(st, LEVEL_BANNER[op.level])(f"**{op.title}** — {op.text}", icon={"good": "✅", "ok": "🟠", "bad": "❌", "na": "ℹ️"}[op.level])
    m = st.columns(4)
    m[0].metric("Qualité de l'entreprise", "n/d" if op.quality is None else f"{fnum(op.quality, 0)} / 100",
                help="Rentabilité, dette, dividende, cash.")
    m[1].metric("Attrait du prix", "n/d" if op.valuation is None else f"{fnum(op.valuation, 0)} / 100",
                help="P/E vs concurrents, DCF, marge de sécurité.")
    if op.buy_price_eur is not None:
        m[2].metric("Prix d'achat visé (€)", fmoney(op.buy_price_eur, "EUR"),
                    help="Valeur intrinsèque (scénario de référence) × (1 − marge de sécurité), converti en euros.")
    else:
        m[2].metric("Prix d'achat visé", fmoney(op.buy_price, c.currency) if op.buy_price else "n/d",
                    help="Valeur intrinsèque (scénario de référence) × (1 − marge de sécurité).")
    if best and best.get("ok"):
        m[3].metric("Prix de vente visé" + (" (€)" if best.get("eur") else ""),
                    fmoney(best["eur"], "EUR") if best.get("eur") else fmoney(best["price"], best["currency"]),
                    delta=f"{'+' if best['gain_pct'] >= 0 else ''}{fnum(best['gain_pct'], 1)} % vs cours actuel",
                    help="Croise la valeur estimée et les résistances du cours. Plus-value potentielle par rapport au cours actuel.")
    else:
        m[3].metric("Prix de vente visé", "n/d", help=(best or {}).get("reason", "Historique de cours insuffisant."))
    if op.buy_price_eur is not None:
        st.caption(f"Soit {fmoney(op.buy_price, c.currency)} dans la devise de cotation · taux {op.rate_source} : "
                   f"1 € = {fnum(op.eur_rate, 4)} {c.currency}")
    render_best_sale(best, c)
    for w in op.warnings:
        st.warning(w, icon="⚠️")


def main():
    import streamlit as st

    st.set_page_config(page_title="Analyseur d'actions — méthode Buffett", page_icon="📈", layout="wide")

    @st.cache_data(ttl=3600, show_spinner=False)
    def load_company(query: str, years: int) -> Company:
        return fetch_company(query, years)

    @st.cache_data(ttl=3600, show_spinner=False)
    def load_peers(symbol: str, name: str, industry_key: str, manual: tuple, sector: str = ""):
        return fetch_peers(symbol, name, industry_key, manual, sector=sector)

    st.title("📈 Analyseur d'actions")
    st.caption("Méthode Buffett : nom d'entreprise, ticker ou ISIN → analyse sur plusieurs années, un avis par critère et un avis global. "
               "Données Yahoo Finance, parfois incomplètes. Ceci n'est pas un conseil en investissement.")

    with st.sidebar:
        st.header("Réglages")
        beginner = st.toggle("🎓 Mode débutant", value=False,
                             help="Ouvre automatiquement les explications de chaque point et affiche un guide de lecture.")
        years = st.slider("Années d'historique", 3, 5, 5, help="Yahoo fournit souvent 4 exercices annuels seulement.")
        mos = st.slider("Marge de sécurité", 0, 50, 30, 5, format="%d %%", help="Buffett : 30 % dans la vidéo.") / 100
        growth = st.select_slider("Croissance du cash (scénario de référence)", options=[0, 1, 2, 3, 4, 5, 6], value=3, format_func=lambda x: f"{x} %/an") / 100
        base_label = st.selectbox("Base de calcul (cash, ROE)", ["Moyenne 3 ans", "Dernière année", "Moyenne 5 ans"],
                                  help="La moyenne protège des années exceptionnelles (secteurs cycliques).")
        auto_rate = st.checkbox("Coût du capital automatique", value=True,
                                help="Taux sans risque 3 % + bêta × 5,5 %, borné entre 9 et 11 %. La vidéo utilise 9,62 %.")
        rate = None if auto_rate else st.slider("Coût du capital", 5.0, 15.0, 9.6, 0.1, format="%.1f %%") / 100
        force_fin = st.checkbox("Traiter comme banque / assurance", value=False,
                                help="À cocher si le secteur n'a pas pu être détecté (message d'avertissement) et que la société est une banque ou un assureur.")
        peers_txt = st.text_input("Concurrents (optionnel)", placeholder="SHEL.L, XOM, BP.L",
                                  help="Tickers séparés par des virgules. Vide = détection automatique.")

    with st.form("search"):
        c1, c2 = st.columns([4, 1])
        q = c1.text_input("Nom, ticker ou ISIN", value=st.session_state.get("query", ""),
                          placeholder="Nom d'entreprise  ·  TTE.PA  ·  AAPL  ·  FR0000120271",
                          label_visibility="collapsed")
        go_ = c2.form_submit_button("Analyser", type="primary", width="stretch")
    if go_ and q.strip():
        st.session_state.pop("choices", None)
        st.session_state.pop("search_note", None)
        with st.spinner("Recherche de la société…"):
            kind, payload = interpret_query(q.strip())
        if kind == "symbol":
            st.session_state["query"] = str(payload).strip()
            if str(payload).strip().upper() != q.strip().upper() and not ISIN_RE.match(q.strip().upper().replace(" ", "")):
                st.session_state["search_note"] = f"Recherche « {q.strip()} » → {str(payload).strip()}"
        elif kind == "choices":
            st.session_state["choices"] = payload
        else:
            st.session_state.pop("query", None)
            st.error(str(payload))
            render_glossary()
            return
    if st.session_state.get("choices"):
        render_choices(st.session_state["choices"])
        return
    query = st.session_state.get("query")
    if not query:
        st.info("Saisis le **nom d'une entreprise** (ex. **TotalEnergies**, **LVMH**, **Apple**), un ticker (ex. **TTE.PA**, **AAPL**) "
                "ou un ISIN (ex. **FR0000120271**).")
        render_glossary()
        return
    if st.session_state.get("search_note"):
        st.caption(f"🔎 {st.session_state['search_note']}")

    if go_ and st.session_state.get("degraded"):
        load_company.clear()        # nouvelle tentative : ne pas réutiliser une réponse incomplète
    if go_ and st.session_state.get("no_peers"):
        load_peers.clear()
    if go_ or "ecb" not in st.session_state:
        st.session_state["ecb"] = fetch_ecb_rates()      # taux officiels BCE, rechargés à chaque lancement d'analyse
    p = Params(years=years, margin_of_safety=mos, discount_rate=rate, growth_ref=growth,
               fcf_base={"Moyenne 3 ans": "avg3", "Dernière année": "last", "Moyenne 5 ans": "avg5"}[base_label],
               peers_manual=[s for s in re.split(r"[,\s;]+", peers_txt) if s])
    try:
        with st.spinner("Récupération des données…"):
            c = load_company(query, years)
            peers, origin = load_peers(c.symbol, c.name, c.industry_key, tuple(p.peers_manual), c.sector)
            st.session_state["degraded"] = c.degraded
            st.session_state["no_peers"] = sum(1 for x in peers if x.pe) < 2
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        if any(k in msg.lower() for k in ("too many requests", "rate limit", "ratelimit", "429")):
            msg = ("Yahoo Finance limite temporairement les requêtes (fréquent sur les serveurs partagés). "
                   "Attends 1 à 2 minutes puis relance l'analyse.")
        st.error(msg)
        return

    if force_fin:
        c = replace(c, force_financial=True)
    c, eur = apply_official_rates(c, st.session_state.get("ecb"))
    criteria, val, op = analyze(c, p, peers, origin, eur)
    st.subheader(f"{c.name} · {c.symbol}")
    price_eur = f" (≈ {fmoney(c.price / eur['rate'], 'EUR')})" if eur and c.price else ""
    st.caption(f"{c.sector or 'secteur n/d'} — {c.industry or 'industrie n/d'} · cours {fmoney(c.price, c.currency)}{price_eur} · "
               f"capitalisation {fbig(c.market_cap, c.currency)}")
    if beginner:
        render_beginner_guide()
    try:
        levels = compute_levels(c, p, val, criteria, eur)
        best = best_sale_price(levels, c, eur, op.buy_price)
    except Exception as e:  # noqa: BLE001 — ces compléments ne doivent jamais empêcher l'analyse principale
        levels = {"ok": False, "reason": f"Niveaux indisponibles ({type(e).__name__})."}
        best = {"ok": False, "reason": levels["reason"]}
    render_opinion(c, op, best)

    st.markdown("### Synthèse")
    render_synthesis(criteria)

    st.markdown("### Détail des critères")
    for cr in criteria:
        render_criterion(cr, c, p, beginner)
        if cr.key == "actu" and c.news:
            with st.expander("Dernières actualités"):
                for n in c.news:
                    st.markdown(f"- [{n['title']}]({n['url']}) — {n['source']} {n['date']}" if n.get("url") else f"- {n['title']}")
        if cr.key == "concurrents" and cr.data.get("origin"):
            st.caption(f"Concurrents ({cr.data['origin']}) : " + ", ".join(f"{x.name} ({'~' if x.approx else ''}{fnum(x.pe)})" for x in cr.data["peers"]))
    render_levels(levels, c, p, beginner)
    render_glossary()
    st.caption("Méthode inspirée d'une vidéo pédagogique ; seuils et formules visibles dans le code. "
               "Ce n'est pas un conseil en investissement : fais tes propres recherches.")


if __name__ == "__main__":
    main()
