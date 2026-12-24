"""
Quarterly EPS history (≈ 5+ years) for the price-vs-EPS chart.

Source priority
1. SEC EDGAR XBRL company facts — diluted GAAP EPS from 10-Q/10-K filings
   (yfinance only exposes ~5 quarters of statements). Q4 is derived as
   FY − (Q1+Q2+Q3). Values are split-adjusted with the ticker's split history.
2. Yahoo earnings history (`get_earnings_dates`) — "Reported EPS".
3. yfinance quarterly income statement — "Diluted EPS" (few quarters).

Annualisation
- "ttm": sum of the last 4 consecutive quarters (trailing twelve months)
- "x4":  latest quarter × 4 (run-rate)
"""
from __future__ import annotations

import json
import os
import urllib.request
from functools import lru_cache

import pandas as pd

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
EPS_TAGS = ["EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted", "EarningsPerShareBasic"]
# SEC asks for "Name contact@email" — set SEC_USER_AGENT (Streamlit secret) to your own.
DEFAULT_UA = "StockAnalist research-app admin@example.com"


def _ua() -> str:
    return os.environ.get("SEC_USER_AGENT") or DEFAULT_UA


def _get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": _ua(), "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


@lru_cache(maxsize=1)
def _cik_map() -> dict:
    data = _get_json(SEC_TICKERS_URL)
    return {v["ticker"].upper(): int(v["cik_str"]) for v in data.values()}


@lru_cache(maxsize=64)
def company_facts(cik: int) -> dict:
    return _get_json(SEC_FACTS_URL.format(cik=cik))


def _sec_quarterly_shares(rows, splits) -> pd.Series:
    df = pd.DataFrame(rows or [])
    if df.empty or not {"start", "end", "val", "filed"}.issubset(df.columns):
        return pd.Series(dtype=float)
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    df = df.dropna(subset=["start", "end", "filed", "val"])
    days = (df["end"] - df["start"]).dt.days
    df = df[(days >= 70) & (days <= 110)]
    df = df.sort_values("filed").drop_duplicates("end", keep="last")
    vals = [float(v) * split_factor_after(splits, f) for v, f in zip(df["val"], df["filed"])]
    return pd.Series(vals, index=pd.DatetimeIndex(df["end"])).sort_index()


def parse_sec_diluted_shares(facts: dict, splits: pd.Series | None = None) -> pd.Series:
    """Quarterly (3-month) weighted-average shares, split-adjusted.

    Basic preferred: in loss quarters diluted == basic (anti-dilution), which makes a loss
    year look like a buyback vs a profitable year; basic also excludes unvested awards.
    Companies sometimes stop using a tag, so a tag whose data is clearly older loses.
    """
    gaap = (facts or {}).get("facts", {}).get("us-gaap", {})
    series = [_sec_quarterly_shares(gaap.get(tag, {}).get("units", {}).get("shares"), splits)
              for tag in ("WeightedAverageNumberOfSharesOutstandingBasic",
                          "WeightedAverageNumberOfDilutedSharesOutstanding",
                          "WeightedAverageNumberOfShareOutstandingBasicAndDiluted")]
    series = [x for x in series if len(x)]
    if not series:
        return pd.Series(dtype=float)
    latest = max(x.index[-1] for x in series)
    for x in series:                      # first (preferred) tag that is up to date
        if (latest - x.index[-1]).days <= 100:
            return x
    return series[0]


def load_sec_diluted_shares(ticker: str, splits: pd.Series | None = None) -> pd.Series:
    cik = cik_for(ticker)
    if not cik:
        return pd.Series(dtype=float)
    return parse_sec_diluted_shares(company_facts(cik), splits)


ANNUAL_TAGS = {
    "rev": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
            "SalesRevenueNet", "RevenueFromContractWithCustomerIncludingAssessedTax"],
    "opinc": ["OperatingIncomeLoss"],
    "ni": ["NetIncomeLoss", "ProfitLoss"],
    # amortization of acquired intangibles (non-cash, Buffett adds it back to owner earnings)
    "amort": ["AmortizationOfIntangibleAssets", "AmortizationOfAcquiredIntangibleAssets",
              "FiniteLivedIntangibleAssetsAmortizationExpense"],
}


def parse_sec_annual(facts: dict) -> pd.DataFrame:
    """Fiscal-year revenue / operating income / net income (USD) from 10-K filings,
    latest restatement wins; index = fiscal year end, oldest first."""
    gaap = (facts or {}).get("facts", {}).get("us-gaap", {})
    cols = {}
    for key, tags in ANNUAL_TAGS.items():
        out = pd.Series(dtype=float)
        for tag in tags:
            rows = gaap.get(tag, {}).get("units", {}).get("USD")
            if not rows:
                continue
            df = pd.DataFrame(rows)
            if not {"start", "end", "val", "filed", "form"}.issubset(df.columns):
                continue
            df = df[df["form"].astype(str).str.startswith("10-K")].copy()
            for c in ("start", "end", "filed"):
                df[c] = pd.to_datetime(df[c], errors="coerce")
            df = df.dropna(subset=["start", "end", "filed", "val"])
            days = (df["end"] - df["start"]).dt.days
            df = df[(days >= 340) & (days <= 390)]
            df = df.sort_values("filed").drop_duplicates("end", keep="last")
            ser = pd.Series(df["val"].astype(float).values, index=pd.DatetimeIndex(df["end"]))
            out = out.combine_first(ser) if len(out) else ser
        cols[key] = out
    res = pd.DataFrame(cols).sort_index()
    # fiscal years only roughly 1 year apart (drop odd transition periods)
    return res[~res.index.duplicated(keep="last")]


def load_sec_annual(ticker: str) -> pd.DataFrame:
    cik = cik_for(ticker)
    if not cik:
        return pd.DataFrame()
    return parse_sec_annual(company_facts(cik))


def cik_for(ticker: str) -> int | None:
    if "." in ticker and not ticker.upper().endswith((".A", ".B")):
        return None                                   # non-US listing (e.g. .JK)
    try:
        return _cik_map().get(ticker.upper().replace(".", "-"))
    except Exception:
        return None


# ── EDGAR parsing (pure, unit-tested) ─────────────────────────────────────────
def split_factor_after(splits: pd.Series | None, when: pd.Timestamp) -> float:
    """Product of split ratios that happened strictly after `when`."""
    if splits is None or len(splits) == 0:
        return 1.0
    idx = pd.to_datetime(splits.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    s = pd.Series(splits.values, index=idx)
    after = s[(s.index > when) & (s > 0)]
    f = 1.0
    for r in after:
        f *= float(r)
    return f


def parse_edgar_quarterly(facts: dict, splits: pd.Series | None = None) -> pd.Series:
    """Company-facts JSON → split-adjusted quarterly EPS Series (index = period end)."""
    gaap = (facts or {}).get("facts", {}).get("us-gaap", {})
    rows = None
    for tag in EPS_TAGS:
        units = gaap.get(tag, {}).get("units", {})
        rows = units.get("USD/shares")
        if rows:
            break
    if not rows:
        return pd.Series(dtype=float)

    df = pd.DataFrame(rows)
    need = {"start", "end", "val", "filed"}
    if not need.issubset(df.columns):
        return pd.Series(dtype=float)
    df = df.dropna(subset=list(need)).copy()
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    df = df.dropna(subset=["start", "end", "filed"])
    df["days"] = (df["end"] - df["start"]).dt.days
    # normalise each value to today's share basis using the filing date
    df["adj"] = [float(v) / split_factor_after(splits, f) for v, f in zip(df["val"], df["filed"])]

    q = df[(df["days"] >= 70) & (df["days"] <= 110)]
    q = q.sort_values("filed").drop_duplicates("end", keep="last")      # latest restatement wins
    quarters = {r.end: (r.start, r.adj) for r in q.itertuples()}

    a = df[(df["days"] >= 340) & (df["days"] <= 390)]
    a = a.sort_values("filed").drop_duplicates(["start", "end"], keep="last")
    for r in a.itertuples():
        if any(abs((r.end - e).days) <= 5 for e in quarters):
            continue                                            # Q4 already reported
        inside = [(e, v) for e, (s, v) in quarters.items()
                  if s >= r.start - pd.Timedelta(days=5) and e < r.end - pd.Timedelta(days=5)]
        if len(inside) == 3:
            q4_start = max(e for e, _ in inside) + pd.Timedelta(days=1)
            quarters[r.end] = (q4_start, r.adj - sum(v for _, v in inside))

    if not quarters:
        return pd.Series(dtype=float)
    s = pd.Series({e: v for e, (_, v) in quarters.items()}).sort_index()
    s.index = pd.DatetimeIndex(s.index)
    return s.round(4)


def annualize(q: pd.Series, method: str = "ttm") -> pd.Series:
    """Quarterly EPS → annualised EPS. TTM only where 4 quarters are consecutive."""
    if q is None or len(q) == 0:
        return pd.Series(dtype=float)
    q = q.sort_index()
    if method == "x4":
        return q * 4
    out = {}
    for i in range(3, len(q)):
        win = q.iloc[i - 3:i + 1]
        gaps = pd.Series(win.index).diff().dt.days.dropna()
        if (gaps <= 105).all() and (gaps >= 75).all():
            out[q.index[i]] = float(win.sum())
    return pd.Series(out, dtype=float)


# ── Fallback sources ──────────────────────────────────────────────────────────
def _from_yahoo_earnings(tk) -> pd.Series:
    try:
        ed = tk.get_earnings_dates(limit=40)
    except Exception:
        return pd.Series(dtype=float)
    if ed is None or ed.empty or "Reported EPS" not in ed.columns:
        return pd.Series(dtype=float)
    s = ed["Reported EPS"].dropna()
    idx = pd.to_datetime(s.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    # announcement date → approximate fiscal quarter end (≈ 1 month earlier, month end)
    idx = (idx - pd.Timedelta(days=30)) + pd.offsets.MonthEnd(0)
    s = pd.Series(s.values.astype(float), index=idx)
    return s[~s.index.duplicated(keep="first")].sort_index()


def _from_income_stmt(tk) -> pd.Series:
    try:
        inc = tk.quarterly_income_stmt
        for lbl in ("Diluted EPS", "Basic EPS"):
            if inc is not None and lbl in inc.index:
                s = pd.to_numeric(inc.loc[lbl], errors="coerce").dropna()
                s.index = pd.to_datetime(s.index)
                return s.sort_index()
    except Exception:
        pass
    return pd.Series(dtype=float)


def _sec_error(e: Exception) -> str:
    import urllib.error
    if isinstance(e, urllib.error.HTTPError):
        if e.code in (403, 429):
            return (f"SEC menolak request (HTTP {e.code}) — isi SEC_USER_AGENT di Secrets "
                    "dengan format \"Nama email@anda.com\"")
        return f"SEC error HTTP {e.code}"
    return f"SEC tidak bisa diakses ({type(e).__name__}: {str(e)[:80]})"


def load_quarterly_eps(ticker: str, tk=None) -> tuple[pd.Series, str, str]:
    """Return (quarterly EPS series, source label, note on why SEC was not used)."""
    if tk is None:
        import yfinance as yf
        tk = yf.Ticker(ticker)
    splits = None
    try:
        splits = tk.splits
    except Exception:
        pass

    note = ""
    if "." in ticker and not ticker.upper().endswith((".A", ".B")):
        note = "saham non-AS — tidak ada di SEC"
    else:
        try:
            cik = _cik_map().get(ticker.upper().replace(".", "-"))
            if not cik:
                note = "ticker tidak ditemukan di daftar SEC"
            else:
                s = parse_edgar_quarterly(company_facts(cik), splits)
                if len(s) >= 8:
                    return s, "SEC EDGAR (10-Q/10-K, diluted GAAP EPS)", ""
                note = f"SEC hanya punya {len(s)} kuartal EPS untuk ticker ini"
        except Exception as e:
            note = _sec_error(e)
    s = _from_yahoo_earnings(tk)
    if len(s) >= 8:
        return s, "Yahoo earnings history (Reported EPS)", note
    s2 = _from_income_stmt(tk)
    if len(s2) > len(s):
        return s2, "yfinance quarterly income statement (Diluted EPS)", note
    return s, ("Yahoo earnings history (Reported EPS)" if len(s) else "tidak tersedia"), note
