"""
Fundamental Health Monitor — early warning for long-term (10y+) holdings.

Idea: a long-term holder does not care about price noise, only about whether the
*business* is deteriorating. Each check below is a "thesis breaker" signal.

    🟢 ok    – healthy
    🟡 warn  – early deterioration, review at next earnings
    🔴 red   – fundamental damage, re-examine the investment thesis
    ⚪ na    – not enough data

This module has no Streamlit dependency so it can be reused by the scheduled
alert script (health_alert.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

import valuation

REV_LABELS   = ["Total Revenue", "Revenue", "Operating Revenue"]
GP_LABELS    = ["Gross Profit"]
OPINC_LABELS = ["Operating Income", "Total Operating Income As Reported"]
EBIT_LABELS  = ["EBIT", "Operating Income"]
EBITDA_LABELS = ["EBITDA", "Normalized EBITDA"]
NI_LABELS    = ["Net Income", "Net Income Common Stockholders"]
INT_LABELS   = ["Interest Expense", "Interest Expense Non Operating"]
FCF_LABELS   = ["Free Cash Flow"]
OCF_LABELS   = ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"]
CAPEX_LABELS = ["Capital Expenditure", "Purchase Of PPE"]
SHARES_LABELS = ["Ordinary Shares Number", "Share Issued"]
DIL_SHARES_LABELS = ["Diluted Average Shares", "Basic Average Shares"]
CASH_LABELS  = ["Cash Cash Equivalents And Short Term Investments",
                "Cash And Cash Equivalents", "Cash Financial"]
DEBT_LABELS  = ["Total Debt", "Long Term Debt And Capital Lease Obligation", "Long Term Debt"]
AR_LABELS    = ["Accounts Receivable", "Receivables"]

# Growth-stage thresholds (revenue YoY %)
GROWTH_STAGE_MIN = 20     # unprofitable + growing ≥ this → judged as growth company
GROWTH_OK = 25            # growth company: ≥ 25% YoY = adequate
GROWTH_RED = 15           # growth company: < 15% YoY = growth no longer justifies burn
FLAT_BAND = 2             # |YoY| < 2% is treated as flat, not a decline

STATUS_ICON = {"ok": "🟢", "warn": "🟡", "red": "🔴", "na": "⚪"}
# Bump whenever check logic/thresholds change: the app uses it as part of the cache key
RULES_VERSION = "2026-12-24.9"

HEAVY_WARN = 3            # ≥ this many 🟡 (and no 🔴) → "Waspada berat"

OVERALL_LABEL = {
    "red":  "🔴 Fundamental Rusak — tinjau ulang tesis",
    "warn": "🟡 Waspada — pantau earnings berikutnya",
    "ok":   "🟢 Sehat",
    "na":   "⚪ Data tidak cukup",
}


# ── Data structures ───────────────────────────────────────────────────────────
@dataclass
class Check:
    name: str
    status: str          # ok | warn | red | na
    value: str
    detail: str

    @property
    def icon(self) -> str:
        return STATUS_ICON[self.status]


# ── Cycle & valuation (Buffett-style "normalized earnings") ───────────────────
CYCLE_YEARS = 10           # look-back for "normal" margins
PEAK_PP = 10               # op. margin ≥ median + 10 pp …
PEAK_RATIO = 1.3           # … and ≥ 1.3× median → likely near the top of the cycle
CYCLICAL_DROP = -40        # net income fell ≥ 40% in one year at least once
PE_RICH, PE_VERY_RICH = 35, 50   # P/E on normalized earnings
SBC_LABELS = ["Stock Based Compensation"]
AMORT_LABELS = ["Amortization Of Intangibles"]
TAX_RATE = 0.21                  # tax effect on the amortization add-back


@dataclass
class CycleInfo:
    years: int = 0
    source: str = ""
    margin_now: float | None = None        # TTM operating margin %
    margin_median: float | None = None     # median annual operating margin % (≤ 10 FY)
    worst_ni_drop: float | None = None     # worst one-year operating-profit change % (negative)
    worst_ni_year: int | None = None
    norm_net_margin: float | None = None   # median annual net margin %
    net_margin_now: float | None = None
    ttm_rev: float | None = None
    shares: float | None = None
    owner_earnings: float | None = None    # TTM net income + amortization (after tax) − SBC
    amort_ttm: float | None = None         # amortization of acquired intangibles, TTM (pre-tax)
    sbc_ttm: float | None = None
    net_cash: float | None = None
    g_analyst: float | None = None         # next-year revenue growth (consensus), %
    g_hist: float | None = None            # 5-y revenue CAGR, %

    @property
    def peak_margin(self) -> bool:
        m, med = self.margin_now, self.margin_median
        return (m is not None and med is not None and med > 0
                and m - med >= PEAK_PP and m >= med * PEAK_RATIO)

    @property
    def cyclical(self) -> bool:
        return self.worst_ni_drop is not None and self.worst_ni_drop <= CYCLICAL_DROP

    @property
    def peak_cycle(self) -> bool:
        return self.peak_margin and self.cyclical

    def eps(self, normalized: bool = True) -> float | None:
        m = self.norm_net_margin if normalized else self.net_margin_now
        if m is None or not self.ttm_rev or not self.shares or m <= 0:
            return None
        return self.ttm_rev * m / 100 / self.shares

    def pe(self, price: float | None) -> tuple[float | None, str]:
        """(P/E, basis): normalized if the history allows, else TTM."""
        if not price:
            return None, ""
        e = self.eps(True)
        if e:
            return price / e, "laba normal"
        e = self.eps(False)
        return (price / e, "laba TTM") if e else (None, "")

    def lines(self, price: float | None = None) -> list[str]:
        out = []
        if self.margin_now is not None and self.margin_median is not None:
            out.append(f"Margin operasi {self.margin_now:.0f}% (TTM) vs median {self.years} th "
                       f"{self.margin_median:.0f}%" + (" → kemungkinan dekat puncak siklus" if self.peak_margin else ""))
        if self.worst_ni_drop is not None:
            out.append(f"Penurunan laba operasi terburuk: {self.worst_ni_drop:.0f}% (FY{self.worst_ni_year})"
                       + (" → bisnis bersiklus" if self.cyclical else ""))
        pe, basis = self.pe(price)
        if pe:
            e_now = self.eps(False)
            ttm = f", P/E TTM {price / e_now:.0f}×" if e_now and basis == "laba normal" else ""
            tag = (" → sangat mahal" if pe > PE_VERY_RICH else " → mahal" if pe > PE_RICH else "")
            out.append(f"P/E {basis} {pe:.0f}×{ttm}{tag}")
        if self.amort_ttm and self.ttm_rev and self.amort_ttm >= 0.01 * self.ttm_rev:
            out.append(f"Laba disesuaikan: + amortisasi aset akuisisi ${self.amort_ttm / 1e9:,.1f}B/th "
                       f"(non-tunai, setelah pajak {TAX_RATE:.0%})")
        return out


def assess_cycle(annual: pd.DataFrame | None, ttm_rev, ttm_opinc, ttm_ni, shares,
                 source: str = "SEC 10-K", sbc_ttm=None, net_cash=None,
                 g_analyst=None, amort_ttm=None) -> CycleInfo | None:
    """Pure: annual revenue/opinc/ni history + TTM figures → CycleInfo."""
    if annual is None or not isinstance(annual, pd.DataFrame) or annual.empty or "rev" not in annual:
        return None
    a = annual.dropna(subset=["rev"])
    a = a[a["rev"] > 0].tail(CYCLE_YEARS).copy()
    if len(a) < 4:
        return None
    # add back amortization of acquired intangibles (non-cash; distorts GAAP margins after M&A)
    am = a["amort"].fillna(0).abs() if "amort" in a else pd.Series(0.0, index=a.index)
    if "opinc" in a:
        a["opinc"] = a["opinc"] + am
    if "ni" in a:
        a["ni"] = a["ni"] + am * (1 - TAX_RATE)
    amort_ttm = abs(amort_ttm) if amort_ttm else 0.0
    ci = CycleInfo(years=len(a), source=source, ttm_rev=ttm_rev, shares=shares,
                   sbc_ttm=sbc_ttm, net_cash=net_cash, g_analyst=g_analyst, amort_ttm=amort_ttm)
    if ttm_opinc is not None:
        ttm_opinc = ttm_opinc + amort_ttm
    if ttm_ni is not None:
        ttm_ni = ttm_ni + amort_ttm * (1 - TAX_RATE)
        ci.owner_earnings = ttm_ni - (sbc_ttm or 0)
    r5 = a["rev"].tail(6)
    if len(r5) >= 4 and r5.iloc[0] > 0:
        ci.g_hist = ((float(r5.iloc[-1]) / float(r5.iloc[0])) ** (1 / (len(r5) - 1)) - 1) * 100
    if "opinc" in a:
        om = (a["opinc"] / a["rev"] * 100).dropna()
        if len(om) >= 4:
            ci.margin_median = float(om.median())
    if "ni" in a:
        nm = (a["ni"] / a["rev"] * 100).dropna()
        if len(nm) >= 4:
            ci.norm_net_margin = float(nm.median())
    # cyclicality on operating income (net income is noisy: one-off tax items)
    prof = a["opinc"].dropna() if "opinc" in a and a["opinc"].notna().sum() >= 4 else \
        (a["ni"].dropna() if "ni" in a else pd.Series(dtype=float))
    drops = []
    for i in range(1, len(prof)):
        prev, cur = float(prof.iloc[i - 1]), float(prof.iloc[i])
        if prev > 0 and cur < prev:
            drops.append(((cur / prev - 1) * 100, prof.index[i].year))
    if drops:
        ci.worst_ni_drop, ci.worst_ni_year = min(drops)
    if ttm_rev and ttm_rev > 0:
        if ttm_opinc is not None:
            ci.margin_now = ttm_opinc / ttm_rev * 100
        if ttm_ni is not None:
            ci.net_margin_now = ttm_ni / ttm_rev * 100
    return ci


@dataclass
class HealthReport:
    ticker: str
    checks: list[Check] = field(default_factory=list)
    stage: str = "mature"        # "growth" | "mature" | "stalled"
    stage_reason: str = ""
    cycle: CycleInfo | None = None
    val: valuation.Valuation | None = None

    @property
    def stage_label(self) -> str:
        return {"growth": "🚀 Fase Growth",
                "stalled": "🐢 Rugi, growth lambat"}.get(self.stage, "🏛️ Mapan/Profitable")

    @property
    def n_red(self) -> int:
        return sum(c.status == "red" for c in self.checks)

    @property
    def n_warn(self) -> int:
        return sum(c.status == "warn" for c in self.checks)

    @property
    def n_valid(self) -> int:
        return sum(c.status != "na" for c in self.checks)

    @property
    def overall(self) -> str:
        if self.n_valid < 3:
            return "na"
        if self.n_red >= 1:          # only a real 🔴 check makes the thesis "broken"
            return "red"
        if self.n_warn >= 1:
            return "warn"
        return "ok"

    @property
    def label(self) -> str:
        if self.overall == "warn" and self.n_warn >= HEAVY_WARN:
            return f"🟠 Waspada berat — {self.n_warn} tanda pelemahan sekaligus, cek ulang tesis"
        return OVERALL_LABEL[self.overall]

    @property
    def issues(self) -> list[Check]:
        order = {"red": 0, "warn": 1}
        return sorted([c for c in self.checks if c.status in order],
                      key=lambda c: order[c.status])

    def to_text(self, price: float | None = None) -> str:
        """Plain-text summary (for LLM context / email)."""
        lines = [f"FUNDAMENTAL HEALTH ({self.ticker}): {self.label}",
                 f"  Stage: {self.stage_label} — {self.stage_reason}"]
        for c in self.checks:
            if c.status != "na":
                lines.append(f"  {c.icon} {c.name}: {c.value} — {c.detail}")
        if self.cycle:
            lines.append("  Siklus & valuasi: " + "; ".join(self.cycle.lines(price)))
        if self.val:
            lines.append("  DCF (revenue-driven): " + "; ".join(self.val.lines(price)))
        return "\n".join(lines)


# ── Helpers ───────────────────────────────────────────────────────────────────
def _row(df: pd.DataFrame | None, labels: list[str]) -> pd.Series | None:
    """First matching row as a float Series sorted oldest → newest."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return None
    for lbl in labels:
        if lbl in df.index:
            s = df.loc[lbl]
            if isinstance(s, pd.DataFrame):      # duplicated label
                s = s.iloc[0]
            s = pd.to_numeric(s, errors="coerce").dropna()
            if len(s) == 0:
                continue
            try:
                s.index = pd.to_datetime(s.index)
            except Exception:
                pass
            return s.sort_index()
    return None


def _drop_sparse_periods(df, min_share: float = 0.5):
    """Drop report columns that are only partly filled (e.g. Yahoo shows a new quarter's
    revenue before the rest of the statement), so every row covers the same periods."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return df
    counts = df.notna().sum()
    if counts.max() == 0:
        return df
    return df.loc[:, counts >= counts.max() * min_share]


def _align(a: pd.Series | None, b: pd.Series | None):
    """Keep only periods present in both series."""
    if a is None or b is None:
        return a, b
    idx = a.index.intersection(b.index)
    return a.loc[idx], b.loc[idx]


def _ttm(q: pd.Series | None, offset: int = 0) -> float | None:
    """Sum of 4 quarters ending `offset` quarters before the latest."""
    if q is None:
        return None
    end = len(q) - offset
    if end < 4:
        return None
    return float(q.iloc[end - 4:end].sum())


def _pct(new, old) -> float | None:
    if new is None or old is None or old == 0 or any(map(_isnan, (new, old))):
        return None
    return (new / old - 1) * 100 if old > 0 else (new - old) / abs(old) * 100


def _isnan(x) -> bool:
    try:
        return math.isnan(float(x))
    except Exception:
        return True


def _na(name: str, why: str = "data tidak tersedia") -> Check:
    return Check(name, "na", "–", why)


def _grade(value, warn, red, higher_is_bad=True) -> str:
    if higher_is_bad:
        return "red" if value >= red else ("warn" if value >= warn else "ok")
    return "red" if value <= red else ("warn" if value <= warn else "ok")


# ── Individual checks ─────────────────────────────────────────────────────────
def check_revenue_trend(rev_q, rev_a, growth_stage: bool = False) -> Check:
    name = "Pertumbuhan Revenue"
    yoy = []                                  # per-quarter YoY, newest first
    if rev_q is not None:
        for i in range(min(3, len(rev_q) - 4)):
            yoy.append(_pct(float(rev_q.iloc[-1 - i]), float(rev_q.iloc[-5 - i])))
    yoy = [y for y in yoy if y is not None]
    ann = None
    if rev_a is not None and len(rev_a) >= 2:
        ann = _pct(float(rev_a.iloc[-1]), float(rev_a.iloc[-2]))

    if not yoy and ann is None:
        return _na(name)
    latest = yoy[0] if yoy else ann
    src = "YoY kuartal terakhir" if yoy else "YoY tahunan"
    neg_q = sum(1 for y in yoy[:2] if y < -FLAT_BAND)
    if neg_q >= 2 or (ann is not None and ann < -FLAT_BAND and latest < -FLAT_BAND):
        return Check(name, "red", f"{latest:+.1f}%",
                     f"Revenue turun > {FLAT_BAND}% YoY beruntun ({src}). Bisnis menyusut.")
    if latest < 0:
        flat = latest > -FLAT_BAND
        return Check(name, "warn", f"{latest:+.1f}%",
                     f"Revenue stagnan/datar ({src})." if flat else f"Revenue turun YoY ({src}).")
    if growth_stage:
        # A cash-burning company must grow fast enough to justify the burn.
        if latest < GROWTH_RED:
            return Check(name, "red", f"{latest:+.1f}%",
                         f"Fase growth tapi revenue hanya tumbuh < {GROWTH_RED}% — "
                         "tidak cukup untuk membenarkan cash burn.")
        if latest < GROWTH_OK:
            return Check(name, "warn", f"{latest:+.1f}%",
                         f"Growth {GROWTH_RED}–{GROWTH_OK}%: kurang kencang untuk perusahaan yang masih burn cash.")
        return Check(name, "ok", f"{latest:+.1f}%", f"Growth kuat (≥ {GROWTH_OK}%) sesuai fase growth.")
    return Check(name, "ok", f"{latest:+.1f}%", f"{src} masih tumbuh.")


def check_growth_decel(rev_q, rev_a) -> Check:
    name = "Perlambatan Growth"
    if rev_a is None or len(rev_a) < 3 or rev_q is None or len(rev_q) < 5:
        return _na(name)
    r0, r1, yrs = float(rev_a.iloc[0]), float(rev_a.iloc[-1]), len(rev_a) - 1
    if r0 <= 0 or r1 <= 0:
        return _na(name)
    cagr = ((r1 / r0) ** (1 / yrs) - 1) * 100
    yoy = _pct(float(rev_q.iloc[-1]), float(rev_q.iloc[-5]))
    if yoy is None or cagr < 10:
        return Check(name, "na" if yoy is None else "ok",
                     f"{yoy:+.1f}% vs CAGR {cagr:.1f}%" if yoy is not None else "–",
                     "CAGR < 10%, cek perlambatan tidak relevan." if yoy is not None else "data tidak tersedia")
    ratio = yoy / cagr
    val = f"{yoy:+.1f}% vs CAGR {cagr:.1f}%"
    # Hyper-growth from a tiny base always "decelerates" vs its CAGR, so a slowdown
    # is only flagged when absolute growth is also low.
    if ratio < 0.25 and yoy < GROWTH_RED:
        return Check(name, "red", val, f"Growth runtuh: < 25% dari CAGR historis dan < {GROWTH_RED}%.")
    if ratio < 0.5 and yoy < GROWTH_OK:
        return Check(name, "warn", val, "Growth melambat: < 50% dari CAGR historis.")
    if ratio < 0.5:
        return Check(name, "ok", val, f"Melambat dari CAGR historis tapi masih tumbuh ≥ {GROWTH_OK}% — "
                                      "wajar saat skala bisnis membesar.")
    return Check(name, "ok", val, "Growth sejalan dengan tren historis.")


def _margin_check(name, num_q, num_a, rev_q, rev_a, warn_pp, red_pp,
                  soften_if_dollars_grow: bool = False) -> Check:
    if num_a is None or rev_a is None:
        return _na(name)
    num_q, rev_q = _align(num_q, rev_q)
    num_a, rev_a = _align(num_a, rev_a)
    if len(rev_a) == 0:
        return _na(name)
    ref = _ttm(rev_q) or float(rev_a.iloc[-1])
    a = (num_a / rev_a).dropna()
    # ignore years where revenue was < 10% of today's (pre-commercial years distort margins)
    a = a[rev_a.reindex(a.index) >= max(ref * 0.1, 1e-9)] * 100
    # current margin: TTM if we have 4 quarters, else latest annual
    cur, src = None, "TTM"
    nt, rt = _ttm(num_q), _ttm(rev_q)
    if nt is not None and rt and rt > 0:
        cur = nt / rt * 100
        base = a.iloc[:-1] if len(a) >= 3 else a          # exclude latest FY
    elif len(a) >= 2:
        cur, src, base = float(a.iloc[-1]), "FY terakhir", a.iloc[:-1]
    else:
        return _na(name)
    if len(base) == 0:
        return _na(name)
    hist = float(base.mean())
    drop = hist - cur
    val = f"{cur:.1f}% ({src}) vs rata-rata {hist:.1f}%"
    st = _grade(drop, warn_pp, red_pp)
    msg = {"red": f"Margin tergerus {drop:.1f} pp — tanda daya saing/pricing power melemah.",
           "warn": f"Margin turun {drop:.1f} pp dari rata-rata historis.",
           "ok": "Margin stabil/naik."}[st]
    if soften_if_dollars_grow and st == "red":
        g = _pct(_ttm(num_q), _ttm(num_q, offset=4))
        if g is None and len(num_a) >= 2:
            g = _pct(float(num_a.iloc[-1]), float(num_a.iloc[-2]))
        if g is not None and g >= GROWTH_STAGE_MIN:
            st = "warn"
            msg = (f"Margin turun {drop:.1f} pp, tapi laba kotor (dolar) masih tumbuh {g:+.0f}% YoY — "
                   "kemungkinan pergeseran bauran produk. Cek apakah disengaja atau karena tekanan harga.")
    return Check(name, st, val, msg)


def check_fcf(fcf_q, fcf_a, rev_q) -> Check:
    name = "Free Cash Flow"
    ttm = _ttm(fcf_q)
    if ttm is None and fcf_a is not None and len(fcf_a):
        ttm = float(fcf_a.iloc[-1])
    if ttm is None:
        return _na(name)
    prior_pos = fcf_a is not None and len(fcf_a) >= 2 and float(fcf_a.iloc[:-1].mean()) > 0
    rt = _ttm(rev_q)
    margin = f" (margin {ttm / rt * 100:+.1f}%)" if rt and rt > 0 else ""
    val = f"${ttm / 1e9:,.2f}B{margin}"
    if ttm < 0 and prior_pos:
        return Check(name, "red", val, "FCF berubah negatif padahal historis positif.")
    if ttm < 0:
        return Check(name, "warn", val, "FCF masih negatif (bisnis belum self-funding) — lihat cash runway.")
    prev = _ttm(fcf_q, offset=4)
    if prev is not None and prev > 0 and ttm < prev * 0.6:
        return Check(name, "warn", val, f"FCF turun {(1 - ttm / prev) * 100:.0f}% YoY.")
    return Check(name, "ok", val, "FCF positif.")


def check_dilution(shares_q, shares_a, dil_q, warn=3, red=7, dil_a=None, dil_sec=None) -> Check:
    """Prefer weighted diluted average shares (SEC filings, then income statement):
    balance-sheet share counts can include issued-but-unvested restricted stock (e.g. CEO awards)."""
    name = "Dilusi Saham"
    chg, src = None, ""
    if dil_sec is not None and len(dil_sec) >= 2 \
            and (pd.Timestamp.now() - dil_sec.index[-1]).days <= 200:   # ignore stale SEC data
        now = dil_sec.index[-1]
        prev = [d for d in dil_sec.index if abs((now - d).days - 365) <= 20]
        if prev:
            chg = _pct(float(dil_sec.iloc[-1]), float(dil_sec[prev[-1]]))
            src = "rata-rata saham beredar, SEC"
    fallbacks = ((dil_q, 4, "diluted avg shares"), (dil_a, 1, "diluted avg shares, tahunan"),
                 (shares_q, 4, "saham beredar"), (shares_a, 1, "saham beredar, tahunan"))
    for s, lag, label in (fallbacks if chg is None else ()):
        if s is not None and len(s) > lag:
            chg = _pct(float(s.iloc[-1]), float(s.iloc[-1 - lag]))
            if chg is not None:
                src = label
                break
    if chg is None:
        return _na(name)
    st = _grade(chg, warn, red)
    msg = {"red": "Dilusi berat — porsi kepemilikan jangka panjang tergerus.",
           "warn": f"Jumlah saham naik > {warn}%/tahun (SBC/penerbitan saham).",
           "ok": "Jumlah saham stabil/buyback."}[st]
    return Check(name, st, f"{chg:+.1f}% YoY ({src})", msg)


def check_leverage(cash, debt, ebitda_ttm, fcf_ttm) -> Check:
    name = "Utang & Likuiditas"
    if cash is None and debt is None:
        return _na(name)
    cash, debt = cash or 0.0, debt or 0.0
    net_debt = debt - cash
    # cash-burning company → runway
    if fcf_ttm is not None and fcf_ttm < 0:
        runway = cash / -fcf_ttm if fcf_ttm else float("inf")
        st = "red" if runway < 1 else ("warn" if runway < 2 else "ok")
        msg = {"red": "Kas habis < 1 tahun — risiko dilusi/utang baru tinggi.",
               "warn": "Cash runway < 2 tahun.",
               "ok": "Cash runway memadai."}[st]
        return Check(name, st, f"Runway {runway:.1f} th (kas ${cash / 1e9:.2f}B)", msg)
    if net_debt <= 0:
        return Check(name, "ok", f"Net cash ${-net_debt / 1e9:.2f}B", "Kas lebih besar dari utang.")
    if not ebitda_ttm or ebitda_ttm <= 0:
        return Check(name, "warn", f"Net debt ${net_debt / 1e9:.2f}B", "Punya net debt tapi EBITDA ≤ 0.")
    lev = net_debt / ebitda_ttm
    st = _grade(lev, 2.5, 4)
    msg = {"red": "Net debt/EBITDA > 4× — beban utang berat.",
           "warn": "Net debt/EBITDA > 2.5×.",
           "ok": "Leverage terkendali."}[st]
    return Check(name, st, f"{lev:.1f}× Net debt/EBITDA", msg)


def check_interest_cover(ebit_ttm, int_ttm) -> Check:
    name = "Interest Coverage"
    if ebit_ttm is None or not int_ttm or abs(int_ttm) < 1e6:
        return _na(name, "tidak ada beban bunga material")
    cov = ebit_ttm / abs(int_ttm)
    st = _grade(cov, 4, 1.5, higher_is_bad=False)
    msg = {"red": "Laba operasi hampir tidak cukup bayar bunga.",
           "warn": "Coverage bunga tipis (< 4×).",
           "ok": "Bunga mudah ditutup laba operasi."}[st]
    return Check(name, st, f"{cov:.1f}×", msg)


def check_profit_flip(ni_q, ni_a) -> Check:
    name = "Laba Bersih"
    ttm = _ttm(ni_q)
    if ttm is None and ni_a is not None and len(ni_a):
        ttm = float(ni_a.iloc[-1])
    if ttm is None:
        return _na(name)
    prev = _ttm(ni_q, offset=4)
    if prev is None and ni_a is not None and len(ni_a) >= 2:
        prev = float(ni_a.iloc[-2])
    hist_pos = ni_a is not None and len(ni_a) >= 3 and float(ni_a.iloc[:-1].mean()) > 0
    val = f"${ttm / 1e9:,.2f}B TTM"
    if ttm < 0 and ((prev is not None and prev > 0) or hist_pos):
        return Check(name, "red", val, "Berbalik dari untung menjadi rugi.")
    if prev is not None and prev > 0 and ttm < prev * 0.5:
        return Check(name, "warn", val, f"Laba turun {(1 - ttm / prev) * 100:.0f}% YoY.")
    if ttm < 0:
        return Check(name, "warn", val, "Masih rugi bersih.")
    return Check(name, "ok", val, "Profitabel.")


def check_receivables(ar_q, rev_q) -> Check:
    """Days sales outstanding (DSO) now vs a year ago — robust to tiny receivable bases."""
    name = "Kualitas Revenue (Piutang)"
    if ar_q is None or rev_q is None or len(ar_q) < 2 or len(rev_q) < 2:
        return _na(name)

    def dso_at(d):
        if d not in rev_q.index or rev_q[d] <= 0:
            return None
        return float(ar_q[d]) / float(rev_q[d]) * 91

    common = [d for d in ar_q.index if d in rev_q.index]
    if len(common) < 2:
        return _na(name)
    now = common[-1]
    year_ago = [d for d in common if abs((now - d).days - 365) <= 45]
    then = year_ago[-1] if year_ago else common[0]
    d1, d0 = dso_at(now), dso_at(then)
    if d1 is None or d0 is None:
        return _na(name)
    up = d1 - d0
    val = f"DSO {d0:.0f} → {d1:.0f} hari"
    if up >= 30 and d1 >= 60:
        st = "red"
    elif up >= 10 and d1 >= 20:
        st = "warn"
    else:
        st = "ok"
    msg = {"red": f"Waktu penagihan melonjak {up:.0f} hari — penagihan memburuk atau penjualan dipaksakan; cek 10-Q.",
           "warn": f"Waktu penagihan naik {up:.0f} hari. Bisa karena model bisnis baru/akuisisi "
                   "(mis. penjualan via mitra/asuransi) atau penagihan melambat — cek 10-Q.",
           "ok": "Piutang sejalan dengan revenue."}[st]
    return Check(name, st, val, msg)


def check_estimate_revisions(eps_trend: pd.DataFrame | None, growth_stage: bool = False) -> Check:
    name = "Revisi Estimasi EPS (Analis)"
    if eps_trend is None or not isinstance(eps_trend, pd.DataFrame) or eps_trend.empty:
        return _na(name)
    row = None
    for period in ("+1y", "0y"):
        if period in eps_trend.index:
            row = eps_trend.loc[period]
            break
    if row is None or "current" not in row or "90daysAgo" not in row:
        return _na(name)
    cur, old = row["current"], row["90daysAgo"]
    if _isnan(cur) or _isnan(old):
        return _na(name)
    cur, old = float(cur), float(old)
    # % change with a floor on the denominator: tiny/negative EPS makes raw % explode
    chg = (cur - old) / max(abs(old), 0.10) * 100
    val = f"{old:+.2f} → {cur:+.2f} (90 hari)"
    st = _grade(chg, -10, -20, higher_is_bad=False)
    flip = old > 0 >= cur
    msg = {"red": ("Estimasi EPS berbalik dari untung ke rugi dalam 90 hari — ada masalah nyata."
                   if flip else "Analis memangkas estimasi laba > 20% dalam 90 hari — ada masalah nyata."),
           "warn": "Estimasi laba diturunkan > 10% dalam 90 hari.",
           "ok": "Estimasi laba stabil/naik — penurunan harga kemungkinan bukan karena bisnis."}[st]
    if growth_stage and st == "red":
        st = "warn"
        msg = ("Estimasi EPS turun tajam" + (" (berbalik ke rugi)" if flip else "")
               + ". Untuk fase growth EPS sering terdistorsi pos non-tunai — cek penyebabnya, "
               "tapi yang utama tetap growth revenue & tren burn.")
    return Check(name, st, val, msg)


def _margin_trend(num_q, num_a, rev_q, rev_a):
    """(current margin %, year-ago margin %, source) — TTM vs prior TTM, else annual."""
    num_q, rev_q = _align(num_q, rev_q)
    cur, prev = _ttm(num_q), _ttm(num_q, offset=4)
    rc, rp = _ttm(rev_q), _ttm(rev_q, offset=4)
    if None not in (cur, prev, rc, rp) and rc > 0 and rp > 0:
        return cur / rc * 100, prev / rp * 100, "TTM vs TTM tahun lalu"
    if num_a is not None and rev_a is not None:
        m = (num_a / rev_a.reindex(num_a.index)).dropna()
        m = m[rev_a.reindex(m.index) > 0] * 100
        if len(m) >= 1 and cur is not None and rc and rc > 0:
            return cur / rc * 100, float(m.iloc[-1]), "TTM vs FY terakhir"
        if len(m) >= 2:
            return float(m.iloc[-1]), float(m.iloc[-2]), "FY vs FY sebelumnya"
    return None


def _burn_check(name, what, num_q, num_a, rev_q, rev_a) -> Check:
    """Growth-stage: negative margin is fine as long as it is improving (operating leverage)."""
    t = _margin_trend(num_q, num_a, rev_q, rev_a)
    if t is None:
        return _na(name)
    cur, prev, src = t
    delta = cur - prev
    val = f"{cur:+.1f}% (dari {prev:+.1f}%, {src})"
    if cur >= 0:
        return Check(name, "ok", val, f"{what} sudah positif.")
    if delta >= 0:
        return Check(name, "ok", val,
                     f"{what} masih negatif tapi membaik {delta:+.1f} pp — skala bisnis mulai bekerja.")
    st = _grade(-delta, 3, 15)
    msg = {"red": f"{what} memburuk {delta:.1f} pp — makin besar, makin boros (tidak ada operating leverage).",
           "warn": f"{what} memburuk {delta:.1f} pp dibanding tahun lalu.",
           "ok": f"{what} relatif stabil ({delta:+.1f} pp)."}[st]
    return Check(name, st, val, msg)


def check_forward_growth(rev_est: pd.DataFrame | None, growth_stage: bool) -> Check:
    name = "Ekspektasi Growth Analis (thn depan)"
    if rev_est is None or not isinstance(rev_est, pd.DataFrame) or rev_est.empty \
            or "growth" not in rev_est.columns:
        return _na(name)
    for period in ("+1y", "0y"):
        if period in rev_est.index and not _isnan(rev_est.loc[period, "growth"]):
            g = float(rev_est.loc[period, "growth"]) * 100
            break
    else:
        return _na(name)
    val = f"{g:+.1f}% revenue"
    if growth_stage:
        if g < GROWTH_RED:
            return Check(name, "red", val, f"Analis memperkirakan growth < {GROWTH_RED}% — fase growth bisa berakhir sebelum profitable.")
        if g < GROWTH_STAGE_MIN:
            return Check(name, "warn", val, "Ekspektasi growth melambat di bawah 20%.")
        return Check(name, "ok", val, "Analis memperkirakan growth tetap kuat.")
    if g < 0:
        return Check(name, "warn", val, "Analis memperkirakan revenue menyusut.")
    return Check(name, "ok", val, "Ekspektasi revenue tumbuh.")


def classify_stage(rev_q, rev_a, fcf_ttm, ni_ttm) -> tuple[str, str]:
    """Growth stage = still burning cash / loss-making but with a high-growth history."""
    unprofitable = (fcf_ttm is not None and fcf_ttm < 0) or (ni_ttm is not None and ni_ttm < 0)
    yoy = None
    if rev_q is not None and len(rev_q) >= 5:
        yoy = _pct(float(rev_q.iloc[-1]), float(rev_q.iloc[-5]))
    cagr = None
    if rev_a is not None and len(rev_a) >= 3 and rev_a.iloc[0] > 0 and rev_a.iloc[-1] > 0:
        cagr = ((float(rev_a.iloc[-1]) / float(rev_a.iloc[0])) ** (1 / (len(rev_a) - 1)) - 1) * 100
    fast = max([x for x in (yoy, cagr) if x is not None], default=None)
    if unprofitable and fast is not None and fast >= GROWTH_STAGE_MIN:
        return "growth", (f"belum profitable/FCF negatif, revenue tumbuh {fast:.0f}% — "
                          "dinilai dari kecukupan growth & tren burn, bukan dari FCF negatif.")
    if unprofitable:
        return "stalled", ("belum profitable dan growth < 20% — tidak memenuhi syarat fase growth, "
                          "jadi FCF/laba negatif dihitung sebagai kelemahan.")
    return "mature", "profitable — dinilai dengan standar perusahaan mapan."


# ── Main entry points ─────────────────────────────────────────────────────────
def fetch_raw(ticker: str, tk=None) -> dict:
    """Fetch all statements needed for the health check (network).

    Pass an existing yf.Ticker as `tk` to reuse statements it already downloaded.
    """
    if tk is None:
        import yfinance as yf
        tk = yf.Ticker(ticker)
    raw = {}
    for key, attr in [
        ("inc_q", "quarterly_income_stmt"), ("inc_a", "income_stmt"),
        ("bs_q", "quarterly_balance_sheet"), ("bs_a", "balance_sheet"),
        ("cf_q", "quarterly_cashflow"), ("cf_a", "cashflow"),
        ("eps_trend", "eps_trend"), ("rev_est", "revenue_estimate"),
    ]:
        try:
            raw[key] = getattr(tk, attr)
        except Exception:
            raw[key] = None
    try:                                   # SEC diluted weighted shares (US filers only)
        import eps
        raw["dil_sec"] = eps.load_sec_diluted_shares(ticker, getattr(tk, "splits", None))
    except Exception:
        raw["dil_sec"] = None
    try:
        import eps
        raw["sec_annual"] = eps.load_sec_annual(ticker)
    except Exception:
        raw["sec_annual"] = None
    import time
    for attempt in range(2):            # Yahoo intermittently answers 401/429 — retry once
        try:
            info = tk.info or {}
            raw["info"] = {"beta": info.get("beta"), "sector": info.get("sector")}
        except Exception:
            raw["info"] = {}
        if not isinstance(raw.get("rev_est"), pd.DataFrame) or raw["rev_est"].empty:
            try:
                raw["rev_est"] = tk.revenue_estimate
            except Exception:
                raw["rev_est"] = None
        if raw["info"].get("sector") and isinstance(raw.get("rev_est"), pd.DataFrame):
            break
        if attempt == 0:
            time.sleep(1.5)
    raw["rf"] = risk_free_rate()
    return raw


_RF_CACHE: dict = {}


def risk_free_rate() -> float | None:
    """10-y US Treasury yield (fraction) from Yahoo ^TNX, cached per day."""
    day = pd.Timestamp.now().strftime("%Y-%m-%d")
    if day not in _RF_CACHE:
        try:
            import yfinance as yf
            c = yf.Ticker("^TNX").history(period="10d")["Close"].dropna()
            _RF_CACHE[day] = float(c.iloc[-1]) / 100 if len(c) else None
        except Exception:
            _RF_CACHE[day] = None
    return _RF_CACHE[day]


def assess(ticker: str, raw: dict) -> HealthReport:
    """Pure function: raw statements → HealthReport."""
    inc_q, inc_a, bs_q, bs_a, cf_q, cf_a = (
        _drop_sparse_periods(raw.get(k)) for k in ("inc_q", "inc_a", "bs_q", "bs_a", "cf_q", "cf_a"))

    rev_q, rev_a = _row(inc_q, REV_LABELS), _row(inc_a, REV_LABELS)
    fcf_q, fcf_a = _row(cf_q, FCF_LABELS), _row(cf_a, FCF_LABELS)
    if fcf_q is None:                                     # OCF − capex fallback
        ocf, cap = _row(cf_q, OCF_LABELS), _row(cf_q, CAPEX_LABELS)
        if ocf is not None:
            fcf_q = ocf - (cap.reindex(ocf.index).fillna(0).abs() if cap is not None else 0)

    bs = bs_q if bs_q is not None and not getattr(bs_q, "empty", True) else bs_a
    cash_s, debt_s = _row(bs, CASH_LABELS), _row(bs, DEBT_LABELS)
    cash = float(cash_s.iloc[-1]) if cash_s is not None else None
    debt = float(debt_s.iloc[-1]) if debt_s is not None else (0.0 if cash is not None else None)

    def ttm_or_annual(labels):
        v = _ttm(_row(inc_q, labels))
        if v is None:
            a = _row(inc_a, labels)
            v = float(a.iloc[-1]) if a is not None and len(a) else None
        return v

    fcf_ttm = _ttm(fcf_q)
    if fcf_ttm is None and fcf_a is not None and len(fcf_a):
        fcf_ttm = float(fcf_a.iloc[-1])

    ni_q, ni_a = _row(inc_q, NI_LABELS), _row(inc_a, NI_LABELS)
    ni_ttm = _ttm(ni_q)
    if ni_ttm is None and ni_a is not None and len(ni_a):
        ni_ttm = float(ni_a.iloc[-1])
    stage, why = classify_stage(rev_q, rev_a, fcf_ttm, ni_ttm)
    growth = stage == "growth"

    rep = HealthReport(ticker, stage=stage, stage_reason=why)
    if growth:
        cash_checks = [
            _burn_check("Tren Cash Burn (FCF Margin)", "FCF margin", fcf_q, fcf_a, rev_q, rev_a),
            # operating (not net) margin: net income of early-stage companies is often
            # distorted by non-cash items (warrant revaluation, related-party interest)
            (_burn_check("Tren Rugi Operasi (Op. Margin)", "Operating margin",
                         _row(inc_q, OPINC_LABELS), _row(inc_a, OPINC_LABELS), rev_q, rev_a)
             if _row(inc_q, OPINC_LABELS) is not None or _row(inc_a, OPINC_LABELS) is not None
             else _burn_check("Tren Kerugian (Net Margin)", "Net margin", ni_q, ni_a, rev_q, rev_a)),
        ]
    else:
        cash_checks = [check_fcf(fcf_q, fcf_a, rev_q), check_profit_flip(ni_q, ni_a)]
    rep.checks = [
        check_revenue_trend(rev_q, rev_a, growth_stage=growth),
        check_forward_growth(raw.get("rev_est"), growth),
        check_growth_decel(rev_q, rev_a),
        _margin_check("Gross Margin", _row(inc_q, GP_LABELS), _row(inc_a, GP_LABELS),
                      rev_q, rev_a, warn_pp=3, red_pp=7, soften_if_dollars_grow=True),
        *([] if growth else [
            _margin_check("Operating Margin", _row(inc_q, OPINC_LABELS), _row(inc_a, OPINC_LABELS),
                          rev_q, rev_a, warn_pp=5, red_pp=10)]),
        *cash_checks,
        check_dilution(_row(bs_q, SHARES_LABELS), _row(bs_a, SHARES_LABELS),
                       _row(inc_q, DIL_SHARES_LABELS),
                       *((5, 10) if growth else (3, 7)),
                       dil_a=_row(inc_a, DIL_SHARES_LABELS), dil_sec=raw.get("dil_sec")),
        check_leverage(cash, debt, ttm_or_annual(EBITDA_LABELS), fcf_ttm),
        (_na("Interest Coverage", "tidak relevan untuk fase growth (laba operasi memang negatif) — lihat cash runway")
         if growth else check_interest_cover(ttm_or_annual(EBIT_LABELS), ttm_or_annual(INT_LABELS))),
        check_receivables(_row(bs_q, AR_LABELS), rev_q),
        check_estimate_revisions(raw.get("eps_trend"), growth),
    ]
    # P/E-based valuation only makes sense for profitable (mature) companies
    rep.cycle = (_cycle_from_raw(raw, inc_q, inc_a, rev_q, rev_a, ni_q, cf_q, cf_a, cash, debt)
                 if stage == "mature" else None)
    rep.val = _valuation_from_raw(raw, inc_q, inc_a, rev_q, rev_a, cf_q, cf_a, cash, debt, growth)
    return rep


def _annual_frame(raw, inc_a, rev_a, cf_a) -> tuple[pd.DataFrame | None, str]:
    """Annual rev/opinc/ni/amort history: SEC 10-K when available, else Yahoo annual."""
    annual, src = raw.get("sec_annual"), "SEC 10-K"
    if annual is None or not isinstance(annual, pd.DataFrame) or len(annual.dropna(subset=["rev"])) < 4:
        annual = pd.DataFrame({"rev": rev_a, "opinc": _row(inc_a, OPINC_LABELS),
                               "ni": _row(inc_a, NI_LABELS),
                               "amort": _row(cf_a, AMORT_LABELS)}) if rev_a is not None else None
        src = "Yahoo (tahunan)"
    # fill fiscal years SEC left untagged with Yahoo's annual cash-flow amortization (by year)
    y_am = _row(cf_a, AMORT_LABELS)
    if annual is not None and y_am is not None and len(y_am):
        annual = annual.copy()
        if "amort" not in annual:
            annual["amort"] = float("nan")
        by_year = {d.year: abs(float(v)) for d, v in y_am.items()}
        annual["amort"] = [v if pd.notna(v) else by_year.get(d.year, float("nan"))
                           for d, v in zip(annual.index, annual["amort"])]
    return annual, src


def _shares(raw, inc_q, inc_a) -> float | None:
    dil = raw.get("dil_sec")
    if dil is not None and len(dil):
        return float(dil.iloc[-1])
    sq = _row(inc_q, DIL_SHARES_LABELS)
    if sq is None:
        sq = _row(inc_a, DIL_SHARES_LABELS)
    return float(sq.iloc[-1]) if sq is not None and len(sq) else None


def _amort_ttm(cf_q, annual) -> float | None:
    amort = _ttm(_row(cf_q, AMORT_LABELS))
    if amort is None and annual is not None and "amort" in annual:
        am_a = annual["amort"].dropna()
        # latest fiscal year as TTM proxy (amortization schedules move slowly)
        if len(am_a) and (pd.Timestamp.now() - am_a.index[-1]).days <= 460:
            amort = float(am_a.iloc[-1])
    return abs(amort) if amort else None


def _analyst_estimates(est) -> dict | None:
    """Yahoo revenue_estimate → {"y1": (low, avg, high), "y2": (...), "n": analysts}: revenue ($)
    for the current and next fiscal year."""
    if not isinstance(est, pd.DataFrame) or not {"low", "avg", "high"} <= set(est.columns):
        return None
    if "0y" not in est.index or "+1y" not in est.index:
        return None
    try:
        r0, r1 = est.loc["0y"], est.loc["+1y"]
        y1 = tuple(float(r0[k]) for k in ("low", "avg", "high"))
        y2 = tuple(float(r1[k]) for k in ("low", "avg", "high"))
        if min(y1 + y2) <= 0:
            return None
        if any(_isnan(x) for x in y1 + y2):
            return None
        n = r1.get("numberOfAnalysts")
        return {"y1": y1, "y2": y2, "n": int(n) if n is not None and not _isnan(n) else None}
    except Exception:
        return None


def _sales_to_capital(cf_a, rev_a, annual) -> tuple[float | None, str]:
    """Revenue added per $1 of net reinvestment (capex − depreciation + working capital), from
    the last years of cash-flow statements."""
    capex, da, wc = (_row(cf_a, CAPEX_LABELS), _row(cf_a, ["Depreciation And Amortization",
                                                            "Depreciation Amortization Depletion"]),
                     _row(cf_a, ["Change In Working Capital"]))
    if capex is None or rev_a is None or len(rev_a) < 3:
        return None, ""
    am = _row(cf_a, AMORT_LABELS)
    yrs = [d for d in capex.index if d in rev_a.index][-3:]      # reinvestment years
    if len(yrs) < 2:
        return None, ""
    reinv = 0.0
    for d in yrs:
        dep = float(da.get(d, 0.0)) if da is not None else 0.0
        dep -= abs(float(am.get(d, 0.0))) if am is not None else 0.0   # acquired-intangible amortization is not upkeep
        chg = float(wc.get(d, 0.0)) if wc is not None else 0.0
        reinv += abs(float(capex[d])) - max(dep, 0.0) - chg            # cash used by working capital is negative
    prev = [d for d in rev_a.index if d < yrs[0]]
    if not prev:
        return None, ""
    d_rev = float(rev_a[yrs[-1]]) - float(rev_a[prev[-1]])
    n = len(yrs)
    if d_rev <= 0:
        return None, f"Revenue tidak tumbuh {n} th terakhir — rasio histori tidak bermakna."
    if reinv <= 0:
        return valuation.S2C_MAX, (f"{n} th terakhir revenue naik ${d_rev / 1e9:,.1f}B hampir tanpa investasi bersih "
                                   f"→ dibatasi ${1 / valuation.S2C_MAX:.2f} per $1 revenue.")
    s2c = d_rev / reinv
    note = ""
    if s2c < valuation.S2C_MIN or s2c > valuation.S2C_MAX:
        note = f" (dibatasi {valuation.S2C_MIN}–{valuation.S2C_MAX}×)"
    return s2c, (f"Histori {n} th: revenue naik ${d_rev / 1e9:,.1f}B dengan investasi bersih ${reinv / 1e9:,.1f}B "
                 f"(capex − depresiasi + modal kerja) → {s2c:.1f}× revenue per $1 modal{note}.")


def _valuation_from_raw(raw, inc_q, inc_a, rev_q, rev_a, cf_q, cf_a, cash, debt, growth_stage):
    try:
        annual, _ = _annual_frame(raw, inc_a, rev_a, cf_a)
        opq, rq = _align(_row(inc_q, OPINC_LABELS), rev_q)
        rev0 = _ttm(rq) or _ttm(rev_q)
        op0 = _ttm(opq)
        if (rev0 is None or op0 is None) and rev_a is not None and len(rev_a):
            oa = _row(inc_a, OPINC_LABELS)
            rev0 = float(rev_a.iloc[-1])
            op0 = float(oa.iloc[-1]) if oa is not None and len(oa) else None
        if not rev0 or op0 is None:
            return None
        amort = _amort_ttm(cf_q, annual) or 0.0
        margin0 = (op0 + amort) / rev0 * 100
        med = best = g_hist = None
        yrs = 0
        if annual is not None and "opinc" in annual:
            a = annual.dropna(subset=["rev", "opinc"])
            a = a[a["rev"] > 0].tail(CYCLE_YEARS)
            if len(a):
                am = a["amort"].fillna(0).abs() if "amort" in a else 0.0
                om = (a["opinc"] + am) / a["rev"] * 100
                yrs = len(om)
                if yrs >= 3:
                    med, best = float(om.median()), float(om.max())
            r5 = annual["rev"].dropna().tail(6)
            if len(r5) >= 4 and r5.iloc[0] > 0:
                g_hist = ((float(r5.iloc[-1]) / float(r5.iloc[0])) ** (1 / (len(r5) - 1)) - 1) * 100
        s2c, s2c_why = _sales_to_capital(cf_a, rev_a, annual)
        info = raw.get("info") or {}
        nc = (cash or 0.0) - (debt or 0.0) if cash is not None else 0.0
        return valuation.build(
            rev0=rev0, margin0=margin0, shares=_shares(raw, inc_q, inc_a), net_cash=nc,
            est=_analyst_estimates(raw.get("rev_est")), g_hist=g_hist, hist_median=med,
            hist_best=best, hist_years=yrs, sector=info.get("sector"), beta=info.get("beta"),
            rf=raw.get("rf"), s2c=s2c, s2c_why=s2c_why, growth_stage=growth_stage)
    except Exception:
        return None


def _cycle_from_raw(raw, inc_q, inc_a, rev_q, rev_a, ni_q, cf_q=None, cf_a=None,
                    cash=None, debt=None) -> CycleInfo | None:
    try:
        annual, src = _annual_frame(raw, inc_a, rev_a, cf_a)
        opq, rq = _align(_row(inc_q, OPINC_LABELS), rev_q)
        niq, rq2 = _align(ni_q, rev_q)
        ttm_rev = _ttm(rq) or _ttm(rq2) or _ttm(rev_q)
        shares = _shares(raw, inc_q, inc_a)
        sbc = _ttm(_row(cf_q, SBC_LABELS))
        if sbc is None:
            sa = _row(cf_a, SBC_LABELS)
            sbc = float(sa.iloc[-1]) if sa is not None and len(sa) else None
        g_an = None
        est = raw.get("rev_est")
        if isinstance(est, pd.DataFrame) and "growth" in est.columns:
            for per in ("+1y", "0y"):
                if per in est.index and not _isnan(est.loc[per, "growth"]):
                    g_an = float(est.loc[per, "growth"]) * 100
                    break
        nc = (cash or 0.0) - (debt or 0.0) if cash is not None else None
        amort = _amort_ttm(cf_q, annual)
        return assess_cycle(annual, ttm_rev, _ttm(opq), _ttm(niq), shares, src,
                            sbc_ttm=sbc, net_cash=nc, g_analyst=g_an, amort_ttm=amort)
    except Exception:
        return None


def run_health_check(ticker: str) -> HealthReport:
    return assess(ticker, fetch_raw(ticker))


# ── Price dislocation + DCA signal ────────────────────────────────────────────
@dataclass
class PriceSignal:
    price: float | None = None
    drawdown: float | None = None     # % from 52-week high (negative)
    ret_1m: float | None = None       # % change over ~21 trading days
    vs_ma200: float | None = None     # % vs 200-day SMA


def price_signal(close: pd.Series | None) -> PriceSignal:
    if close is None or len(close.dropna()) < 22:
        return PriceSignal()
    c = close.dropna()
    p = float(c.iloc[-1])
    hi = float(c.tail(252).max())
    ma200 = float(c.tail(200).mean()) if len(c) >= 200 else None
    return PriceSignal(
        price=p,
        drawdown=(p / hi - 1) * 100 if hi > 0 else None,
        ret_1m=(p / float(c.iloc[-22]) - 1) * 100,
        vs_ma200=(p / ma200 - 1) * 100 if ma200 else None,
    )


# DCA tiers, best first
DCA_STRONG = "🟢🟢 DCA Agresif"
DCA_BUY    = "🟢 Zona DCA"
DCA_NORMAL = "⚪ DCA rutin"
DCA_CAUTION = "🟡 DCA hati-hati"
DCA_STOP   = "⛔ Stop DCA"
DCA_NA     = "– Data kurang"
DCA_RANK = {DCA_STRONG: 0, DCA_BUY: 1, DCA_CAUTION: 2, DCA_NORMAL: 3, DCA_STOP: 4, DCA_NA: 5}


def dca_signal(rep: HealthReport, px: PriceSignal) -> tuple[str, str]:
    """Combine fundamental health with price weakness.

    Fundamental sehat + harga turun → tambah DCA. Fundamental rusak → hentikan
    DCA sampai tesis dicek ulang (jangan averaging down ke bisnis yang memburuk).
    """
    if rep.overall == "red":
        return DCA_STOP, "Fundamental rusak — jangan averaging down sebelum tesis dicek ulang."
    if px.drawdown is None:
        return DCA_NA, "Data harga tidak tersedia."
    dd, m1, ma = px.drawdown, px.ret_1m or 0.0, px.vs_ma200
    below_ma = ma is not None and ma < 0
    reasons = [f"{dd:.0f}% dari high 52w"]
    if below_ma:
        reasons.append(f"{ma:+.0f}% vs MA200")
    if m1 <= -10:
        reasons.append(f"{m1:+.0f}% 1 bulan")
    why = ", ".join(reasons)

    if rep.overall == "na":
        return DCA_NA, "Data fundamental tidak cukup untuk menilai."
    if rep.overall == "warn":
        if dd <= -15 or below_ma:
            return DCA_CAUTION, f"Harga turun ({why}) tapi ada {rep.n_warn} tanda waspada — porsi DCA normal, jangan dipercepat."
        return DCA_NORMAL, "Ada tanda waspada; harga belum diskon."
    # overall == ok
    if dd <= -30 or (dd <= -20 and below_ma):
        sig, msg = DCA_STRONG, f"Fundamental sehat, harga diskon dalam ({why})."
    elif dd <= -15 or below_ma or m1 <= -10:
        sig, msg = DCA_BUY, f"Fundamental sehat, harga sedang turun ({why})."
    else:
        return DCA_NORMAL, f"Fundamental sehat, harga dekat high ({dd:.0f}%)."
    return _apply_cycle_cap(sig, msg, rep.cycle, px.price, rep.val)


def cycle_risks(ci: CycleInfo | None, price: float | None,
                val: valuation.Valuation | None = None) -> tuple[str | None, list[str]]:
    """(tier cap or None, reasons) from cycle & valuation — never flags the business as broken."""
    reasons = []
    pe = None
    if ci is not None:
        pe, basis = ci.pe(price)
        if ci.peak_cycle:
            reasons.append(f"laba kemungkinan di puncak siklus (margin operasi {ci.margin_now:.0f}% vs "
                           f"median {ci.years} th {ci.margin_median:.0f}%, laba operasi pernah turun "
                           f"{ci.worst_ni_drop:.0f}% di FY{ci.worst_ni_year})")
        if pe and pe > PE_RICH:
            reasons.append(f"valuasi {'sangat ' if pe > PE_VERY_RICH else ''}mahal (P/E {basis} {pe:.0f}×)")
    use_dcf = val is not None and price and not val.speculative
    above_bull = bool(use_dcf and price > val.bull)
    above_mod = bool(use_dcf and price > val.moderate)
    if above_bull:
        reasons.append(f"harga di atas DCF skenario bull (${val.bull:,.0f})")
    elif above_mod:
        reasons.append(f"harga di atas DCF skenario moderat (${val.moderate:,.0f})")
    if not reasons:
        return None, []
    severe = ((pe is not None and pe > PE_VERY_RICH)
              or (ci is not None and ci.peak_cycle and pe is not None and pe > PE_RICH) or above_bull)
    return (DCA_NORMAL if severe else DCA_BUY), reasons


def _apply_cycle_cap(sig: str, msg: str, ci: CycleInfo | None, price: float | None,
                     val: valuation.Valuation | None = None) -> tuple[str, str]:
    cap, reasons = cycle_risks(ci, price, val)
    if cap is None or DCA_RANK[sig] >= DCA_RANK[cap]:
        return sig, msg
    return cap, (f"{msg} Diturunkan dari {sig}: " + "; ".join(reasons)
                 + " — porsi DCA normal, jangan dipercepat.")
