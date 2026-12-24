"""Revenue-driven 3-scenario DCF (free cash flow to the firm) — pure, no network.

Every assumption carries its source and reason so the projection can be checked:

  revenue  : analyst consensus low / avg / high for the next two fiscal years, then growth
             fades linearly to the terminal rate by year 10
  margin   : operating margin moves from today's (TTM, amortization of acquired intangibles
             added back) to a scenario target taken from the company's own 10-y history,
             or from a sector benchmark when it has no profitable history
  reinvest : each extra $1 of revenue needs $1 / (sales-to-capital) of net capex + working
             capital, measured from the company's last years of cash-flow statements
  discount : risk-free (10-y Treasury) + adjusted beta × equity risk premium
  terminal : growth 3%, reinvestment = g / ROIC (bear: ROIC = discount rate → growth adds no value)

SBC is treated as a real expense (it is already inside GAAP operating income).
"""
from __future__ import annotations

from dataclasses import dataclass, field

TAX = 0.21
TG = 0.03                    # terminal growth
ERP = 0.05                   # equity risk premium
RF_DEFAULT = 0.0425
R_MIN, R_MAX = 0.075, 0.13
FADE_CAP = 0.30              # growth above 30%/yr rarely lasts beyond the analyst window
YEARS = 10
S2C_DEFAULT, S2C_MIN, S2C_MAX = 2.0, 0.8, 5.0
MARGIN_CAP = 60.0
SPEC_REVENUE = 1e9
ROIC_BASE, ROIC_BULL = 0.15, 0.20

# Rough mature operating margins by Yahoo sector (%, after SBC) — used only for
# companies without a profitable history; shown to the user as a benchmark.
SECTOR_MARGIN = {
    "Technology": 25, "Communication Services": 20, "Healthcare": 15,
    "Consumer Cyclical": 10, "Consumer Defensive": 8, "Industrials": 12,
    "Financial Services": 25, "Energy": 12, "Basic Materials": 12,
    "Real Estate": 30, "Utilities": 20,
}
SECTOR_DEFAULT = 12


def fmt_growth(ig: float | None) -> str:
    """Implied revenue growth for display (search range is −30% … +100%)."""
    if ig is None:
        return "> +100%/th"
    if ig <= -29.9:
        return "≤ −30%/th"
    return f"{ig:+.0f}%/th"


def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


@dataclass
class Scenario:
    name: str
    g: list[float]               # revenue growth per year (fractions), 10 values
    m_target: float              # operating margin reached (%)
    conv_years: int              # years to reach it
    roic_tv: float
    value: float = 0.0           # per share (≥ 0)
    rev10: float = 0.0
    why_growth: str = ""
    why_margin: str = ""
    why_roic: str = ""


@dataclass
class Valuation:
    rev0: float
    margin0: float               # TTM operating margin % (amortization added back)
    shares: float
    net_cash: float
    r: float
    s2c: float
    rf: float = RF_DEFAULT
    beta_raw: float | None = None
    beta_adj: float = 1.0
    sector: str | None = None
    s2c_why: str = ""
    r_why: str = ""
    hist_median: float | None = None
    hist_best: float | None = None
    hist_years: int = 0
    g_hist: float | None = None
    n_analysts: int | None = None
    est_source: str = ""
    speculative: bool = False
    scenarios: dict[str, Scenario] = field(default_factory=dict)

    # ── convenience ──
    @property
    def bear(self) -> float:
        return self.scenarios["bear"].value

    @property
    def moderate(self) -> float:
        return self.scenarios["base"].value

    @property
    def bull(self) -> float:
        return self.scenarios["bull"].value

    @property
    def sector_margin(self) -> float:
        return SECTOR_MARGIN.get(self.sector or "", SECTOR_DEFAULT)

    def zone(self, price: float | None) -> str:
        if not price:
            return "–"
        if price <= self.bear:
            return "🟢 < Bear"
        if price <= self.moderate:
            return "🟢 Wajar"
        if price <= self.bull:
            return "🟡 > Moderat"
        return "🔴 > Bull"

    def position(self, price: float | None) -> str:
        if not price:
            return ""
        if price <= self.bear:
            return "di bawah nilai skenario bear — margin of safety besar"
        if price <= self.moderate:
            return "antara bear dan moderat — harga wajar dengan margin of safety"
        if price <= self.bull:
            return "di atas moderat — harga sudah mengasumsikan skenario optimistis"
        return "di atas skenario bull — mahal bahkan dengan asumsi optimistis"

    # ── engine ──
    def _value(self, g: list[float], m_target: float, conv: int, roic: float,
               r: float | None = None) -> tuple[float, float]:
        r = self.r if r is None else r
        rev, pv = self.rev0, 0.0
        for t in range(1, YEARS + 1):
            new = rev * (1 + g[t - 1])
            m = self.margin0 + (m_target - self.margin0) * min(t / conv, 1.0)
            ebit = new * m / 100
            nopat = ebit * (1 - TAX) if ebit > 0 else ebit
            fcff = nopat - max(new - rev, 0.0) / self.s2c
            pv += fcff / (1 + r) ** t
            rev = new
        nopat_tv = rev * (1 + TG) * m_target / 100
        nopat_tv = nopat_tv * (1 - TAX) if nopat_tv > 0 else nopat_tv
        reinv = TG / max(roic, r) if nopat_tv > 0 else 0.0
        pv += nopat_tv * (1 - reinv) / (r - TG) / (1 + r) ** YEARS
        return max(0.0, (pv + self.net_cash) / self.shares), rev

    @staticmethod
    def fade_path(g1: float, g2: float) -> list[float]:
        """Years 1–2 as given, then a straight fade from min(g2, 30%) to the terminal rate."""
        start = min(g2, FADE_CAP)
        return [g1, g2] + [start + (TG - start) * (t - 2) / 8 for t in range(3, YEARS + 1)]

    @staticmethod
    def const_path(g: float) -> list[float]:
        """g for 5 years, then a straight fade to the terminal rate by year 10."""
        return [g] * 5 + [g + (TG - g) * (t - 5) / 5 for t in range(6, YEARS + 1)]

    def compute(self):
        for s in self.scenarios.values():
            s.value, s.rev10 = self._value(s.g, s.m_target, s.conv_years, s.roic_tv)

    def value_at(self, g_pct: float, margin_pct: float, r: float | None = None) -> float:
        """Per-share value for revenue growth g% (5 y, then fade) and a target margin."""
        b = self.scenarios["base"]
        return self._value(self.const_path(g_pct / 100), margin_pct, b.conv_years, b.roic_tv, r)[0]

    def implied_growth(self, price: float | None) -> float | None:
        """Revenue growth (% / yr for 5 y, then fade) priced in, at the base-case margin."""
        if not price:
            return None
        m = self.scenarios["base"].m_target
        lo, hi = -0.30, 1.00
        if self.value_at(hi * 100, m) < price:
            return None
        if self.value_at(lo * 100, m) >= price:
            return lo * 100
        for _ in range(50):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if self.value_at(mid * 100, m) < price else (lo, mid)
        return mid * 100

    def assumption_rows(self) -> list[tuple[str, str, str, str, str]]:
        """(driver, bear, base, bull, why) for the UI."""
        S = self.scenarios
        b, m, u = S["bear"], S["base"], S["bull"]
        pct = lambda x: f"{x * 100:+.0f}%"
        rows = [
            ("Revenue th 1 → th 2", f"{pct(b.g[0])} → {pct(b.g[1])}", f"{pct(m.g[0])} → {pct(m.g[1])}",
             f"{pct(u.g[0])} → {pct(u.g[1])}", m.why_growth),
            ("Revenue th 3 → th 10", f"{pct(b.g[2])} → {pct(TG)}", f"{pct(m.g[2])} → {pct(TG)}",
             f"{pct(u.g[2])} → {pct(TG)}",
             f"Growth melambat lurus ke {TG:.0%} (terminal) di th 10; growth > {FADE_CAP:.0%} "
             "jarang bertahan setelah periode estimasi analis."),
            ("Revenue th 10", f"${b.rev10 / 1e9:,.0f}B", f"${m.rev10 / 1e9:,.0f}B", f"${u.rev10 / 1e9:,.0f}B",
             f"Revenue TTM sekarang ${self.rev0 / 1e9:,.1f}B."),
            (f"Margin operasi (dicapai th {m.conv_years})", f"{b.m_target:.0f}%", f"{m.m_target:.0f}%",
             f"{u.m_target:.0f}%",
             f"Mulai dari margin TTM {self.margin0:.0f}%. Bear: {b.why_margin} Moderat: {m.why_margin} "
             f"Bull: {u.why_margin}"),
            ("Investasi per $1 tambahan revenue", f"${1 / self.s2c:.2f}", f"${1 / self.s2c:.2f}",
             f"${1 / self.s2c:.2f}", self.s2c_why),
            ("Tingkat diskonto", f"{self.r:.1%}", f"{self.r:.1%}", f"{self.r:.1%}", self.r_why),
            ("ROIC setelah th 10", f"{max(b.roic_tv, self.r):.0%}", f"{max(m.roic_tv, self.r):.0%}",
             f"{max(u.roic_tv, self.r):.0%}", f"{b.why_roic} {m.why_roic}"),
        ]
        return rows

    def lines(self, price: float | None = None) -> list[str]:
        b, m, u = (self.scenarios[k] for k in ("bear", "base", "bull"))
        out = [f"DCF/saham: bear ${self.bear:,.0f} · moderat ${self.moderate:,.0f} · bull ${self.bull:,.0f} "
               f"(diskonto {self.r:.1%})"]
        out.append(f"Asumsi moderat: revenue {m.g[0] * 100:+.0f}% → {m.g[1] * 100:+.0f}% ({self.est_source}), "
                   f"lalu melambat ke {TG:.0%}; margin operasi {self.margin0:.0f}% → {m.m_target:.0f}%")
        if self.speculative:
            out.append("⚠️ Spekulatif: revenue masih kecil / rugi besar — nilai sangat bergantung asumsi margin masa depan")
        if price:
            ig = self.implied_growth(price)
            txt = (f"; harga ini mengasumsikan revenue {fmt_growth(ig)} selama 5 th (lalu melambat) "
                   f"dengan margin {m.m_target:.0f}%")
            out.append(f"Harga ${price:,.2f} {self.position(price)}{txt}")
        return out


def build(*, rev0, margin0, shares, net_cash=0.0, est=None, g_hist=None,
          hist_median=None, hist_best=None, hist_years=0, sector=None, beta=None,
          rf=None, s2c=None, s2c_why="", growth_stage=False) -> Valuation | None:
    """Assemble the three scenarios.

    est: {"y1": (low, avg, high), "y2": (low, avg, high), "n": analysts} — revenue ($) for the
    current and the next fiscal year. Year 1 = current-FY estimate, year 2 = next-FY estimate,
    used as levels so growth already inside TTM is not counted twice.
    """
    if not rev0 or rev0 <= 0 or not shares or shares <= 0 or margin0 is None:
        return None
    rf = rf if rf and 0.005 < rf < 0.10 else RF_DEFAULT
    beta_adj = 0.67 * beta + 0.33 if beta is not None and beta > 0 else 1.0
    r = _clamp(rf + beta_adj * ERP, R_MIN, R_MAX)
    r_why = (f"Bebas risiko {rf:.1%} (US Treasury 10 th) + beta {beta_adj:.2f} × premi risiko {ERP:.0%}"
             + (f" (beta mentah {beta:.2f}, ditarik ke 1)" if beta is not None and beta > 0 else
                " (beta tidak tersedia → 1)")
             + (f", dibatasi {R_MIN:.1%}–{R_MAX:.0%}" if r != rf + beta_adj * ERP else "")
             + ". Saham lebih volatil → diskonto lebih tinggi.")
    if s2c is None:
        s2c, s2c_why = S2C_DEFAULT, (s2c_why or f"Histori capex/modal kerja tidak cukup — pakai rasio umum "
                                     f"revenue/modal {S2C_DEFAULT:.1f}.")
    s2c = _clamp(s2c, S2C_MIN, S2C_MAX)

    v = Valuation(rev0=rev0, margin0=margin0, shares=shares, net_cash=net_cash or 0.0, r=r, s2c=s2c,
                  rf=rf, beta_raw=beta, beta_adj=beta_adj, sector=sector, s2c_why=s2c_why, r_why=r_why,
                  hist_median=hist_median, hist_best=hist_best, hist_years=hist_years, g_hist=g_hist)

    # ── revenue ──
    if est and est.get("y1") and est.get("y2"):
        v.n_analysts = est.get("n")
        v.est_source = f"konsensus {v.n_analysts} analis" if v.n_analysts else "konsensus analis"
        growth = {}
        for i, name in enumerate(("bear", "base", "bull")):
            y1, y2 = est["y1"][i], est["y2"][i]
            growth[name] = (y1 / rev0 - 1, y2 / y1 - 1)
        (l1, a1, h1), (l2, a2, h2) = est["y1"], est["y2"]
        B = lambda x: f"${x / 1e9:,.1f}B"
        why_g = (f"Estimasi revenue analis ({v.n_analysts or '?'} analis) tahun fiskal ini / depan: "
                 f"terendah {B(l1)} / {B(l2)}, rata-rata {B(a1)} / {B(a2)}, tertinggi {B(h1)} / {B(h2)}. "
                 "Bear = terendah, moderat = rata-rata, bull = tertinggi.")
    else:
        g = _clamp((g_hist or 5.0) / 100, -0.05, 0.25)
        lo = g * 0.5 if g > 0 else g * 1.5
        hi = min(g * 1.5, 0.40) if g > 0 else g * 0.5
        growth = {"bear": (lo, lo), "base": (g, g), "bull": (hi, hi)}
        v.est_source = "CAGR 5 th (tanpa estimasi analis)"
        why_g = (f"Tidak ada estimasi analis — pakai CAGR revenue 5 th {g * 100:.0f}% (dibatasi −5%…25%); "
                 "bear ½×, bull 1½×.")

    # ── margin targets ──
    sm = v.sector_margin
    sec_txt = f"acuan sektor {sector or 'umum'} {sm:.0f}%"
    med, best = hist_median, hist_best
    if margin0 > 3:
        conv = 5
        if med is not None and med > 0:
            bear_m = min(margin0, med)
            bear_w = (f"kembali ke median {hist_years} th ({med:.0f}%)." if med < margin0 else
                      f"bertahan di TTM (sudah ≤ median {hist_years} th {med:.0f}%).")
        else:
            bear_m, bear_w = margin0 * 0.6, "turun 40% dari TTM (belum ada histori margin positif)."
        if med is not None and med > 0 and margin0 >= med * 1.3 and margin0 - med >= 10:
            base_m = (margin0 + med) / 2
            base_w = f"setengah jalan ke median — TTM jauh di atas histori (puncak siklus?)."
        elif med is not None and med > margin0:
            base_m, base_w = med, f"pulih ke median {hist_years} th ({med:.0f}%) — TTM di bawah normal."
        else:
            base_m, base_w = margin0, "margin TTM bertahan."
        cands = [("TTM", margin0)] + ([(f"tahun terbaik {hist_years} th", best)] if best is not None else []) \
            + [(sec_txt, sm)]
        lbl, bull_m = max(cands, key=lambda x: x[1])
        g_base = growth["base"]
        lev = (g_base[0] + g_base[1]) / 2 > 0.20
        bull_m = min(bull_m + (5 if lev else 0), MARGIN_CAP)
        bull_w = (f"tertinggi dari TTM, tahun terbaik & acuan sektor → {lbl}"
                  + (" +5 pp leverage operasi (revenue moderat tumbuh > 20%/th)." if lev else "."))
    else:
        conv = YEARS
        bear_m, base_m = sm * 0.5, sm
        bull_m = min(max(sm * 1.25, best or 0), MARGIN_CAP)
        bear_w = f"separuh {sec_txt} (belum ada laba operasi yang stabil)."
        base_w = f"mencapai {sec_txt} dalam {YEARS} th."
        bull_w = f"125% {sec_txt}" + (f" atau tahun terbaik ({best:.0f}%)." if best and best > sm * 1.25 else ".")
    v.speculative = (margin0 < -20) or (rev0 < SPEC_REVENUE and margin0 <= 3)

    r_txt = "Bear: ROIC = diskonto (tanpa keunggulan kompetitif, growth tak menambah nilai)."
    roic_txt = f"Moderat/bull: ROIC {ROIC_BASE:.0%}/{ROIC_BULL:.0%} (keunggulan bertahan)."
    for name, roic, mt, mw in (("bear", 0.0, bear_m, bear_w), ("base", ROIC_BASE, base_m, base_w),
                               ("bull", ROIC_BULL, bull_m, bull_w)):
        g1, g2 = growth[name]
        v.scenarios[name] = Scenario(name, Valuation.fade_path(g1, g2), mt, conv, roic,
                                     why_growth=why_g, why_margin=mw, why_roic=r_txt if name == "bear" else roic_txt)
    v.compute()
    return v
