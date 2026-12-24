"""Offline tests for health.py using synthetic yfinance-shaped frames
(rows = line items, columns = period dates newest-first, like yfinance)."""
import sys, pathlib
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import health  # noqa: E402


def frame(rows: dict, freq: str) -> pd.DataFrame:
    n = len(next(iter(rows.values())))
    dates = pd.date_range("2021-03-31", periods=n, freq=freq)
    df = pd.DataFrame(rows, index=dates).T
    return df[df.columns[::-1]]          # newest first, like yfinance


def make_raw(rev_q, gp_q, oi_q, ni_q, fcf_q, shares_q, cash, debt, ar_q,
             rev_a, gp_a, oi_a, ni_a, fcf_a, eps_now=10.0, eps_90=10.0):
    nq = len(rev_q)
    inc_q = frame({"Total Revenue": rev_q, "Gross Profit": gp_q, "Operating Income": oi_q,
                   "EBIT": oi_q, "EBITDA": [x * 1.2 for x in oi_q], "Net Income": ni_q,
                   "Interest Expense": [5e7] * nq}, "QE")
    inc_a = frame({"Total Revenue": rev_a, "Gross Profit": gp_a, "Operating Income": oi_a,
                   "Net Income": ni_a}, "YE")
    bs_q = frame({"Ordinary Shares Number": shares_q, "Accounts Receivable": ar_q,
                  "Cash Cash Equivalents And Short Term Investments": [cash] * nq,
                  "Total Debt": [debt] * nq}, "QE")
    cf_q = frame({"Free Cash Flow": fcf_q}, "QE")
    cf_a = frame({"Free Cash Flow": fcf_a}, "YE")
    eps = pd.DataFrame({"current": [eps_now], "90daysAgo": [eps_90]}, index=["+1y"])
    return dict(inc_q=inc_q, inc_a=inc_a, bs_q=bs_q, bs_a=None, cf_q=cf_q, cf_a=cf_a,
                eps_trend=eps)


def healthy():
    rev_q = [100, 105, 110, 115, 120, 126, 132, 138]
    return make_raw(
        rev_q=[x * 1e7 for x in rev_q], gp_q=[x * 0.7e7 for x in rev_q],
        oi_q=[x * 0.25e7 for x in rev_q], ni_q=[x * 0.2e7 for x in rev_q],
        fcf_q=[x * 0.22e7 for x in rev_q], shares_q=[1e9] * 8,
        cash=5e9, debt=1e9, ar_q=[x * 0.1e7 for x in rev_q],
        rev_a=[3e9, 3.6e9, 4.3e9, 5.1e9], gp_a=[2.1e9, 2.52e9, 3.01e9, 3.57e9],
        oi_a=[0.75e9, 0.9e9, 1.07e9, 1.27e9], ni_a=[0.6e9, 0.7e9, 0.85e9, 1.0e9],
        fcf_a=[0.6e9, 0.8e9, 0.9e9, 1.1e9], eps_now=11, eps_90=10)


def broken():
    rev_q = [130, 132, 128, 125, 118, 112, 105, 98]    # shrinking
    gp = [0.70, 0.70, 0.68, 0.66, 0.60, 0.57, 0.55, 0.52]
    return make_raw(
        rev_q=[x * 1e7 for x in rev_q], gp_q=[r * g * 1e7 for r, g in zip(rev_q, gp)],
        oi_q=[x * 0.02e7 for x in rev_q], ni_q=[-1e8] * 8,
        fcf_q=[-2e8] * 8, shares_q=[1e9, 1.02e9, 1.04e9, 1.06e9, 1.08e9, 1.10e9, 1.13e9, 1.16e9],
        cash=1e9, debt=3e9, ar_q=[x * 0.1e7 * (1 + i * 0.6) for i, x in enumerate(rev_q)],
        rev_a=[3.5e9, 4.5e9, 5.2e9, 4.6e9], gp_a=[2.45e9, 3.15e9, 3.6e9, 2.8e9],
        oi_a=[0.7e9, 0.9e9, 0.8e9, 0.1e9], ni_a=[0.5e9, 0.6e9, 0.3e9, -0.4e9],
        fcf_a=[0.6e9, 0.7e9, 0.2e9, -0.8e9], eps_now=0.5, eps_90=1.0)


def by_name(rep):
    return {c.name: c for c in rep.checks}


def test_healthy_company_is_green():
    rep = health.assess("GOOD", healthy())
    assert rep.overall == "ok", rep.to_text()
    assert rep.n_red == 0 and rep.n_warn == 0


def test_broken_company_is_red_with_expected_flags():
    rep = health.assess("BAD", broken())
    c = by_name(rep)
    assert rep.overall == "red"
    assert c["Pertumbuhan Revenue"].status == "red"
    assert c["Gross Margin"].status == "red"
    assert c["Free Cash Flow"].status == "red"
    assert c["Laba Bersih"].status == "red"
    assert c["Dilusi Saham"].status == "red"
    assert c["Revisi Estimasi EPS (Analis)"].status == "red"
    assert c["Kualitas Revenue (Piutang)"].status in ("warn", "red")
    assert c["Utang & Likuiditas"].status in ("warn", "red")


def test_empty_data_is_na_not_crash():
    rep = health.assess("NONE", {})
    assert rep.overall == "na"
    assert all(c.status == "na" for c in rep.checks)


def test_duplicate_row_labels_handled():
    raw = healthy()
    inc = raw["inc_q"]
    raw["inc_q"] = pd.concat([inc, inc.loc[["Total Revenue"]]])
    rep = health.assess("DUP", raw)
    assert by_name(rep)["Pertumbuhan Revenue"].status == "ok"


def _close(path):
    import numpy as np
    return pd.Series(np.array(path, dtype=float))


def test_dca_signals():
    good = health.assess("GOOD", healthy())
    bad = health.assess("BAD", broken())
    up = _close([100 + i * 0.2 for i in range(260)])                    # steady uptrend
    crash = _close([100 + i * 0.2 for i in range(230)] + [146 - i * 2 for i in range(30)])
    p_up, p_crash = health.price_signal(up), health.price_signal(crash)
    assert p_crash.drawdown < -30
    assert health.dca_signal(good, p_up)[0] == health.DCA_NORMAL
    assert health.dca_signal(good, p_crash)[0] == health.DCA_STRONG
    assert health.dca_signal(bad, p_crash)[0] == health.DCA_STOP
    assert health.dca_signal(good, health.price_signal(None))[0] == health.DCA_NA


def _growth_co(rev_q, fcf_margin_q, ni_margin_q, rev_a, cash=3e9, fwd_growth=0.35):
    raw = make_raw(
        rev_q=[x * 1e7 for x in rev_q], gp_q=[x * 0.75e7 for x in rev_q],
        oi_q=[x * m * 1e7 for x, m in zip(rev_q, ni_margin_q)],
        ni_q=[x * m * 1e7 for x, m in zip(rev_q, ni_margin_q)],
        fcf_q=[x * m * 1e7 for x, m in zip(rev_q, fcf_margin_q)],
        shares_q=[1e9, 1.01e9, 1.02e9, 1.03e9, 1.04e9, 1.05e9, 1.06e9, 1.07e9],
        cash=cash, debt=0, ar_q=[x * 0.1e7 for x in rev_q],
        rev_a=rev_a, gp_a=[x * 0.75 for x in rev_a], oi_a=[x * -0.2 for x in rev_a],
        ni_a=[x * -0.2 for x in rev_a], fcf_a=[x * -0.2 for x in rev_a])
    raw["rev_est"] = pd.DataFrame({"growth": [fwd_growth]}, index=["+1y"])
    return raw


def test_growth_company_burning_cash_but_improving_is_healthy():
    # +40%/yr revenue, FCF & net margin negative but narrowing every quarter
    rev_q = [100, 109, 118, 128, 140, 153, 166, 180]
    m = [-0.40, -0.36, -0.32, -0.28, -0.24, -0.20, -0.16, -0.12]
    rep = health.assess("GROW", _growth_co(rev_q, m, m, [2e9, 2.8e9, 3.9e9, 5.5e9]))
    c = by_name(rep)
    assert rep.stage == "growth", rep.stage_reason
    assert c["Pertumbuhan Revenue"].status == "ok"
    assert c["Tren Cash Burn (FCF Margin)"].status == "ok"
    assert c["Tren Rugi Operasi (Op. Margin)"].status == "ok"
    assert "Free Cash Flow" not in c and "Laba Bersih" not in c   # not penalised for FCF < 0
    assert rep.overall == "ok", rep.to_text()


def test_growth_company_with_slowing_growth_and_worsening_burn_is_red():
    rev_q = [100, 110, 120, 130, 108, 117, 127, 140]       # latest YoY ~ +8%
    m = [-0.10, -0.12, -0.14, -0.16, -0.20, -0.25, -0.30, -0.35]
    rep = health.assess("FADE", _growth_co(rev_q, m, m, [2e9, 2.8e9, 3.9e9, 4.6e9],
                                           cash=0.5e9, fwd_growth=0.08))
    c = by_name(rep)
    assert rep.stage == "growth"
    assert c["Pertumbuhan Revenue"].status == "red"
    assert c["Tren Cash Burn (FCF Margin)"].status in ("warn", "red")
    assert c["Utang & Likuiditas"].status == "red"            # runway < 1 year
    assert c["Ekspektasi Growth Analis (thn depan)"].status == "red"
    assert rep.overall == "red"


def test_profitable_company_is_mature_stage():
    assert health.assess("GOOD", healthy()).stage == "mature"


def test_unprofitable_slow_grower_is_stalled():
    assert health.assess("BAD", broken()).stage == "stalled"


# ── Regression cases from real screenshots (Nov 2026) ─────────────────────────
def test_flat_revenue_is_warn_not_red():
    # TSLA-like: revenue YoY -0.2% and -1% → flat, not "shrinking"
    raw = healthy()
    rev = [100, 105, 110, 115, 115, 104, 109.8, 114.77]
    raw["inc_q"].loc["Total Revenue"] = [x * 1e7 for x in rev][::-1]
    c = by_name(health.assess("FLAT", raw))
    assert c["Pertumbuhan Revenue"].status == "warn", c["Pertumbuhan Revenue"]


def test_dilution_prefers_diluted_average_shares():
    # TSLA-like: balance-sheet share count jumps (unvested restricted award)
    raw = healthy()
    raw["bs_q"].loc["Ordinary Shares Number"] = [1.19e9, 1.0e9, 1.0e9, 1.0e9, 1.0e9, 1.0e9, 1.0e9, 1.0e9]
    raw["inc_q"].loc["Diluted Average Shares"] = [1.01e9, 1.0e9, 1.0e9, 1.0e9, 1.0e9, 1.0e9, 1.0e9, 1.0e9]
    c = by_name(health.assess("RSU", raw))
    assert c["Dilusi Saham"].status == "ok", c["Dilusi Saham"]
    assert "diluted" in c["Dilusi Saham"].value


def test_gross_margin_drop_with_growing_gross_profit_is_warn():
    # HIMS-like: GM 80% → 64% while revenue +50% → gross profit dollars still +20%+
    rev_q = [100, 110, 120, 130, 150, 165, 180, 195]
    gm = [0.80, 0.80, 0.80, 0.80, 0.66, 0.65, 0.64, 0.63]
    raw = healthy()
    raw["inc_q"].loc["Total Revenue"] = [x * 1e7 for x in rev_q][::-1]
    raw["inc_q"].loc["Gross Profit"] = [r * g * 1e7 for r, g in zip(rev_q, gm)][::-1]
    raw["inc_a"].loc["Gross Profit"] = [x * 0.8 for x in [3e9, 3.6e9, 4.3e9, 5.1e9]][::-1]
    c = by_name(health.assess("MIX", raw))
    assert c["Gross Margin"].status == "warn", c["Gross Margin"]
    assert "bauran" in c["Gross Margin"].detail


def test_tiny_base_hypergrowth_not_flagged_as_collapse():
    # IBRX-like: revenue from ~0 → CAGR ~700%, latest YoY +52%
    rev_q = [5, 10, 20, 40, 60, 80, 100, 61]                     # latest vs Q-4 (40) ≈ +52%
    m_op = [-3.0, -2.6, -2.2, -1.9, -1.7, -1.6, -1.5, -1.5]      # op margin improving
    raw = _growth_co(rev_q, m_op, m_op, [0.001e9, 0.01e9, 0.1e9, 0.5e9], fwd_growth=0.6)
    # net income distorted by non-cash items: much worse than operating loss
    raw["inc_q"].loc["Net Income"] = [x * -6.0 * 1e7 for x in rev_q][::-1]
    rep = health.assess("TINY", raw)
    c = by_name(rep)
    assert rep.stage == "growth"
    assert c["Perlambatan Growth"].status == "ok", c["Perlambatan Growth"]
    assert c["Tren Rugi Operasi (Op. Margin)"].status == "ok", c["Tren Rugi Operasi (Op. Margin)"]
    assert "Operating Margin" not in c           # vs-average check skipped for growth stage


def test_three_warnings_without_red_is_heavy_warn_not_broken():
    rep = health.HealthReport("W", checks=[health.Check(f"c{i}", "warn", "", "") for i in range(3)]
                              + [health.Check("ok", "ok", "", "")])
    assert rep.overall == "warn"
    assert rep.label.startswith("🟠 Waspada berat")
    one_red = health.HealthReport("R", checks=[health.Check("r", "red", "", ""),
                                               health.Check("a", "ok", "", ""), health.Check("b", "ok", "", "")])
    assert one_red.overall == "red"


def test_sec_diluted_shares_override_balance_sheet_jump():
    # TSLA real case: BS shares +18.9% (unvested CEO award) but SEC diluted shares +0.4%
    raw = healthy()
    raw["bs_q"].loc["Ordinary Shares Number"] = [1.19e9] + [1.0e9] * 7
    raw["dil_sec"] = pd.Series([3.526e9, 3.538e9, 3.540e9, 3.541e9],
                               index=pd.to_datetime(["2025-09-30", "2026-03-31", "2026-06-30", "2026-09-30"]))
    c = by_name(health.assess("TSLA", raw))["Dilusi Saham"]
    assert c.status == "ok" and "SEC" in c.value, c


def test_receivables_dso_jump_is_warn_with_neutral_message():
    # HIMS real case: AR $41M→$428M while revenue $599M→$890M (DSO 6 → 44 days)
    raw = healthy()
    idx = raw["bs_q"].columns            # newest first
    rev = [599e6, 610e6, 620e6, 630e6, 618e6, 608e6, 753e6, 890e6][::-1]
    ar = [41e6, 40e6, 38e6, 36e6, 32e6, 150e6, 375e6, 428e6][::-1]
    raw["inc_q"].loc["Total Revenue"] = rev
    raw["bs_q"].loc["Accounts Receivable"] = ar
    c = by_name(health.assess("AR", raw))["Kualitas Revenue (Piutang)"]
    assert c.status == "warn", c
    assert "DSO" in c.value


def test_eps_revision_sign_flip_shows_absolute_and_caps_in_growth_stage():
    trend = pd.DataFrame({"current": [-0.10], "90daysAgo": [0.42]}, index=["+1y"])
    mature = health.check_estimate_revisions(trend, growth_stage=False)
    growth = health.check_estimate_revisions(trend, growth_stage=True)
    assert mature.status == "red" and "+0.42 → -0.10" in mature.value
    assert growth.status == "warn"


def test_partial_new_quarter_does_not_shift_margins():
    # NVDA on Streamlit Cloud: Yahoo showed the newest quarter's revenue before the rest
    # of the statement → revenue TTM used newer quarters than gross profit (75% → 62.5%).
    raw = healthy()
    base = by_name(health.assess("X", raw))
    inc = raw["inc_q"].copy()
    newest = inc.columns.max() + pd.Timedelta(days=92)
    col = pd.Series(float("nan"), index=inc.index)
    col["Total Revenue"] = float(inc.loc["Total Revenue"].max()) * 1.3
    inc[newest] = col
    raw["inc_q"] = inc[sorted(inc.columns, reverse=True)]
    after = by_name(health.assess("X", raw))
    for name in ("Gross Margin", "Operating Margin"):
        assert after[name].value == base[name].value, (name, after[name].value, base[name].value)


def _cycle_annual(op_margins, net_margins, revs=None):
    n = len(op_margins)
    revs = revs or [100.0 * (1.1 ** i) for i in range(n)]
    idx = pd.date_range("2016-01-31", periods=n, freq="YE")
    return pd.DataFrame({"rev": revs,
                         "opinc": [r * m / 100 for r, m in zip(revs, op_margins)],
                         "ni": [r * m / 100 for r, m in zip(revs, net_margins)]}, index=idx)


def test_cycle_peak_caps_aggressive_dca_but_keeps_health_green():
    # NVDA-like: margins 15–37% for years, one -58% profit year, now 65%
    om = [28, 33, 32, 26, 27, 37, 15, 54, 62, 60]
    nm = [25, 31, 35, 26, 26, 36, 16, 49, 56, 56]
    ci = health.assess_cycle(_cycle_annual(om, nm), ttm_rev=300e9, ttm_opinc=195e9,
                             ttm_ni=190e9, shares=24e9)
    assert ci.peak_margin and ci.cyclical and ci.peak_cycle
    rep = health.assess("X", healthy())
    assert rep.overall == "ok"
    rep.cycle = ci
    px = health.PriceSignal(price=140.0, drawdown=-41, ret_1m=-15, vs_ma200=-29)
    sig, why = health.dca_signal(rep, px)
    assert sig == health.DCA_BUY and "puncak siklus" in why
    assert rep.overall == "ok"          # valuation never turns the business red


def test_stable_business_fair_price_not_capped():
    om = [40, 41, 42, 43, 42, 44, 45, 44, 46, 47]
    nm = [33, 34, 35, 36, 35, 36, 37, 36, 37, 38]
    ci = health.assess_cycle(_cycle_annual(om, nm), 300e9, 140e9, 112e9, 7.4e9)
    assert not ci.peak_cycle
    price = 230.0                       # ~P/E 16 on normalized earnings, below DCF moderate
    pe, basis = ci.pe(price)
    assert basis == "laba normal" and pe < health.PE_RICH
    rep = health.assess("X", healthy()); rep.cycle = ci
    sig, _ = health.dca_signal(rep, health.PriceSignal(price=price, drawdown=-35, ret_1m=-5, vs_ma200=-10))
    assert sig == health.DCA_STRONG


def test_very_expensive_caps_to_routine():
    om = [5] * 8 + [10, 12]
    nm = [3] * 8 + [8, 10]
    ci = health.assess_cycle(_cycle_annual(om, nm), 100e9, 12e9, 10e9, 1e9)
    rep = health.assess("X", healthy()); rep.cycle = ci
    sig, why = health.dca_signal(rep, health.PriceSignal(price=500.0, drawdown=-25, ret_1m=-3, vs_ma200=-5))
    assert sig == health.DCA_NORMAL and "sangat mahal" in why


def test_parse_sec_annual_prefers_latest_restatement():
    import eps
    facts = {"facts": {"us-gaap": {"Revenues": {"units": {"USD": [
        {"start": "2024-01-01", "end": "2024-12-31", "val": 100, "filed": "2025-02-01", "form": "10-K"},
        {"start": "2024-01-01", "end": "2024-12-31", "val": 110, "filed": "2026-02-01", "form": "10-K"},
        {"start": "2024-10-01", "end": "2024-12-31", "val": 30, "filed": "2025-02-01", "form": "10-K"},
    ]}}}}}
    a = eps.parse_sec_annual(facts)
    assert list(a["rev"]) == [110]


def _val(**kw):
    import valuation
    base = dict(rev0=100e9, margin0=30.0, shares=10e9, net_cash=20e9,
                est={"y1": (105e9, 110e9, 115e9), "y2": (110e9, 121e9, 132e9), "n": 30},
                hist_median=25.0, hist_best=35.0, hist_years=10, sector="Technology", beta=1.0,
                rf=0.04, s2c=2.0, s2c_why="test")
    base.update(kw)
    return valuation.build(**base)


def test_dcf_scenarios_ordered_and_every_assumption_explained():
    v = _val()
    assert 0 < v.bear < v.moderate < v.bull
    # revenue levels from analysts: base year 1 = +10%, year 2 = +10% (121 / 110)
    b = v.scenarios["base"]
    assert abs(b.g[0] - 0.10) < 1e-9 and abs(b.g[1] - 0.10) < 1e-9 and abs(b.g[-1] - 0.03) < 1e-9
    assert v.scenarios["bear"].m_target == 25.0           # back to 10-y median
    assert v.scenarios["base"].m_target == 30.0           # TTM holds
    assert v.scenarios["bull"].m_target == 35.0           # best year
    # discount: 4% + adjusted beta 1.0 × 5%
    assert abs(v.r - 0.09) < 1e-9
    rows = v.assumption_rows()
    assert all(r[4] for r in rows)                        # every driver has a reason
    assert "30 analis" in rows[0][4]


def test_implied_growth_roundtrip_and_sensitivity_monotonic():
    v = _val()
    m = v.scenarios["base"].m_target
    price = v.value_at(18, m)
    assert abs(v.implied_growth(price) - 18) < 0.1
    assert v.value_at(10, m) < v.value_at(20, m)
    assert v.value_at(15, 20) < v.value_at(15, 30)


def test_higher_beta_means_higher_discount_and_lower_value():
    assert _val(beta=2.0).moderate < _val(beta=0.8).moderate
    assert _val(beta=5.0).r == 0.13                        # capped


def test_loss_making_company_gets_sector_margin_and_speculative_flag():
    v = _val(rev0=0.3e9, margin0=-150.0, est=None, g_hist=40.0, hist_median=-200.0, hist_best=-100.0,
             sector="Healthcare", shares=1e9, net_cash=0.2e9)
    assert v is not None and v.speculative
    assert v.scenarios["base"].m_target == 15 and v.scenarios["base"].conv_years == 10
    assert "sektor" in v.scenarios["base"].why_margin
    rep = health.assess("X", healthy()); rep.val = v
    cap, _ = health.cycle_risks(None, 1e6, v)              # speculative DCF never caps DCA
    assert cap is None


def test_peak_margin_base_case_reverts_halfway_and_thin_margin_recovers():
    v = _val(margin0=65.0, hist_median=33.0, hist_best=65.0)
    assert v.scenarios["base"].m_target == 49.0 and "puncak" in v.scenarios["base"].why_margin
    v2 = _val(margin0=4.0, hist_median=8.0, hist_best=17.0)
    assert v2.scenarios["base"].m_target == 8.0 and v2.scenarios["bear"].m_target == 4.0


def test_price_above_bull_caps_to_routine():
    v = _val()
    rep = health.assess("X", healthy()); rep.val = v; rep.cycle = None
    px = health.PriceSignal(price=v.bull * 1.2, drawdown=-35, ret_1m=-5, vs_ma200=-10)
    sig, why = health.dca_signal(rep, px)
    assert sig == health.DCA_NORMAL and "bull" in why
    px2 = health.PriceSignal(price=v.bear * 0.9, drawdown=-35, ret_1m=-5, vs_ma200=-10)
    assert health.dca_signal(rep, px2)[0] == health.DCA_STRONG


def test_analyst_estimates_parsed_from_yahoo_frame():
    est = pd.DataFrame({"avg": [52e9, 96e9], "low": [50e9, 80e9], "high": [56e9, 120e9],
                        "numberOfAnalysts": [40, 38], "yearAgoRevenue": [34e9, 52e9]},
                       index=["0y", "+1y"])
    e = health._analyst_estimates(est)
    assert e["y1"] == (50e9, 52e9, 56e9) and e["y2"] == (80e9, 96e9, 120e9) and e["n"] == 38


def test_amortization_added_back_after_tax():
    om = [10] * 10; nm = [8] * 10
    ann = _cycle_annual(om, nm)
    ann["amort"] = [r * 0.06 for r in ann["rev"]]            # 6% of revenue amortization
    base = health.assess_cycle(_cycle_annual(om, nm), 100e9, 10e9, 8e9, 1e9, sbc_ttm=1e9)
    adj = health.assess_cycle(ann, 100e9, 10e9, 8e9, 1e9, sbc_ttm=1e9, amort_ttm=6e9)
    assert abs(adj.owner_earnings - (8e9 + 6e9 * 0.79 - 1e9)) < 1
    assert abs(adj.norm_net_margin - (8 + 6 * 0.79)) < 1e-6
    assert abs(adj.margin_median - 16) < 1e-6 and abs(adj.margin_now - 16) < 1e-6
    assert any("amortisasi" in l for l in adj.lines(100.0))
