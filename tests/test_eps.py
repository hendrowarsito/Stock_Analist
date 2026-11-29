"""Offline tests for eps.py (synthetic SEC company-facts JSON)."""
import sys, pathlib
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import eps  # noqa: E402


def fact(start, end, val, filed, form="10-Q"):
    return {"start": start, "end": end, "val": val, "filed": filed, "form": form}


def facts(rows, tag="EarningsPerShareDiluted"):
    return {"facts": {"us-gaap": {tag: {"units": {"USD/shares": rows}}}}}


FY23 = [  # calendar fiscal year, Q4 only in the 10-K annual figure
    fact("2023-01-01", "2023-03-31", 1.0, "2023-04-25"),
    fact("2023-04-01", "2023-06-30", 1.2, "2023-07-25"),
    fact("2023-07-01", "2023-09-30", 1.4, "2023-10-25"),
    fact("2023-01-01", "2023-06-30", 2.2, "2023-07-25"),          # YTD 6M — ignored
    fact("2023-01-01", "2023-12-31", 5.6, "2024-02-10", "10-K"),  # → Q4 = 2.0
]


def test_q4_derived_from_annual():
    s = eps.parse_edgar_quarterly(facts(FY23))
    assert list(s.round(2)) == [1.0, 1.2, 1.4, 2.0]
    assert s.index[-1] == pd.Timestamp("2023-12-31")


def test_latest_restatement_wins_and_ytd_ignored():
    rows = FY23 + [fact("2023-01-01", "2023-03-31", 0.9, "2024-04-25")]  # restated in next yr 10-Q
    s = eps.parse_edgar_quarterly(facts(rows))
    assert s.loc["2023-03-31"] == 0.9


def test_split_adjustment_uses_filing_date():
    # 4:1 split on 2024-06-10 — values filed before it must be divided by 4
    splits = pd.Series([4.0], index=pd.to_datetime(["2024-06-10"]))
    rows = FY23 + [fact("2024-04-01", "2024-06-30", 0.5, "2024-07-25")]  # filed after split
    s = eps.parse_edgar_quarterly(facts(rows), splits)
    assert s.loc["2023-03-31"] == 0.25
    assert s.loc["2023-12-31"] == 0.5          # Q4 derived on adjusted basis
    assert s.loc["2024-06-30"] == 0.5          # already post-split


def test_fallback_tag_and_empty():
    assert len(eps.parse_edgar_quarterly(facts(FY23, "EarningsPerShareBasicAndDiluted"))) == 4
    assert eps.parse_edgar_quarterly({}).empty


def test_annualize_ttm_requires_consecutive_quarters():
    idx = pd.to_datetime(["2023-03-31", "2023-06-30", "2023-09-30", "2023-12-31",
                          "2024-03-31", "2024-09-30"])           # 2024-06-30 missing
    q = pd.Series([1, 1, 1, 1, 2, 2], index=idx, dtype=float)
    ttm = eps.annualize(q, "ttm")
    assert list(ttm.index) == [pd.Timestamp("2023-12-31"), pd.Timestamp("2024-03-31")]
    assert list(ttm) == [4.0, 5.0]
    assert list(eps.annualize(q, "x4"))[-1] == 8.0


def test_non_us_ticker_has_no_cik():
    assert eps.cik_for("GOTO.JK") is None
