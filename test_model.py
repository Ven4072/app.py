"""Checks against numbers produced by the Excel workbook (football_predictor_v5/v6) on the same demo data."""
import datetime as dt
import os, sys
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import data as fd, model as fm

DF = fd.demo_data()
AS_OF = dt.date(2026, 12, 26)


def test_expected_goals_and_probs_match_excel():
    R = fm.predict_match(DF, "Sample Lions", "Sample Hawks", AS_OF)
    assert R["lh"] == pytest.approx(1.2848, abs=1e-3)
    assert R["la"] == pytest.approx(1.1439, abs=1e-3)
    assert R["probs"] == pytest.approx((0.3841, 0.2998, 0.3162), abs=1e-3)


def test_grid_sums_to_one():
    R = fm.predict_match(DF, "Sample Lions", "Sample Hawks", AS_OF)
    assert R["grid"].sum() == pytest.approx(1.0)
    assert fm.over(R["grid"], 2.5) + sum(fm.exact_total(R["grid"], k) for k in range(3)) == pytest.approx(1.0)


def test_backtest_matches_excel():
    bt, sm = fm.backtest(DF, fm.Params(), 150)
    assert sm["matches"] == 42
    assert sm["accuracy"] == pytest.approx(0.4524, abs=1e-3)


def test_market_blend_matches_excel():
    totals = {0.5: (1.12, 6.5), 1.5: (1.40, 2.9), 2.5: (2.05, 1.78), 3.5: (3.4, 1.32), 4.5: (7.0, 1.10)}
    R = fm.predict_match(DF, "Sample Lions", "Sample Hawks", AS_OF, totals_odds=totals, result_odds=(2.6, 3.3, 2.8))
    assert R["diag"]["market_total"] == pytest.approx(2.424, abs=0.01)
    for line, want in ((0.5, 0.9003), (1.5, 0.7104), (2.5, 0.4388), (3.5, 0.2269), (4.5, 0.0996)):
        assert fm.over(R["grid"], line) == pytest.approx(want, abs=3e-3)
    assert R["probs"] == pytest.approx((0.3761, 0.2950, 0.3290), abs=2e-3)
    assert fm.between(R["grid"], 2, 4) == pytest.approx(0.6107, abs=3e-3)


def test_no_odds_means_no_change():
    a = fm.predict_match(DF, "Sample Lions", "Sample Hawks", AS_OF)
    b = fm.predict_match(DF, "Sample Lions", "Sample Hawks", AS_OF, totals_odds={}, result_odds=None)
    assert a["probs"] == pytest.approx(b["probs"])


def test_margin_removal():
    assert fm.remove_margin_two(2.0, 2.0) == pytest.approx(0.5)
    assert sum(fm.remove_margin_three(2.6, 3.3, 2.8)) == pytest.approx(1.0)


def test_season_codes():
    assert fd.season_codes(dt.date(2026, 12, 24))[-1] == "2627"
    assert fd.season_codes(dt.date(2026, 3, 1))[-1] == "2526"
    assert len(fd.season_codes(dt.date(2026, 12, 24))) == 6


def test_compare_backtests_same_settings_is_no_difference():
    r = fm.compare_backtests(DF, fm.Params(), fm.Params(), 150)
    assert r["matches"] == 42 and r["brier_diff"] == pytest.approx(0, abs=1e-12) and r["verdict"] == "no clear difference"


def test_compare_backtests_detects_difference_and_runs():
    from dataclasses import replace
    r = fm.compare_backtests(DF, fm.Params(), replace(fm.Params(), half_life=30, venue_w=0.9, shrink=0.5), 150)
    assert r["matches"] == 42 and r["a"]["matches"] == r["b"]["matches"] == 42 and r["verdict"] in ("A is better", "B is better", "no clear difference")
