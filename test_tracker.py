import os, sys
import numpy as np, pandas as pd, pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import model as fm, tracker as tk


def test_settle_markets():
    assert tk.settle_market("Home win", 2, 1) == "Win"
    assert tk.settle_market("Over 2.5", 2, 1) == "Win"
    assert tk.settle_market("Under 2.5", 2, 1) == "Loss"
    assert tk.settle_market("BTTS yes", 1, 0) == "Loss"
    assert tk.settle_market("Home or draw (1X)", 1, 1) == "Win"
    assert tk.settle_market("Away win", 0, 0) == "Loss"


def test_market_prob_consistency():
    g = fm.dc_grid(1.4, 1.1, -0.1)
    assert tk.market_prob(g, "Over 2.5") + tk.market_prob(g, "Under 2.5") == pytest.approx(1)
    assert tk.market_prob(g, "Home win") + tk.market_prob(g, "Draw") + tk.market_prob(g, "Away win") == pytest.approx(1)


BETS = pd.DataFrame([
    ("2026-01-01", "L", "A", "B", "Home win", 2.0, 10, 0.55, 0.50, "Win"),
    ("2026-01-02", "L", "C", "D", "Over 2.5", 1.9, 10, 0.55, 0.52, "Loss"),
    ("2026-01-03", "L", "E", "F", "Draw", 3.5, 5, 0.30, 0.27, "Win"),
    ("2026-01-04", "L", "G", "H", "Away win", 2.5, 10, 0.45, 0.40, "Void"),
    ("2026-01-05", "L", "I", "J", "BTTS yes", 1.8, 10, 0.58, 0.55, ""),
], columns=tk.COLS)


def test_profit_and_summary():
    e = tk.enrich(BETS)
    assert list(e["profit"].fillna(-99)) == [10.0, -10.0, 12.5, 0.0, -99]
    s = tk.summary(BETS)
    assert s["n"] == 3 and s["wins"] == 2
    assert s["profit"] == pytest.approx(12.5)
    assert s["roi"] == pytest.approx(12.5 / 25)
    assert s["avg_model"] == pytest.approx((0.55 + 0.55 + 0.30) / 3)
    assert s["model_brier"] == pytest.approx(((0.55 - 1) ** 2 + (0.55 - 0) ** 2 + (0.30 - 1) ** 2) / 3)
    assert s["expected_profit"] == pytest.approx(10 * (0.55 * 2 - 1) + 10 * (0.55 * 1.9 - 1) + 5 * (0.30 * 3.5 - 1))
    assert "Too few bets" in s["verdict"]


def test_empty_summary():
    assert tk.summary(pd.DataFrame(columns=tk.COLS)) is None


def test_book_prob_margin_removal():
    assert tk.book_market_prob("Over 2.5", {2.5: (2.0, 2.0)}, None, 2.0) == pytest.approx(0.5)
    assert tk.book_market_prob("Draw", None, (2.6, 3.3, 2.8), 3.3) == pytest.approx(fm.remove_margin_three(2.6, 3.3, 2.8)[1])
    assert tk.book_market_prob("BTTS yes", None, None, 2.0) == pytest.approx(0.5)
