import os, sys
import numpy as np, pandas as pd, pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import tracker as tk


def L(tid, m, odds, res, mp=0.5, kp=0.5, stake=10, method="X", home="H", away="A", date="2026-01-01"):
    return dict(ticket_id=tid, method=method, stake=stake, date=date, league="L", home=home, away=away, market=m, odds=odds,
                model_prob=mp, market_prob=kp, result=res)


def test_ticket_status_and_profit():
    legs = pd.DataFrame([
        L("T1", "Home win", 2.0, "Win", home="a"), L("T1", "Over 2.5", 1.5, "Win", home="b"),     # win: 10*(3-1)=20
        L("T2", "Home win", 2.0, "Win", home="c"), L("T2", "Draw", 3.0, "Loss", home="d"),         # loss: -10
        L("T3", "Home win", 2.0, "Win", home="e"), L("T3", "Draw", 3.0, "Void", home="f"),         # void leg drops out: 10*(2-1)=10
        L("T4", "Home win", 2.0, "Win", home="g"), L("T4", "Draw", 3.0, "", home="h"),             # pending
        L("T5", "Draw", 3.0, "Void", home="i"),                                                    # all void
        L("T6", "Home win", 2.0, "Loss", home="j"), L("T6", "Draw", 3.0, "", home="k"),            # one loss settles it
    ])
    t = tk.ticket_table(legs).set_index("ticket_id")
    assert t.loc["T1", "status"] == "Win" and t.loc["T1", "profit"] == pytest.approx(20) and t.loc["T1", "odds"] == pytest.approx(3.0)
    assert t.loc["T2", "status"] == "Loss" and t.loc["T2", "profit"] == pytest.approx(-10)
    assert t.loc["T3", "status"] == "Win" and t.loc["T3", "profit"] == pytest.approx(10) and t.loc["T3", "legs"] == 1
    assert t.loc["T4", "status"] == "Pending" and np.isnan(t.loc["T4", "profit"])
    assert t.loc["T5", "status"] == "Void" and t.loc["T5", "profit"] == 0
    assert t.loc["T6", "status"] == "Loss"


def test_method_summary():
    legs = pd.DataFrame([L("T1", "Home win", 2.0, "Win", 0.6, 0.5, method="A", home="a"), L("T2", "Home win", 2.0, "Loss", 0.6, 0.5, method="A", home="b"),
                         L("T3", "Home win", 3.0, "Win", 0.4, 0.33, method="B", home="c")])
    s = tk.method_summary(tk.ticket_table(legs)).set_index("method")
    assert s.loc["A", "tickets"] == 2 and s.loc["A", "won"] == 1 and s.loc["A", "profit"] == pytest.approx(0)
    assert s.loc["B", "profit"] == pytest.approx(20) and s.loc["B", "return on stakes"] == pytest.approx(2.0)
    assert s.loc["A", "expected wins"] == pytest.approx(1.2)


SLIP = pd.DataFrame([dict(date=pd.Timestamp("2026-02-01"), league="L", home=f"H{i}", away=f"A{i}", market="Home win",
                          odds=1.5 + i * 0.2, model_prob=0.8 - i * 0.05, market_prob=0.6 - i * 0.02) for i in range(8)])


def test_safest_and_gap_and_odds_methods():
    safest = tk.build_tickets(SLIP, "Safest legs", 3, 1, 10)
    assert list(safest["home"]) == ["H0", "H1", "H2"]
    high = tk.build_tickets(SLIP, "Highest odds", 2, 1, 10)
    assert list(high["home"]) == ["H7", "H6"]
    singles = tk.build_tickets(SLIP, "Singles (one bet per leg)", 1, 1, 5)
    assert singles["ticket_id"].nunique() == 8 and (singles["stake"] == 5).all()
    two = tk.build_tickets(SLIP, "Safest legs", 3, 2, 10)
    assert two["ticket_id"].nunique() == 2 and list(two[two.ticket_id == "T0002"]["home"]) == ["H3", "H4", "H5"]


def test_random_is_reproducible_and_unique_matches():
    a = tk.build_tickets(SLIP, "Random (control)", 3, 3, 10, seed=7); b = tk.build_tickets(SLIP, "Random (control)", 3, 3, 10, seed=7)
    assert list(a["home"]) == list(b["home"]) and a["ticket_id"].nunique() == 3
    for _, g in a.groupby("ticket_id"): assert g["home"].is_unique


def test_same_match_not_doubled_in_ticket():
    two_same = pd.concat([SLIP.head(3), SLIP.head(1).assign(market="Over 2.5", model_prob=0.99)], ignore_index=True)
    t = tk.build_tickets(two_same, "Safest legs", 3, 1, 10)
    assert t["home"].is_unique and len(t) == 3


def test_old_single_format_is_accepted():
    old = pd.DataFrame([dict(date="2026-01-01", league="L", home="A", away="B", market="Home win", odds=2.0, stake=10, model_prob=.5, market_prob=.5, result="Win")])
    t = tk.ticket_table(old)
    assert len(t) == 1 and t.iloc[0]["status"] == "Win" and t.iloc[0]["profit"] == pytest.approx(10)


def test_patterns_and_next_id():
    legs = pd.DataFrame([L("T1", "Over 2.5", 1.9, "Win", 0.55, 0.5, home="a"), L("T1", "Home win", 2.0, "Loss", 0.5, 0.45, home="b")])
    p = tk.leg_patterns(legs, "market_type").set_index("market_type")
    assert p.loc["Over goals", "hit rate"] == 1 and p.loc["Match result", "return if backed as singles"] == pytest.approx(-1)
    assert tk.next_ticket_number(legs) == 2 and tk.next_ticket_number(pd.DataFrame()) == 1
