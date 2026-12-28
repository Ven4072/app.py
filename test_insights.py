import os, sys
import numpy as np, pandas as pd, pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import data as fd, insights as ins, model as fm

DF = fd.demo_data()


def test_rating_rules():
    assert ins.rate(0.7, 12, 0.03)[0] == "High"
    assert ins.rate(0.7, 12, None)[0] == "High"
    assert ins.rate(0.7, 12, 0.15)[0] == "Medium"          # market disagrees
    assert ins.rate(0.4, 12, 0.02)[0] == "Medium"          # good data but no clear favourite
    assert ins.rate(0.4, 6, None)[0] == "Low"
    assert ins.rate(0.9, 2, 0.0)[0] == "Low"                # too little data overrides everything


def test_market_from_row_prefers_average_and_removes_margin():
    r = pd.Series({"AvgH": 2.0, "AvgD": 4.0, "AvgA": 4.0, "B365H": 1.5, "B365D": 5, "B365A": 7, "Avg>2.5": 2.0, "Avg<2.5": 2.0})
    m = ins.market_from_row(r)
    assert m["source"] == "market average" and m["result"] == pytest.approx((0.5, 0.25, 0.25)) and m["over25"] == pytest.approx(0.5)
    only365 = pd.Series({"B365H": 2.0, "B365D": 4.0, "B365A": 4.0})
    assert ins.market_from_row(only365)["source"] == "Bet365"
    assert ins.market_from_row(pd.Series({"AvgH": np.nan}))["result"] is None


def test_scan_ranks_and_skips_unknown_teams():
    fx = fd.demo_fixtures()
    fx = pd.concat([fx, pd.DataFrame([dict(date=fx["date"].iloc[0], time="19:00", code="E0", league="England - Premier League",
                                           home="Brand New FC", away="Sample Lions", **{c: np.nan for c in fd.FIXTURE_ODDS_COLS})])], ignore_index=True)
    out, skipped = ins.scan(fx, lambda code: DF, fm.Params(), today=pd.Timestamp.today().normalize(), days=3)
    assert len(out) == 4                                              # the unknown team is still modelled (average strengths)...
    assert out[out['Match'].str.contains('Brand New')].iloc[0]['Rating'] == 'Low'   # ...but never trusted
    assert set(out["Rating"]) <= {"High", "Medium", "Low"}
    order = out["Rating"].map(ins.RATING_ORDER).tolist()
    assert order == sorted(order)
    assert out["Pick chance"].between(0, 1).all()
    assert (out["Home"] + out["Draw"] + out["Away"]).round(6).eq(1).all()


def test_scan_window_and_league_filter():
    fx = fd.demo_fixtures()
    out, _ = ins.scan(fx, lambda c: DF, today=pd.Timestamp.today().normalize(), days=1)
    assert len(out) == 2                                              # third fixture is two days away
    none, _ = ins.scan(fx, lambda c: DF, days=3, leagues=["Spain - La Liga"])
    assert none.empty


def test_team_form_and_venue_record():
    last = DF["date"].max() + pd.Timedelta(days=1)
    t, s = ins.team_form(DF, "Sample Lions", last, 5)
    assert len(t) == 5 and s["games"] == 5 and len(s["string"]) == 5 and s["wins"] + s["draws"] + s["losses"] == 5
    assert s["points"] == 3 * s["wins"] + s["draws"]
    v = ins.venue_record(DF, "Sample Lions", "H", last, 6)
    assert v["games"] == 6 and v["wins"] + v["draws"] + v["losses"] == 6
    early, se = ins.team_form(DF, "Sample Lions", DF["date"].min(), 5)
    assert early.empty and se["games"] == 0


def test_league_table_and_season_start():
    tab = ins.league_table(DF, pd.Timestamp("2025-01-01"))
    assert len(tab) == 4 and tab["P"].sum() == 2 * len(DF) and tab["Pos"].tolist() == [1, 2, 3, 4]
    assert tab["GF"].sum() == tab["GA"].sum() == int(DF["hg"].sum() + DF["ag"].sum())
    assert (tab["Pts"].diff().dropna() <= 0).all()
    assert ins.season_start(pd.DataFrame({"date": ["2026-12-01"], "home": ["a"], "away": ["b"], "hg": [1], "ag": [0]}), "M") == pd.Timestamp("2026-07-01")
    assert ins.season_start(pd.DataFrame({"date": ["2026-03-01"], "home": ["a"], "away": ["b"], "hg": [1], "ag": [0]}), "M") == pd.Timestamp("2025-07-01")
    assert ins.season_start(pd.DataFrame({"date": ["2026-03-01"], "home": ["a"], "away": ["b"], "hg": [1], "ag": [0]}), "X") == pd.Timestamp("2026-01-01")


def test_scan_carries_market_odds_for_the_pick():
    fx = fd.demo_fixtures()
    out, _ = ins.scan(fx, lambda c: DF, today=pd.Timestamp.today().normalize(), days=3)
    assert out["Market odds (pick)"].notna().all() and (out["Market odds (pick)"] > 1).all()
