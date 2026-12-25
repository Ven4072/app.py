import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
os.environ["FP_DEMO"] = "1"
from streamlit.testing.v1 import AppTest


def test_app_runs_in_demo_mode():
    at = AppTest.from_file(os.path.join(os.path.dirname(os.path.dirname(__file__)), "app.py"), default_timeout=60).run()
    assert not at.exception, at.exception
    assert any("vs" in s.value for s in at.subheader)
    labels = [m.label for m in at.metric]
    assert any("win" in l for l in labels)


def test_same_team_warns():
    at = AppTest.from_file(os.path.join(os.path.dirname(os.path.dirname(__file__)), "app.py"), default_timeout=60).run()
    at.selectbox[2].select(at.selectbox[1].value).run()  # away team = home team
    assert not at.exception, at.exception
    assert any("different teams" in w.value for w in at.warning)


def _app():
    return AppTest.from_file(os.path.join(os.path.dirname(os.path.dirname(__file__)), "app.py"), default_timeout=60)


def test_add_paper_bet():
    at = _app().run()
    btn = [b for b in at.button if b.label == "Add paper bet"][0]
    btn.click().run()
    assert not at.exception, at.exception
    assert len(at.session_state["bets"]) == 1
    row = at.session_state["bets"].iloc[0]
    assert row["market"] == "Home win" and 0 < row["model_prob"] < 1


def test_auto_settle_demo_match():
    import pandas as pd
    import data as fd
    at = _app()
    first = fd.demo_data().iloc[0]
    at.session_state["bets"] = pd.DataFrame([dict(date=first["date"], league="England - Premier League", home=first["home"], away=first["away"],
                                                  market="Home win", odds=2.0, stake=10, model_prob=0.5, market_prob=0.5, result="")])
    at.run()
    [b for b in at.button if b.label.startswith("Settle finished")][0].click().run()
    assert not at.exception, at.exception
    assert at.session_state["bets"].iloc[0]["result"] in ("Win", "Loss")
