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


def test_add_selection_to_slip():
    at = _app().run()
    [b for b in at.button if b.label == "Add to slip"][0].click().run()
    assert not at.exception, at.exception
    assert len(at.session_state["slip"]) == 1
    row = at.session_state["slip"].iloc[0]
    assert row["market"] == "Home win" and 0 < row["model_prob"] < 1


def _slip():
    import pandas as pd
    return pd.DataFrame([dict(date=pd.Timestamp("2026-02-01"), league="England - Premier League", home=f"H{i}", away=f"A{i}",
                              market="Home win", odds=1.5 + i * 0.2, model_prob=0.8 - i * 0.05, market_prob=0.6 - i * 0.02) for i in range(8)])


def test_build_tickets_from_slip():
    at = _app()
    at.session_state["slip"] = _slip()
    at.run()
    [b for b in at.button if b.label == "Build tickets"][0].click().run()
    assert not at.exception, at.exception
    legs = at.session_state["legs"]
    assert legs["method"].nunique() == 4 and legs["ticket_id"].nunique() == 4


def test_auto_settle_demo_match():
    import pandas as pd
    import data as fd
    at = _app()
    first = fd.demo_data().iloc[0]
    at.session_state["legs"] = pd.DataFrame([dict(ticket_id="T0001", method="X", stake=10, date=first["date"], league="England - Premier League",
                                                  home=first["home"], away=first["away"], market="Home win", odds=2.0,
                                                  model_prob=0.5, market_prob=0.5, result="")])
    at.run()
    [b for b in at.button if b.label.startswith("Settle finished")][0].click().run()
    assert not at.exception, at.exception
    assert at.session_state["legs"].iloc[0]["result"] in ("Win", "Loss")


def test_compare_and_patterns_render_with_settled_tickets():
    import pandas as pd
    import tracker as tk
    at = _app()
    rows = []
    for t in range(1, 9):
        m = "Safest legs" if t <= 4 else "Random (control)"
        for j in range(2):
            rows.append(dict(ticket_id=f"T{t:04d}", method=m, stake=10, date=pd.Timestamp("2026-02-01") + pd.Timedelta(days=t), league="England - Premier League",
                             home=f"H{t}{j}", away=f"A{t}{j}", market=["Home win", "Over 2.5"][j], odds=1.7, model_prob=0.6, market_prob=0.55,
                             result="Win" if (t + j) % 3 else "Loss"))
    at.session_state["legs"] = pd.DataFrame(rows)
    at.run()
    assert not at.exception, at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Best so far" in text or any("Best so far" in m.value for m in at.markdown)


# ------------------------------------------------------------------ storage + password
class _Fake:
    def __init__(self): self.sheets = {}
    def read(self, name): return [list(r) for r in self.sheets.get(name, [])]
    def write(self, name, rows): self.sheets[name] = [list(r) for r in rows]


def _store_app(monkeypatch, fake):
    import streamlit as st
    import storage as sg
    st.cache_resource.clear()
    monkeypatch.setattr(sg, "SheetsBackend", lambda info, sid: fake)
    at = _app()
    at.secrets["sheet_id"] = "abc"
    at.secrets["gcp_service_account"] = {"client_email": "bot@example.iam.gserviceaccount.com"}
    return at


def test_tickets_autosave_and_reload(monkeypatch):
    fake = _Fake()
    at = _store_app(monkeypatch, fake).run()
    assert not at.exception, at.exception
    [b for b in at.button if b.label == "Add to slip"][0].click().run()
    assert not at.exception, at.exception
    assert len(fake.sheets["slip"]) == 2            # header + the new selection, saved without pressing anything
    # a brand-new session sees the saved slip
    at2 = _store_app(monkeypatch, fake).run()
    assert not at2.exception, at2.exception
    assert len(at2.session_state["slip"]) == 1 and at2.session_state["slip"].iloc[0]["market"] == "Home win"


def test_bad_storage_does_not_break_app(monkeypatch):
    import streamlit as st
    import storage as sg
    st.cache_resource.clear()
    def boom(info, sid): raise RuntimeError("not shared with the service account")
    monkeypatch.setattr(sg, "SheetsBackend", boom)
    at = _app()
    at.secrets["sheet_id"] = "abc"; at.secrets["gcp_service_account"] = {"client_email": "x"}
    at.run()
    assert not at.exception, at.exception
    assert any("not working" in e.value for e in at.error)


def test_password_gate():
    import streamlit as st
    st.cache_resource.clear()
    at = _app(); at.secrets["app_password"] = "open-sesame"
    at.run()
    assert not at.exception, at.exception
    assert len(at.text_input) == 1 and not at.selectbox      # only the password box
    at.text_input[0].input("wrong").run()
    assert any("Wrong password" in e.value for e in at.error) and not at.selectbox
    at.text_input[0].input("open-sesame").run()
    assert at.selectbox                                       # app unlocked


# ------------------------------------------------------------------ new tabs
def test_form_table_scan_and_compare_render():
    at = _app().run()
    assert not at.exception, at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "League table" in text and "Last 5" in text and "Compare two sets of settings" in text


def test_fixtures_scan_and_add_to_slip():
    at = _app().run()
    [b for b in at.button if b.label == "Scan fixtures"][0].click().run()
    assert not at.exception, at.exception
    res, skipped = at.session_state["scan_result"]
    assert len(res) == 3 and set(res["Rating"]) <= {"High", "Medium", "Low"}
    at.selectbox(key="scan_add_rate").select("All").run()
    [b for b in at.button if b.label.startswith("Add to slip (market")][0].click().run()
    assert not at.exception, at.exception
    assert len(at.session_state["slip"]) == 3 and at.session_state["slip"]["odds"].notna().all()


def test_compare_settings_button():
    at = _app().run()
    [b for b in at.button if b.label == "Compare A and B"][0].click().run()
    assert not at.exception, at.exception
    assert any("tested on" in e.value for e in list(at.info) + list(at.success))


def test_analyst_off_without_key_and_on_with_fake_client(monkeypatch):
    import analyst as an
    at = _app().run()
    assert any("not switched on" in i.value for i in at.info)
    from types import SimpleNamespace as NS
    class FC:
        def __init__(self): self.messages = self; self.n = 0
        def create(self, **kw):
            self.n += 1
            return NS(content=[NS(type="text", text="Lions slightly ahead. Trust: Medium.", citations=[NS(url="https://club.example/n", title="Club news")])],
                      stop_reason="end_turn", usage=NS(input_tokens=10, output_tokens=5, server_tool_use=NS(web_search_requests=1)))
    monkeypatch.setattr(an, "make_client", lambda k: FC())
    at2 = _app(); at2.secrets["anthropic_api_key"] = "sk-test"; at2.run()
    assert not at2.exception, at2.exception
    [b for b in at2.button if b.label == "Analyse the match selected above"][0].click().run()
    assert "Analyse" in at2.session_state["ai_q"]
    [b for b in at2.button if b.label == "Ask the analyst"][0].click().run()
    assert not at2.exception, at2.exception
    h = at2.session_state["ai_history"]
    assert len(h) == 1 and "Trust: Medium" in h[0]["a"] and h[0]["sources"][0][1] == "https://club.example/n" and "1 web searches" in h[0]["meta"]
    assert at2.session_state["ai_used"] == 1
