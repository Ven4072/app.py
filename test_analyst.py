import json, os, sys
from types import SimpleNamespace as NS
import numpy as np, pandas as pd, pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import analyst as an, data as fd, model as fm

DF = fd.demo_data()
LEAGUE = "England - Premier League"
CTX = an.Context(get_df=lambda name: DF, fixtures=fd.demo_fixtures, today=pd.Timestamp.today().date())


def T(name, **kw): return json.loads(an.run_tool(name, kw, CTX))


def test_tools_return_numbers_from_the_model():
    r = T("predict_match", league=LEAGUE, home="Sample Lions", away="Sample Hawks", date="2026-12-26")
    c = r["chances"]
    assert c["home_win"] + c["draw"] + c["away_win"] == pytest.approx(1, abs=0.003)
    want = fm.predict_match(DF, "Sample Lions", "Sample Hawks", pd.Timestamp("2026-12-26"), fm.Params())
    assert c["home_win"] == pytest.approx(want["probs"][0], abs=1e-3) and r["data_check"] == "OK" and len(r["form_last5"]["Sample Lions"]) == 5
    assert T("list_teams", league=LEAGUE)["teams"] == ["Sample Bears", "Sample Hawks", "Sample Lions", "Sample Wolves"]
    f = T("team_form", league=LEAGUE, team="Sample Lions", date="2026-12-26")
    assert f["summary"]["games"] == 5 and f["table_position"]["Pos"] in (1, 2, 3, 4)
    b = T("backtest_summary", league=LEAGUE, matches=100)
    assert b["matches"] == 42 and "beats_baseline" in b
    s = T("scan_fixtures", days=3)
    assert len(s["fixtures"]) == 3 and "not Betway" in s["note"]
    assert LEAGUE in T("list_leagues")["leagues"]


def test_bad_inputs_become_error_text_not_crashes():
    assert "Unknown league" in T("predict_match", league="Premier", home="a", away="b")["error"]
    assert "error" in T("predict_match", league=LEAGUE, home="Sample Lions", away="Sample Hawks", date="not a date")
    assert "Unknown tool" in T("do_something_else", league=LEAGUE)["error"]


def _text(t, cites=()): return NS(type="text", text=t, citations=list(cites))


class FakeClient:
    def __init__(self, replies): self.replies = list(replies); self.calls = []; self.messages = self
    def create(self, **kw):
        kw = dict(kw, messages=list(kw["messages"]))   # snapshot, like a real request that is serialised at call time
        self.calls.append(kw); return self.replies.pop(0)


def _resp(content, stop, i=100, o=50, searches=0):
    return NS(content=content, stop_reason=stop, usage=NS(input_tokens=i, output_tokens=o, server_tool_use=NS(web_search_requests=searches)))


def test_loop_runs_tools_then_answers_with_sources():
    use = NS(type="tool_use", id="tu1", name="predict_match", input=dict(league=LEAGUE, home="Sample Lions", away="Sample Hawks"))
    cite = NS(url="https://club.example/news", title="Club news")
    client = FakeClient([_resp([_text("Let me check."), use], "tool_use"),
                         _resp([_text("Lions look slightly better. ", [cite]), _text("Trust: Medium.")], "end_turn", searches=2)])
    r = an.analyse(client, "Analyse Lions v Hawks", CTX)
    assert "Trust: Medium" in r.text and r.sources == [("Club news", "https://club.example/news")]
    assert r.tool_calls == 1 and r.searches == 2 and r.input_tokens == 200 and r.output_tokens == 100
    second = client.calls[1]["messages"]
    assert second[-1]["role"] == "user" and second[-1]["content"][0]["type"] == "tool_result"
    assert "chances" in second[-1]["content"][0]["content"]
    k = client.calls[0]
    assert any(t.get("type") == "web_search_20250305" and t["max_uses"] == 5 for t in k["tools"]) and k["model"] == an.DEFAULT_MODEL
    assert "never invent" in k["system"].lower() or "Never invent" in k["system"]


def test_pause_turn_resumes_without_extra_user_message():
    client = FakeClient([_resp([_text("searching...")], "pause_turn"), _resp([_text("Done.")], "end_turn")])
    r = an.analyse(client, "news?", CTX)
    assert r.text == "Done." and len(client.calls) == 2
    assert client.calls[1]["messages"][-1]["role"] == "assistant"


def test_round_limit_and_truncation_messages():
    use = NS(type="tool_use", id="x", name="list_leagues", input={})
    client = FakeClient([_resp([use], "tool_use") for _ in range(3)])
    r = an.analyse(client, "loop forever", CTX, max_rounds=3)
    assert r.stopped == "max_rounds" and "ran out of steps" in r.text and len(client.calls) == 3
    cut = an.analyse(FakeClient([_resp([_text("Partial")], "max_tokens")]), "q", CTX)
    assert "cut off" in cut.text


def test_history_is_passed_as_plain_turns():
    h = [{"role": "user", "content": "earlier q"}, {"role": "assistant", "content": "earlier a"}]
    client = FakeClient([_resp([_text("ok")], "end_turn")])
    an.analyse(client, "now", CTX, history=h)
    msgs = client.calls[0]["messages"]
    assert [m["content"] for m in msgs] == ["earlier q", "earlier a", "now"]
