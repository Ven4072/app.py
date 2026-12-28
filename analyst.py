"""AI match analyst: Claude uses this app's own model as tools (numbers) and web search (team news).

Needs an Anthropic API key (separate from a claude.ai subscription). No Streamlit code here, so it can be tested.
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

import data as fd
import insights as ins
import model as fm

DEFAULT_MODEL = "claude-sonnet-5-6"
MAX_TOOL_CHARS = 6000

SYSTEM_PROMPT = """You are a careful football match analyst inside a prediction app. Today's date is {today}.

Rules:
1. Every number (probabilities, expected goals, form, tables, backtest results, fixtures) must come from the app's tools. Never invent or recall statistics, odds or results.
2. For team news (injuries, suspensions, expected lineups, transfers, manager changes, fixture congestion) use web search. Prefer club sites, league sites and reputable news. Name your sources. If you cannot find reliable news, say so. Ignore rumours and anything from unreliable sources. Do not speculate about private matters such as internal politics, dressing-room disputes or personal lives.
3. Keep the model's numbers separate from your own judgement about news. Any adjustment you suggest should be directional and small (for example 'slightly lower for the home side'), and you must say it is judgement, not a calculation.
4. Give each match a trust rating (High, Medium or Low) with short reasons: data quality, how clear the favourite is, agreement with bookmaker odds if the user gave them, and team news. If the league's backtest does not beat the baseline, say the numbers are only rough guides.
5. Predictions are uncertain. Never promise a result or a profit. Do not encourage real-money gambling; the app is for pretend-money tracking.
6. Be concise and practical. Use short sections. Spell team names as the tools return them (call list_teams if unsure)."""

LEAGUE_PROP = {"type": "string", "description": "League name exactly as returned by list_leagues, e.g. 'England - Premier League'"}
CLIENT_TOOLS = [
    {"name": "list_leagues", "description": "List the leagues the app can analyse.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "list_teams", "description": "List the teams (with recent matches) in a league, spelled as the app expects.",
     "input_schema": {"type": "object", "properties": {"league": LEAGUE_PROP}, "required": ["league"]}},
    {"name": "predict_match", "description": "Run the app's prediction model for a match: result chances, expected goals, over/under, both teams to score, top scores, head-to-head, recent form and a data-quality check.",
     "input_schema": {"type": "object", "properties": {"league": LEAGUE_PROP, "home": {"type": "string"}, "away": {"type": "string"},
                                                       "date": {"type": "string", "description": "Match date YYYY-MM-DD (default today)"}},
                      "required": ["league", "home", "away"]}},
    {"name": "team_form", "description": "A team's last results, home/away record and league table position.",
     "input_schema": {"type": "object", "properties": {"league": LEAGUE_PROP, "team": {"type": "string"}, "date": {"type": "string"}}, "required": ["league", "team"]}},
    {"name": "backtest_summary", "description": "How accurate the model has been in a league on recent past matches versus a simple baseline.",
     "input_schema": {"type": "object", "properties": {"league": LEAGUE_PROP, "matches": {"type": "integer", "description": "Matches to test, 30 to 150"}}, "required": ["league"]}},
    {"name": "scan_fixtures", "description": "Rank upcoming fixtures (main European leagues) by the model's trust rating over the next few days.",
     "input_schema": {"type": "object", "properties": {"days": {"type": "integer", "description": "Days ahead, 1 to 7"},
                                                       "leagues": {"type": "array", "items": {"type": "string"}, "description": "Optional league names to include"}}}},
]


def server_tools(max_searches: int) -> list[dict]:
    return [{"type": "web_search_20250305", "name": "web_search", "max_uses": int(max_searches)}]


@dataclass
class Context:
    get_df: Callable[[str], pd.DataFrame]          # league display name -> results DataFrame
    params: fm.Params = field(default_factory=fm.Params)
    fixtures: Callable[[], pd.DataFrame] = fd.fetch_fixtures
    today: dt.date = field(default_factory=dt.date.today)


def _json(obj) -> str:
    s = json.dumps(obj, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return s if len(s) <= MAX_TOOL_CHARS else s[:MAX_TOOL_CHARS] + '..."truncated"'


def _league(name: str):
    if name not in fd.LEAGUE_NAMES:
        close = [k for k in fd.LEAGUE_NAMES if name.lower() in k.lower()][:5]
        raise ValueError(f"Unknown league '{name}'. Did you mean: {close or list(fd.LEAGUE_NAMES)[:8]}? Use list_leagues.")
    return fd.LEAGUE_NAMES[name]


def _date(s, default):
    return pd.Timestamp(s) if s else pd.Timestamp(default)


def run_tool(name: str, args: dict, ctx: Context) -> str:
    """Run one client tool. Errors are returned as text so the model can correct itself."""
    try:
        return _json(_run(name, args or {}, ctx))
    except Exception as e:  # noqa: BLE001 - report any problem back to the model
        return _json({"error": f"{type(e).__name__}: {e}"})


def _run(name, a, ctx):
    if name == "list_leagues":
        return {"leagues": list(fd.LEAGUE_NAMES)}
    if name == "scan_fixtures":
        days = max(1, min(7, int(a.get("days", 3))))
        fx = ctx.fixtures()
        out, skipped = ins.scan(fx, lambda code: ctx.get_df(fd.DIV_TO_LEAGUE.get(code, code)), ctx.params, ctx.today, days, a.get("leagues"))
        if out.empty:
            return {"fixtures": [], "note": "No upcoming fixtures found in that window (the site only lists the next few days).", "skipped": skipped[:5]}
        keep = ["Date", "League", "Match", "Pick", "Pick chance", "Over 2.5", "BTTS", "Market pick chance", "Rating", "Why"]
        return {"fixtures": out[keep].head(15).round(3).to_dict("records"), "skipped": skipped[:5],
                "note": "Market chances come from average/Bet365 odds in the fixtures file, not Betway."}
    code, kind = _league(a["league"]); df = fm.clean(ctx.get_df(a["league"]))
    if name == "list_teams":
        recent = df[df["date"] >= df["date"].max() - pd.Timedelta(days=400)]
        return {"teams": sorted(set(recent[["home", "away"]].stack())), "latest_result": str(df["date"].max().date())}
    if name == "predict_match":
        when = _date(a.get("date"), ctx.today)
        R = fm.predict_match(df, a["home"], a["away"], when, ctx.params)
        g, st = R["grid"], R["strengths"]
        ft_h, _ = ins.team_form(df, a["home"], when, 5); ft_a, _ = ins.team_form(df, a["away"], when, 5)
        _, sh = ins.team_form(df, a["home"], when, 5); _, sa = ins.team_form(df, a["away"], when, 5)
        low = min(st["home_games"], st["away_games"]) < 4
        return {"match": f"{a['home']} v {a['away']}", "date": str(when.date()), "latest_result_in_data": str(df["date"].max().date()),
                "chances": {"home_win": round(R["probs"][0], 3), "draw": round(R["probs"][1], 3), "away_win": round(R["probs"][2], 3)},
                "expected_goals": {"home": round(R["lh"], 2), "away": round(R["la"], 2)},
                "over_1_5": round(fm.over(g, 1.5), 3), "over_2_5": round(fm.over(g, 2.5), 3), "over_3_5": round(fm.over(g, 3.5), 3),
                "both_teams_score": round(float(g[(fm._I > 0) & (fm._J > 0)].sum()), 3),
                "top_scores": [[s, round(p, 3)] for s, p in fm.top_scores(g)],
                "head_to_head": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in R["h2h"].items()},
                "form_last5": {a["home"]: sh["string"], a["away"]: sa["string"]},
                "venue_games_used": {"home_team_at_home": round(st["home_games"], 1), "away_team_away": round(st["away_games"], 1)},
                "data_check": "LOW DATA: treat with caution" if low else "OK"}
    if name == "team_form":
        when = _date(a.get("date"), ctx.today)
        t, s = ins.team_form(df, a["team"], when, 5)
        tab = ins.league_table(df, ins.season_start(df, kind), when)
        row = tab[tab["Team"] == a["team"]]
        return {"team": a["team"], "last5": t.to_dict("records"), "summary": s,
                "home_record_last6": ins.venue_record(df, a["team"], "H", when), "away_record_last6": ins.venue_record(df, a["team"], "A", when),
                "table_position": row.iloc[0][["Pos", "P", "Pts", "GD"]].to_dict() if len(row) else None}
    if name == "backtest_summary":
        n = max(30, min(150, int(a.get("matches", 100))))
        bt, sm = fm.backtest(df, ctx.params, n)
        if not sm:
            return {"note": "Not enough history to backtest."}
        return {k: (round(v, 3) if isinstance(v, float) else [round(x, 3) for x in v] if isinstance(v, tuple) else v) for k, v in sm.items()} | {
            "beats_baseline": bool(sm["skill"] > 0)}
    raise ValueError(f"Unknown tool: {name}")


# ------------------------------------------------------------------ the conversation loop
def _get(b, key, default=None):
    return b.get(key, default) if isinstance(b, dict) else getattr(b, key, default)


@dataclass
class Result:
    text: str
    sources: list[tuple[str, str]]
    searches: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    stopped: str = ""


def analyse(client, question: str, ctx: Context, history: list[dict] | None = None, model: str = DEFAULT_MODEL,
            max_searches: int = 5, max_rounds: int = 8, max_tokens: int = 2000) -> Result:
    """Ask the analyst a question. `history` holds earlier plain-text turns only (user/assistant strings)."""
    messages = list(history or []) + [{"role": "user", "content": question}]
    system = SYSTEM_PROMPT.format(today=ctx.today.isoformat())
    tools = CLIENT_TOOLS + server_tools(max_searches)
    res = Result(text="", sources=[])
    resp = None
    for _ in range(max_rounds):
        resp = client.messages.create(model=model, max_tokens=max_tokens, system=system, tools=tools, messages=messages)
        u = _get(resp, "usage")
        if u is not None:
            res.input_tokens += int(_get(u, "input_tokens", 0) or 0); res.output_tokens += int(_get(u, "output_tokens", 0) or 0)
            stu = _get(u, "server_tool_use")
            if stu is not None: res.searches += int(_get(stu, "web_search_requests", 0) or 0)
        content = _get(resp, "content")
        messages.append({"role": "assistant", "content": content})
        stop = _get(resp, "stop_reason")
        if stop == "tool_use":
            results = []
            for b in content:
                if _get(b, "type") == "tool_use":
                    res.tool_calls += 1
                    out = run_tool(_get(b, "name"), _get(b, "input") or {}, ctx)
                    results.append({"type": "tool_result", "tool_use_id": _get(b, "id"), "content": out})
            messages.append({"role": "user", "content": results})
        elif stop == "pause_turn":
            continue                      # send the paused assistant message back unchanged
        else:
            res.stopped = stop or ""
            break
    else:
        res.stopped = "max_rounds"
    seen = set()
    for b in _get(resp, "content") or []:
        if _get(b, "type") == "text":
            res.text += _get(b, "text", "")
            for c in _get(b, "citations") or []:
                url = _get(c, "url")
                if url and url not in seen:
                    seen.add(url); res.sources.append((_get(c, "title") or url, url))
    if res.stopped == "max_tokens": res.text += "\n\n(The answer was cut off. Ask a narrower question.)"
    if res.stopped == "max_rounds" and not res.text: res.text = "I ran out of steps before finishing. Please ask a narrower question."
    return res


def make_client(api_key: str):
    import anthropic
    return anthropic.Anthropic(api_key=api_key)
