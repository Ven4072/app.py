"""Analysis helpers: fixtures scan with trust ratings, team form, league table."""
from __future__ import annotations

import datetime as dt
from dataclasses import replace

import numpy as np
import pandas as pd

import model as fm

PICKS = ["Home win", "Draw", "Away win"]
RATING_ORDER = {"High": 0, "Medium": 1, "Low": 2}


# ------------------------------------------------------------------ bookmaker odds in fixtures.csv
def _odds(r, names):
    vals = [r.get(n, np.nan) for n in names]
    return tuple(float(v) for v in vals) if all(pd.notna(v) and v > 1 for v in vals) else None


def market_from_row(r) -> dict:
    """No-margin bookmaker chances from a fixtures row: average odds first, then Bet365. (Not Betway.)"""
    out = dict(result=None, over25=None, source=None, odds=None)
    for names, src in ((("AvgH", "AvgD", "AvgA"), "market average"), (("B365H", "B365D", "B365A"), "Bet365")):
        o = _odds(r, names)
        if o:
            out["result"] = fm.remove_margin_three(*o); out["source"] = src; out["odds"] = o; break
    for names in (("Avg>2.5", "Avg<2.5"), ("B365>2.5", "B365<2.5")):
        o = _odds(r, names)
        if o:
            out["over25"] = fm.remove_margin_two(*o); break
    return out


# ------------------------------------------------------------------ trust rating
def rate(top_prob: float, min_games: float, gap) -> tuple[str, list[str]]:
    """High / Medium / Low with plain-English reasons. gap = |model - market| on the picked outcome, or None."""
    why = []
    if min_games < 4:
        return "Low", ["too little recent data for one of the teams"]
    confident = top_prob >= 0.55
    enough = min_games >= 8
    agrees = None if gap is None else gap <= 0.06
    why.append(f"model says {top_prob:.0%}" + (" (clear favourite)" if confident else " (not a clear favourite)" if top_prob < 0.45 else ""))
    why.append("good data" if enough else "fewer than 8 recent venue games")
    if agrees is True: why.append("agrees with the market")
    elif agrees is False: why.append(f"model and market differ by {gap:.0%}")
    if confident and enough and agrees is not False: return "High", why
    if confident or enough: return "Medium", why
    return "Low", why


def scan(fixtures: pd.DataFrame, get_df, params: fm.Params = fm.Params(), today=None, days: int = 3,
         leagues: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Model every upcoming fixture in the window and rank by trust. get_df(code) -> results DataFrame for that league."""
    today = pd.Timestamp(today or dt.date.today()).normalize()
    f = fixtures[(fixtures["date"] >= today) & (fixtures["date"] <= today + pd.Timedelta(days=days))]
    if leagues: f = f[f["league"].isin(leagues)]
    p0 = replace(params, mkt_w=0, mkt_w1=0)
    rows, skipped, cache = [], [], {}
    for _, r in f.iterrows():
        code = r["code"]
        if code not in cache: cache[code] = get_df(code)
        df = cache[code]
        if df is None or len(df) == 0:
            skipped.append(f"{r['home']} v {r['away']}: no results data for {r['league']}"); continue
        try:
            R = fm.predict_match(df, r["home"], r["away"], r["date"], p0)
        except (ValueError, KeyError) as e:
            skipped.append(f"{r['home']} v {r['away']}: {e}"); continue
        pr = np.array(R["probs"]); k = int(pr.argmax())
        mk = market_from_row(r)
        gap = abs(pr[k] - mk["result"][k]) if mk["result"] else None
        mg = min(R["strengths"]["home_games"], R["strengths"]["away_games"])
        rating, why = rate(float(pr[k]), float(mg), gap)
        g = R["grid"]
        rows.append({"Date": r["date"].strftime("%Y-%m-%d"), "Time": r.get("time", ""), "League": r["league"],
                     "Match": f"{r['home']} v {r['away']}", "Pick": PICKS[k], "Pick chance": float(pr[k]),
                     "Home": float(pr[0]), "Draw": float(pr[1]), "Away": float(pr[2]),
                     "Over 2.5": fm.over(g, 2.5), "BTTS": float(g[(fm._I > 0) & (fm._J > 0)].sum()),
                     "Market pick chance": float(mk["result"][k]) if mk["result"] else np.nan,
                     "Market over 2.5": mk["over25"] if mk["over25"] is not None else np.nan,
                     "Market odds (pick)": float(mk["odds"][k]) if mk["odds"] else np.nan,
                     "Rating": rating, "Why": "; ".join(why), "Games used": float(mg), "_home": r["home"], "_away": r["away"], "_code": code})
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(by=["Rating", "Pick chance"], key=lambda s: s.map(RATING_ORDER) if s.name == "Rating" else -s).reset_index(drop=True)
    return out, skipped


# ------------------------------------------------------------------ form and table
def team_form(df: pd.DataFrame, team: str, as_of, n: int = 5) -> tuple[pd.DataFrame, dict]:
    d = fm.clean(df); as_of = pd.Timestamp(as_of)
    m = d[((d["home"] == team) | (d["away"] == team)) & (d["date"] < as_of)].tail(n)
    rows = []
    for _, r in m.iterrows():
        home = r["home"] == team
        gf, ga = (r["hg"], r["ag"]) if home else (r["ag"], r["hg"])
        rows.append({"Date": r["date"].strftime("%Y-%m-%d"), "Venue": "H" if home else "A", "Opponent": r["away"] if home else r["home"],
                     "Score": f"{int(gf)}-{int(ga)}", "Result": "W" if gf > ga else "D" if gf == ga else "L", "_gf": gf, "_ga": ga})
    t = pd.DataFrame(rows, columns=["Date", "Venue", "Opponent", "Score", "Result", "_gf", "_ga"])
    s = dict(games=len(t), wins=int((t["Result"] == "W").sum()), draws=int((t["Result"] == "D").sum()), losses=int((t["Result"] == "L").sum()),
             gf=float(t["_gf"].sum()), ga=float(t["_ga"].sum()), points=int(3 * (t["Result"] == "W").sum() + (t["Result"] == "D").sum()),
             string="".join(t["Result"]))
    return t.drop(columns=["_gf", "_ga"]), s


def venue_record(df: pd.DataFrame, team: str, venue: str, as_of, n: int = 6) -> dict:
    d = fm.clean(df); as_of = pd.Timestamp(as_of)
    col = "home" if venue == "H" else "away"
    m = d[(d[col] == team) & (d["date"] < as_of)].tail(n)
    gf = m["hg"] if venue == "H" else m["ag"]; ga = m["ag"] if venue == "H" else m["hg"]
    return dict(games=len(m), wins=int((gf > ga).sum()), draws=int((gf == ga).sum()), losses=int((gf < ga).sum()),
                gf=float(gf.sum()), ga=float(ga.sum()))


def season_start(df: pd.DataFrame, kind: str) -> pd.Timestamp:
    latest = fm.clean(df)["date"].max()
    if kind == "X": return pd.Timestamp(latest.year, 1, 1)
    return pd.Timestamp(latest.year if latest.month >= 7 else latest.year - 1, 7, 1)


def league_table(df: pd.DataFrame, start, as_of=None) -> pd.DataFrame:
    """Standard table from results. Points, goal difference, goals for. Deductions and head-to-head tie-breaks are not applied."""
    d = fm.clean(df); d = d[d["date"] >= pd.Timestamp(start)]
    if as_of is not None: d = d[d["date"] < pd.Timestamp(as_of)]
    t = {}
    for _, r in d.iterrows():
        for team, gf, ga in ((r["home"], r["hg"], r["ag"]), (r["away"], r["ag"], r["hg"])):
            x = t.setdefault(team, dict(P=0, W=0, D=0, L=0, GF=0, GA=0))
            x["P"] += 1; x["GF"] += gf; x["GA"] += ga
            if gf > ga: x["W"] += 1
            elif gf == ga: x["D"] += 1
            else: x["L"] += 1
    out = pd.DataFrame.from_dict(t, orient="index")
    if out.empty: return pd.DataFrame(columns=["Pos", "Team", "P", "W", "D", "L", "GF", "GA", "GD", "Pts"])
    out["GD"] = out["GF"] - out["GA"]; out["Pts"] = 3 * out["W"] + out["D"]
    out = out.reset_index().rename(columns={"index": "Team"}).sort_values(["Pts", "GD", "GF", "Team"], ascending=[False, False, False, True]).reset_index(drop=True)
    out.insert(0, "Pos", range(1, len(out) + 1))
    for c in ("GF", "GA", "GD"): out[c] = out[c].astype(int)
    return out
