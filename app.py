"""Football Predictor: a phone-friendly web app (run with: streamlit run app.py)."""
import datetime as dt
import hashlib
import hmac
import os

import numpy as np
import pandas as pd
import streamlit as st

import analyst as an
import data as fd
import insights as ins
import model as fm
import storage as sg
import tracker as tk

st.set_page_config(page_title="Football Predictor", page_icon="⚽", layout="centered")


def secret(key, default=None):
    try:
        return st.secrets[key]
    except Exception:
        return default


_pw = secret("app_password")
if _pw and not st.session_state.get("authed"):
    st.title("⚽ Football Predictor")
    _entered = st.text_input("Password", type="password")
    if _entered and hmac.compare_digest(_entered.encode(), str(_pw).encode()):
        st.session_state["authed"] = True
        st.rerun()
    if _entered:
        st.error("Wrong password.")
    st.stop()


@st.cache_resource
def _make_store(_sa, sid):
    return sg.Store(sg.SheetsBackend(dict(_sa), sid))   # failures are not cached, so a fixed Secrets box works after a reboot


def get_store():
    """Returns (store, error text, list of missing secret names, names of the secrets that were found)."""
    sa, sid = secret("gcp_service_account"), secret("sheet_id")
    try:
        found = sorted(str(k) for k in st.secrets.keys())
    except Exception:
        found = []
    missing = [k for k, v in (("sheet_id", sid), ("gcp_service_account", sa)) if not v]
    if missing:
        return None, None, missing, found
    try:
        return _make_store(sa, str(sid)), None, [], found
    except Exception as e:  # wrong sheet id, sheet not shared, bad key...
        return None, f"{type(e).__name__}: {e}", [], found


STORE, STORE_ERR, STORE_MISSING, SECRETS_FOUND = get_store()

pct = lambda x: "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.0%}"
pct1 = lambda x: "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.1%}"


@st.cache_data(ttl=6 * 3600, show_spinner="Downloading results...")
def load(code: str, kind: str, demo: bool) -> pd.DataFrame:
    return fd.demo_data() if demo else fd.fetch_league(code, kind)


@st.cache_data(ttl=3 * 3600, show_spinner="Downloading fixtures...")
def load_fixtures(demo: bool) -> pd.DataFrame:
    return fd.demo_fixtures() if demo else fd.fetch_fixtures()


st.title("⚽ Football Predictor")
st.caption("Pick a league and two teams. Estimates, not certainties. This is not betting advice.")

demo = st.checkbox("Use demo data (no internet needed)", value=os.environ.get("FP_DEMO") == "1")
league = st.selectbox("League", list(fd.LEAGUE_NAMES), index=0)
code, kind = fd.LEAGUE_NAMES[league]
df = load(code, kind, demo)
if df.empty:
    st.error("No results could be downloaded for this league. Try another league, or try again later.")
    st.stop()
df = fm.clean(df)
latest = df["date"].max()
st.caption(f"{len(df):,} matches loaded. Latest result: {latest:%Y-%m-%d}.")

teams_recent = sorted(set(df[df["date"] >= latest - pd.Timedelta(days=400)][["home", "away"]].stack()))
c1, c2 = st.columns(2)
home = c1.selectbox("Home team", teams_recent, index=0)
away = c2.selectbox("Away team", teams_recent, index=min(1, len(teams_recent) - 1))
as_of = st.date_input("Match date (results before this date are used)", value=dt.date.today())

with st.expander("Model settings (starting values, tune with the Backtest tab)"):
    s1, s2 = st.columns(2)
    half_life = s1.slider("Recency half-life (days)", 30, 900, 300)
    shrink = s2.slider("Caution (pseudo-games)", 0.0, 20.0, 6.0, 0.5)
    venue_w = s1.slider("Weight on venue form", 0.0, 1.0, 0.35, 0.05)
    h2h_w = s2.slider("Largest head-to-head weight", 0.0, 0.6, 0.15, 0.05)
    rho = s1.slider("Low-score adjustment (rho)", -0.3, 0.1, -0.10, 0.01)
    lookback = s2.slider("Look-back limit (days)", 200, 2000, 1000, 50)
    mkt_w = s1.slider("Weight on bookmaker total goals", 0.0, 1.0, 0.5, 0.05)
    mkt_w1 = s2.slider("Weight on bookmaker match result", 0.0, 1.0, 0.5, 0.05)
P = fm.Params(half_life=half_life, lookback=lookback, shrink=shrink, venue_w=venue_w,
              h2h_w=h2h_w, rho=rho, mkt_w=mkt_w, mkt_w1=mkt_w1)

tab_pred, tab_goals, tab_form, tab_h2h, tab_bt, tab_bets, tab_scan, tab_ai, tab_about = st.tabs(["Prediction", "Goals & odds", "Form & table", "Head-to-head", "Backtest", "Tickets", "Fixtures scan", "Analyst", "About"])
if "legs" not in st.session_state:
    st.session_state["legs"] = pd.DataFrame(columns=tk.LEG_COLS)
if "slip" not in st.session_state:
    st.session_state["slip"] = pd.DataFrame(columns=tk.SLIP_COLS)
if STORE is not None and "store_loaded" not in st.session_state:
    try:
        _l, _s = STORE.load_all()
        st.session_state["legs"], st.session_state["slip"] = _l, _s
        st.session_state["store_ok"] = True
        st.session_state["saved_hash"] = None
    except Exception as e:
        st.session_state["store_ok"] = False
        st.session_state["store_msg"] = f"Could not load from Google Sheets: {type(e).__name__}: {e}"
    st.session_state["store_loaded"] = True


def _state_hash():
    return hashlib.md5((st.session_state["legs"].to_csv(index=False) + "|" + st.session_state["slip"].to_csv(index=False)).encode()).hexdigest()


if STORE is not None and "store_loaded" in st.session_state and st.session_state.get("store_ok") and st.session_state.get("saved_hash") is None:
    st.session_state["saved_hash"] = _state_hash()

# ------------------------------------------------------------ odds input (goals tab)
with tab_goals:
    st.subheader("Bookmaker odds (optional)")
    st.caption("Type decimal odds from your bookmaker, for example 1.85. Enter BOTH over and under for a line, "
               "and leave lines blank if they are not offered. Odds are used only in this session and are not saved.")
    lines_df = pd.DataFrame({"Line": fm.LINES, "Over odds": [None] * 9, "Under odds": [None] * 9})
    edited = st.data_editor(lines_df, hide_index=True, width="stretch", disabled=["Line"], key="lines",
                            column_config={"Line": st.column_config.NumberColumn(format="%.1f"),
                                           "Over odds": st.column_config.NumberColumn(min_value=1.01, format="%.2f"),
                                           "Under odds": st.column_config.NumberColumn(min_value=1.01, format="%.2f")})
    res_df = pd.DataFrame({"Home": [None], "Draw": [None], "Away": [None]})
    res_ed = st.data_editor(res_df, hide_index=True, width="stretch", key="result",
                            column_config={c: st.column_config.NumberColumn(min_value=1.01, format="%.2f") for c in res_df.columns})

nz = lambda v: None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)
totals_odds = {float(ln): (nz(o), nz(u)) for ln, o, u in zip(edited["Line"], edited["Over odds"], edited["Under odds"])
               if nz(o) is not None and nz(u) is not None}
ro = [nz(res_ed.iloc[0][c]) for c in ("Home", "Draw", "Away")]
result_odds = tuple(ro) if all(x is not None for x in ro) else None


# ------------------------------------------------------------ fixtures scan
def _color_rating(v):
    return {"High": "background-color:#C6EFCE", "Medium": "background-color:#FFEB9C", "Low": "background-color:#FFC7CE"}.get(v, "")


with tab_scan:
    st.subheader("Fixtures scan")
    st.caption("Models the upcoming matches and ranks them by how far to trust the model. Fixtures come from football-data.co.uk "
               "(main European leagues, the next few days; its odds are added on Friday and Tuesday afternoons). "
               "Market odds shown are the average or Bet365, not Betway.")
    fx = load_fixtures(demo)
    if fx.empty:
        st.warning("No fixtures could be downloaded right now. Try again later, or use the Prediction tab for a single match.")
    else:
        in_window = fx[fx["date"] >= pd.Timestamp.today().normalize()]
        days = st.slider("Days ahead", 1, 7, 3, key="scan_days")
        opts = sorted(in_window["league"].dropna().unique())
        top = list(in_window["league"].value_counts().head(5).index)
        chosen = st.multiselect("Leagues to scan", opts, default=top, key="scan_leagues")
        st.caption("Scanning downloads each league's history the first time, which can take a minute.")
        if st.button("Scan fixtures"):
            with st.spinner("Modelling fixtures..."):
                get = lambda code: load(code, "M", demo)
                res, skipped = ins.scan(fx, get, P, dt.date.today(), days, chosen)
            st.session_state["scan_result"] = (res, skipped)
        if "scan_result" in st.session_state:
            res, skipped = st.session_state["scan_result"]
            if res.empty:
                st.info("No fixtures found for those leagues in that window.")
            else:
                best = res[res["Rating"] == "High"]
                st.write(f"**{len(res)} matches modelled. {len(best)} rated High.**")
                show = res[["Date", "Time", "League", "Match", "Pick", "Pick chance", "Home", "Draw", "Away", "Over 2.5", "BTTS",
                            "Market pick chance", "Rating", "Why"]]
                st.dataframe(show.style.format({c: "{:.0%}" for c in ["Pick chance", "Home", "Draw", "Away", "Over 2.5", "BTTS", "Market pick chance"]}, na_rep="-")
                             .map(_color_rating, subset=["Rating"]), hide_index=True, width="stretch")
                st.caption("High = a clear favourite, enough recent data, and no big disagreement with the market. It is a guide to which "
                           "predictions are more reliable, not a guarantee. Team news (injuries, lineups) is not included: use the Analyst tab.")
                rate_pick = st.selectbox("Add picks to my slip", ["High", "High and Medium", "All"], key="scan_add_rate")
                if st.button("Add to slip (market-average odds as a stand-in)"):
                    sel = res[res["Rating"].isin({"High": ["High"], "High and Medium": ["High", "Medium"], "All": ["High", "Medium", "Low"]}[rate_pick])]
                    sel = sel[sel["Market odds (pick)"].notna()]
                    rows = [dict(date=pd.Timestamp(r["Date"]), league=r["League"], home=r["_home"], away=r["_away"], market=r["Pick"],
                                 odds=round(float(r["Market odds (pick)"]), 2), model_prob=round(float(r["Pick chance"]), 4),
                                 market_prob=round(float(r["Market pick chance"]), 4)) for _, r in sel.iterrows()]
                    if rows:
                        st.session_state["slip"] = pd.concat([st.session_state["slip"], pd.DataFrame(rows)], ignore_index=True)
                        st.success(f"Added {len(rows)} selection(s). Edit the odds to Betway's in the Tickets tab before building tickets.")
                    else:
                        st.info("Nothing to add: those fixtures have no odds yet.")
            if skipped:
                with st.expander(f"{len(skipped)} fixture(s) skipped"):
                    for x in skipped: st.write(x)

# ------------------------------------------------------------ AI analyst
with tab_ai:
    st.subheader("AI analyst")
    key = secret("anthropic_api_key")
    if not key:
        st.info("The analyst is not switched on. It needs an Anthropic API key (separate from a claude.ai subscription) added to this app's "
                "Secrets as `anthropic_api_key`. See the README. The rest of the app works without it.")
    else:
        st.caption("Ask about a match or the day's fixtures. The analyst uses this app's model for the numbers and searches the web for team news "
                   "(injuries, lineups, transfers). It can be wrong: check its sources. Each question uses your API credit, and web searches cost "
                   "extra ($10 per 1,000 searches at the time of writing).")
        limit = int(secret("analyst_question_limit", 15))
        used = st.session_state.get("ai_used", 0)
        hist = st.session_state.setdefault("ai_history", [])

        def _ask_selected():
            note = ""
            if totals_odds or result_odds:
                note = f" The user typed these bookmaker decimal odds: totals {totals_odds or 'none'}, result {result_odds or 'none'}."
            st.session_state["ai_q"] = (f"Analyse {home} v {away} ({league}) on {as_of:%Y-%m-%d}. Give the model view, check team news, "
                                        f"and give a trust rating.{note}")

        def _ask_scan():
            st.session_state["ai_q"] = "Which matches in the next 3 days look most predictable? Check team news on your top 3 and give trust ratings."
        q1, q2 = st.columns(2)
        q1.button("Analyse the match selected above", on_click=_ask_selected)
        q2.button("Find the most predictable matches", on_click=_ask_scan)
        question = st.text_area("Your question", key="ai_q", height=100)
        max_search = st.slider("Most web searches per question", 0, 10, 4, key="ai_searches")
        if st.button("Ask the analyst") and question.strip():
            if used >= limit:
                st.warning(f"Question limit reached for this session ({limit}). Refresh the page to start again.")
            else:
                ctx = an.Context(get_df=lambda name: load(*fd.LEAGUE_NAMES[name], demo), params=P,
                                 fixtures=(fd.demo_fixtures if demo else fd.fetch_fixtures), today=dt.date.today())
                past = [m for h in hist[-3:] for m in ({"role": "user", "content": h["q"]}, {"role": "assistant", "content": h["a"]})]
                try:
                    with st.spinner("Analysing..."):
                        r = an.analyse(an.make_client(str(key)), question.strip(), ctx, past, str(secret("anthropic_model", an.DEFAULT_MODEL)), max_search)
                    hist.append(dict(q=question.strip(), a=r.text, sources=r.sources, meta=f"{r.tool_calls} tool calls, {r.searches} web searches, "
                                                                                              f"{r.input_tokens + r.output_tokens:,} tokens"))
                    st.session_state["ai_used"] = used + 1
                except Exception as e:  # bad key, no credit, network...
                    st.error(f"The analyst could not answer: {type(e).__name__}: {e}")
        for h in reversed(hist):
            with st.container(border=True):
                st.markdown(f"**You:** {h['q']}")
                st.markdown(h["a"])
                if h["sources"]:
                    st.markdown("**Sources:** " + " | ".join(f"[{t}]({u})" for t, u in h["sources"]))
                st.caption(h["meta"])
        st.caption(f"Questions this session: {st.session_state.get('ai_used', 0)} of {limit}.")

# ------------------------------------------------------------ prediction
err = None
if home == away:
    err = "Pick two different teams."
else:
    try:
        R = fm.predict_match(df, home, away, as_of, P, totals_odds or None, result_odds)
    except ValueError as e:
        err = str(e)
if err:
    with tab_pred:
        st.warning(err)
    st.stop()

grid, diag, st_ = R["grid"], R["diag"], R["strengths"]
pH, pD, pA = R["probs"]
low = min(st_["home_games"], st_["away_games"]) < 4
with tab_pred:
    st.subheader(f"{home} vs {away}")
    m1, m2, m3 = st.columns(3)
    m1.metric(f"{home} win", pct(pH)); m2.metric("Draw", pct(pD)); m3.metric(f"{away} win", pct(pA))
    st.bar_chart(pd.DataFrame({"Chance": [pH, pD, pA]}, index=[f"{home} win", "Draw", f"{away} win"]), horizontal=True)
    best = ["home win", "draw", "away win"][int(np.argmax(R["probs"]))]
    st.write(f"**Most likely result:** {best}  |  **Expected goals:** {R['lh']:.2f} - {R['la']:.2f}"
             + (f"  |  **Adjusted for bookmaker odds:** {diag['lh_adj']:.2f} - {diag['la_adj']:.2f}" if (totals_odds) else ""))
    (st.warning if low else st.success)("Low data for one of these teams: use caution." if low else "Data check: OK")
    st.markdown("**Most likely scores**")
    st.dataframe(pd.DataFrame([(s, pct1(p)) for s, p in fm.top_scores(grid)], columns=["Score", "Chance"]),
                 hide_index=True, width="stretch")
    st.markdown("**Other markets**")
    om = fm.other_markets(grid)
    st.dataframe(pd.DataFrame([(k, pct(v)) for k, v in om.items()], columns=["Market", "Chance"]), hide_index=True, width="stretch")
    st.markdown("**Score grid** (home goals down, away goals across)")
    gdf = pd.DataFrame(grid[:7, :7], index=range(7), columns=range(7))
    st.dataframe(gdf.style.format("{:.1%}").background_gradient(cmap="Blues"), width="stretch")
    with st.expander("Add a selection from this match to your slip"):
        pm = st.selectbox("Market", tk.MARKETS, key="pb_market")
        pb_odds = st.number_input("Bookmaker decimal odds", 1.01, 100.0, 2.00, 0.01, key="pb_odds")
        mp_ = tk.market_prob(grid, pm)
        bp_ = tk.book_market_prob(pm, totals_odds, result_odds, pb_odds)
        st.caption(f"Model chance {mp_:.1%}. Bookmaker chance {bp_:.1%}. Fair odds from the model: {1 / mp_:.2f}.")
        if st.button("Add to slip"):
            row = dict(date=pd.Timestamp(as_of), league=league, home=home, away=away, market=pm, odds=pb_odds,
                       model_prob=round(mp_, 4), market_prob=round(bp_, 4))
            st.session_state["slip"] = pd.concat([st.session_state["slip"], pd.DataFrame([row])], ignore_index=True)
            st.success("Added. Open the Tickets tab to build tickets from your slip.")

with tab_goals:
    st.subheader("Over / under, exact total and between")
    rows = []
    for ln in fm.LINES:
        pr = totals_odds.get(ln)
        mk = fm.remove_margin_two(*pr) if pr else None
        o_final = fm.over(grid, ln)
        rows.append({"Line": f"{ln:.1f}", "Model over": pct(fm.over(diag["model_grid"], ln)),
                     "Bookmaker over*": pct(mk), "Final over": pct(o_final), "Final under": pct(1 - o_final)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("*Odds with the bookmaker margin removed. Final = model blended with the odds using the weights above.")
    ex = []
    for k in range(10):
        mod = fm.exact_total(diag["model_grid"], k) if k < 9 else fm.over(diag["model_grid"], 8.5)
        fin = fm.exact_total(grid, k) if k < 9 else fm.over(grid, 8.5)
        ex.append({"Total goals": str(k) if k < 9 else "9 or more", "Model": pct1(mod), "Final": pct1(fin)})
    st.markdown("**Exact total goals**")
    st.dataframe(pd.DataFrame(ex), hide_index=True, width="stretch")
    st.bar_chart(pd.DataFrame({"Final": [fm.exact_total(grid, k) for k in range(9)]}, index=[str(k) for k in range(9)]))
    b1, b2 = st.columns(2)
    lo = b1.number_input("Between: from", 0, 8, 2)
    hi = b2.number_input("and up to", 0, 8, 4)
    if hi < lo:
        st.warning("The second number must not be smaller than the first.")
    else:
        st.write(f"**Chance of {lo} to {hi} total goals:** model {pct1(fm.between(diag['model_grid'], lo, hi))}, "
                 f"final {pct1(fm.between(grid, lo, hi))}")
    if diag["market_total"] is not None:
        st.write(f"Total goals: model {diag['model_total']:.2f}, bookmaker-implied {diag['market_total']:.2f}, used {diag['target_total']:.2f}")
    if result_odds and diag["market_result"]:
        mk = diag["market_result"]; mp = R["model_probs"]
        st.markdown("**Match result**")
        st.dataframe(pd.DataFrame({"": [f"{home} win", "Draw", f"{away} win"],
                                   "Bookmaker*": [pct(x) for x in mk],
                                   "Model": [pct(x) for x in R["model_probs"]],
                                   "Final": [pct(x) for x in R["probs"]]}), hide_index=True, width="stretch")


with tab_form:
    st.subheader("Form & table")
    cols = st.columns(2)
    for col, team, venue in ((cols[0], home, "H"), (cols[1], away, "A")):
        with col:
            ft, fs = ins.team_form(df, team, as_of, 5)
            st.markdown(f"**{team}**")
            st.markdown("Last 5: " + (" ".join(f"`{x}`" for x in fs["string"]) or "-") + f"  ({fs['points']} pts)")
            st.caption(f"Goals {fs['gf']:.0f} for, {fs['ga']:.0f} against in the last {fs['games']}")
            vr = ins.venue_record(df, team, venue, as_of, 6)
            st.caption(f"{'At home' if venue == 'H' else 'Away'} (last {vr['games']}): W{vr['wins']} D{vr['draws']} L{vr['losses']}, goals {vr['gf']:.0f}-{vr['ga']:.0f}")
            if len(ft): st.dataframe(ft, hide_index=True, width="stretch")
    tab_start = ins.season_start(df, kind)
    table = ins.league_table(df, tab_start, as_of)
    st.markdown(f"**League table** (from {tab_start:%Y-%m-%d}; points, goal difference, goals for. Deductions and head-to-head tie-breaks are not applied)")
    if table.empty:
        st.info("No results in the current season yet.")
    else:
        st.dataframe(table.style.apply(lambda r: ["background-color:#FFF2CC" if r["Team"] in (home, away) else "" for _ in r], axis=1),
                     hide_index=True, width="stretch")

with tab_h2h:
    hs, meet = R["h2h"], R["meetings"]
    if hs["n"] == 0:
        st.info("No meetings between these teams in the loaded data.")
    else:
        st.write(f"**{hs['n']} meetings** in the loaded data. {home} won {hs['home_wins']}, drew {hs['draws']}, "
                 f"lost {hs['away_wins']}. Average total goals {hs['avg_total']:.2f}; both teams scored in "
                 f"{pct(hs['btts'])}; over 2.5 goals in {pct(hs['over25'])}.")
        st.caption(f"Head-to-head weight used in the prediction: {R['h2h_weight']:.0%}")
        show = meet.head(10).assign(Date=lambda d: d["date"].dt.strftime("%Y-%m-%d"),
                                    Score=lambda d: d["hg"].astype(int).astype(str) + " - " + d["ag"].astype(int).astype(str))
        st.dataframe(show[["Date", "home", "away", "Score"]].rename(columns={"home": "Home", "away": "Away"}),
                     hide_index=True, width="stretch")

with tab_bt:
    st.write("Replays recent matches in this league using only earlier results, and compares the model "
             "with a baseline that always picks the most common result. Odds are not used here.")
    n = st.slider("Matches to test", 30, 400, 150, 10)
    if st.button("Run backtest"):
        with st.spinner("Testing..."):
            bt, sm = fm.backtest(df, P, n)
        if bt.empty:
            st.warning("Not enough history to run a backtest.")
        else:
            a, b, c = st.columns(3)
            a.metric("Correct result", pct1(sm["accuracy"]), f"baseline {pct1(sm['baseline_accuracy'])}", delta_color="off")
            b.metric("Brier score", f"{sm['brier']:.3f}", f"baseline {sm['base_brier']:.3f}", delta_color="off")
            c.metric("Improvement", pct1(sm["skill"]))
            st.write(f"Matches scored: {sm['matches']}. Average predicted home/draw/away: "
                     f"{pct(sm['avg_pred'][0])}/{pct(sm['avg_pred'][1])}/{pct(sm['avg_pred'][2])}; actual: "
                     f"{pct(sm['actual'][0])}/{pct(sm['actual'][1])}/{pct(sm['actual'][2])}.")
            (st.success if sm["skill"] > 0 else st.warning)(
                f"The model beats the baseline by {sm['skill']:.1%} on Brier score." if sm["skill"] > 0
                else "The model does not beat the baseline yet. Try other settings, or treat predictions as rough guides.")
            cal = fm.calibration(bt)
            st.markdown("**Calibration**: when the model is X% confident, how often is it right?")
            st.dataframe(cal.style.format({"Average confidence": "{:.0%}", "Actually right": "{:.0%}"}, na_rep="-"),
                         hide_index=True, width="stretch")


with tab_bt:
    st.markdown("---")
    st.markdown("**Compare two sets of settings** on the same matches")
    st.caption("A is your current settings above. Pick B, then see which did better. Small differences are usually just noise.")
    preset = st.selectbox("Settings B", ["Faster form (half-life 120 days)", "Steadier (half-life 600 days)", "No head-to-head", "No venue split",
                                          "More caution (12 pseudo-games)", "Custom"], key="b_preset")
    from dataclasses import replace as _rep
    if preset.startswith("Faster"): PB = _rep(P, half_life=120.0)
    elif preset.startswith("Steadier"): PB = _rep(P, half_life=600.0)
    elif preset == "No head-to-head": PB = _rep(P, h2h_w=0.0)
    elif preset == "No venue split": PB = _rep(P, venue_w=0.0)
    elif preset.startswith("More caution"): PB = _rep(P, shrink=12.0)
    else:
        z1, z2 = st.columns(2)
        PB = _rep(P, half_life=z1.slider("B: half-life (days)", 30, 900, int(P.half_life), key="b_hl"), shrink=z2.slider("B: caution", 0.0, 20.0, float(P.shrink), 0.5, key="b_sh"),
                  venue_w=z1.slider("B: venue weight", 0.0, 1.0, float(P.venue_w), 0.05, key="b_vw"), h2h_w=z2.slider("B: head-to-head weight", 0.0, 0.6, float(P.h2h_w), 0.05, key="b_h2"),
                  rho=z1.slider("B: rho", -0.3, 0.1, float(P.rho), 0.01, key="b_rho"))
    nb = st.slider("Matches to test (A and B)", 30, 400, 150, 10, key="b_n")
    if st.button("Compare A and B"):
        with st.spinner("Testing both..."):
            cmp_ = fm.compare_backtests(df, P, PB, nb)
        if not cmp_:
            st.warning("Not enough history to compare.")
        else:
            a_, b_ = cmp_["a"], cmp_["b"]
            st.dataframe(pd.DataFrame({"Measure": ["Correct result", "Brier score (lower is better)", "Log loss (lower is better)", "Improvement over baseline"],
                                       "A (current)": [pct1(a_["accuracy"]), f"{a_['brier']:.4f}", f"{a_['logloss']:.4f}", pct1(a_["skill"])],
                                       "B": [pct1(b_["accuracy"]), f"{b_['brier']:.4f}", f"{b_['logloss']:.4f}", pct1(b_["skill"])]}),
                         hide_index=True, width="stretch")
            msg = {"B is better": "B did better, and the difference is larger than chance would usually explain.",
                   "A is better": "A did better, and the difference is larger than chance would usually explain.",
                   "no clear difference": "No clear difference: any gap is within what luck could produce on this many matches."}[cmp_["verdict"]]
            (st.success if cmp_["verdict"] != "no clear difference" else st.info)(f"{msg} (tested on {cmp_['matches']} matches)")

with tab_bets:
    st.subheader("Paper tickets")
    st.write("Pretend money only. Build tickets with different selection rules from the same slip, then compare which "
             "rule did best and look for patterns.")
    st.caption("Your tickets live in this session only. Download the file after each visit and upload it next time, "
               "because free hosting forgets everything when the app restarts.")
    if STORE is not None and st.session_state.get("store_ok"):
        st.success("Connected to Google Sheets: your tickets save automatically." + (f" Last saved {st.session_state['last_saved']}." if st.session_state.get("last_saved") else ""))
        sb1, sb2 = st.columns(2)
        if sb1.button("Save now"):
            st.session_state["saved_hash"] = None
        if sb2.button("Reload from Google Sheets"):
            try:
                st.session_state["legs"], st.session_state["slip"] = STORE.load_all()
                st.session_state["saved_hash"] = _state_hash(); st.rerun()
            except Exception as e:
                st.error(f"Could not reload: {type(e).__name__}: {e}")
    elif STORE_ERR or st.session_state.get("store_msg"):
        st.error(f"Google Sheets storage is not working. {STORE_ERR or st.session_state.get('store_msg')} Your tickets are kept in this session only: use the CSV download.")
    elif STORE_MISSING and len(STORE_MISSING) < 2:
        hint = (" Put `sheet_id = \"...\"` ABOVE the `[gcp_service_account]` line, otherwise it is read as part of that section." if "sheet_id" in STORE_MISSING else "")
        st.error(f"Storage is half set up. Missing from Secrets: {', '.join(STORE_MISSING)}.{hint} Secrets found: {', '.join(SECRETS_FOUND) or 'none'}.")
    else:
        st.info("Google Sheets storage is not set up, so tickets are kept in this session only. Use the CSV download, or follow the README. "
                f"Secrets found by the app (names only): {', '.join(SECRETS_FOUND) or 'none'}. If you already saved them, use Manage app > Reboot app.")
    up = st.file_uploader("Load saved tickets (CSV)", type="csv", key="legs_up")
    if up is not None and st.session_state.get("legs_up_name") != up.name:
        st.session_state["legs"] = tk.normalise_legs(pd.read_csv(up))
        st.session_state["legs_up_name"] = up.name
    t_slip, t_my, t_cmp, t_pat = st.tabs(["1. Slip", "2. My tickets", "3. Compare rules", "4. Patterns"])

    with t_slip:
        st.write("**Your slip** = the pool of selections you like. Add them from the Prediction tab, or type them here.")
        slip = st.session_state["slip"].copy()
        slip["date"] = pd.to_datetime(slip["date"], errors="coerce")
        slip_ed = st.data_editor(slip, num_rows="dynamic", width="stretch", hide_index=True, key="slip_editor",
                                 column_config={"date": st.column_config.DateColumn("Date"),
                                                "market": st.column_config.SelectboxColumn("Market", options=tk.MARKETS),
                                                "odds": st.column_config.NumberColumn("Odds", min_value=1.01, format="%.2f"),
                                                "model_prob": st.column_config.NumberColumn("Model chance", format="%.3f"),
                                                "market_prob": st.column_config.NumberColumn("Market chance", format="%.3f")})
        st.session_state["slip"] = slip_ed
        st.markdown("**Build tickets with selection rules**")
        st.caption("Each rule builds tickets from the same slip, so you can compare them fairly. "
                   "'Random' is the control: if a clever rule cannot beat random picks, it adds nothing.")
        picks = st.multiselect("Rules to use", tk.METHODS, default=tk.METHODS[:4], key="rules")
        b1, b2, b3 = st.columns(3)
        n_legs = b1.number_input("Selections per ticket", 1, 10, 3, key="n_legs")
        n_tix = b2.number_input("Tickets per rule", 1, 10, 1, key="n_tix")
        stake = b3.number_input("Pretend stake per ticket", 1.0, 10000.0, 10.0, 1.0, key="tix_stake")
        seed = st.number_input("Random seed (keeps 'Random' repeatable)", 0, 99999, 7, key="seed")
        if st.button("Build tickets"):
            cur = st.session_state["slip"].dropna(subset=["odds"])
            if len(cur) < 1:
                st.warning("Add at least one selection to the slip first.")
            else:
                new = []; start = tk.next_ticket_number(st.session_state["legs"])
                for m in picks:
                    out = tk.build_tickets(cur, m, int(n_legs), int(n_tix), float(stake), int(seed), start)
                    if len(out):
                        new.append(out); start = tk.next_ticket_number(pd.concat([st.session_state["legs"], *new]))
                    else:
                        st.warning(f"Not enough different matches in the slip for '{m}'.")
                if new:
                    st.session_state["legs"] = pd.concat([st.session_state["legs"], *new], ignore_index=True)
                    n_new = sum(o["ticket_id"].nunique() for o in new)
                    st.success(f"Built {n_new} ticket(s). See '2. My tickets'.")
        st.markdown("**Or save the whole slip as one ticket of your own**")
        own = st.text_input("Name for this ticket (your rule or idea)", "My own pick", key="own_name")
        if st.button("Save slip as one ticket"):
            cur = st.session_state["slip"].dropna(subset=["odds"])
            if len(cur) == 0:
                st.warning("The slip is empty.")
            else:
                tid = f"T{tk.next_ticket_number(st.session_state['legs']):04d}"
                rows = cur.assign(ticket_id=tid, method=own or "My own pick", stake=float(stake), result="")
                st.session_state["legs"] = pd.concat([st.session_state["legs"], rows[tk.LEG_COLS]], ignore_index=True)
                st.success(f"Saved as {tid}.")
        if st.button("Clear slip"):
            st.session_state["slip"] = pd.DataFrame(columns=tk.SLIP_COLS); st.rerun()

    with t_my:
        legs = tk.normalise_legs(st.session_state["legs"]) if len(st.session_state["legs"]) else st.session_state["legs"]
        if len(legs) == 0:
            st.info("No tickets yet. Build some from the slip.")
        else:
            st.write("**Selections** (set each Result to Win, Loss or Void as matches finish)")
            leg_ed = st.data_editor(legs, num_rows="dynamic", width="stretch", hide_index=True, key="legs_editor",
                                    column_config={"date": st.column_config.DateColumn("Date"),
                                                   "result": st.column_config.SelectboxColumn("Result", options=tk.RESULTS),
                                                   "market": st.column_config.SelectboxColumn("Market", options=tk.MARKETS),
                                                   "odds": st.column_config.NumberColumn("Odds", min_value=1.01, format="%.2f"),
                                                   "model_prob": st.column_config.NumberColumn("Model chance", format="%.3f"),
                                                   "market_prob": st.column_config.NumberColumn("Market chance", format="%.3f")})
            st.session_state["legs"] = leg_ed
            c1, c2 = st.columns(2)
            if c1.button("Settle finished matches automatically"):
                b = tk.normalise_legs(st.session_state["legs"]); done = 0; cache = {}
                for i, r in b.iterrows():
                    if r["result"] or pd.isna(r["date"]) or r["league"] not in fd.LEAGUE_NAMES: continue
                    if r["league"] not in cache:
                        c_, k_ = fd.LEAGUE_NAMES[r["league"]]; cache[r["league"]] = fm.clean(load(c_, k_, demo))
                    d_ = cache[r["league"]]
                    hit = d_[(d_["date"] == pd.Timestamp(r["date"]).normalize()) & (d_["home"] == r["home"]) & (d_["away"] == r["away"])]
                    if len(hit):
                        b.at[i, "result"] = tk.settle_market(r["market"], hit.iloc[0]["hg"], hit.iloc[0]["ag"]); done += 1
                st.session_state["legs"] = b
                if done: st.rerun()
                st.info("No finished matches found to settle (the results site may not have them yet).")
            c2.download_button("Download my tickets (CSV)", st.session_state["legs"].to_csv(index=False), "paper_tickets.csv", "text/csv")
            tix = tk.ticket_table(st.session_state["legs"])
            st.write("**Tickets**")
            show = tix.assign(date=tix["date"].dt.strftime("%Y-%m-%d"))[["ticket_id", "method", "date", "legs", "odds", "stake", "model_prob", "status", "profit"]]
            st.dataframe(show.style.format({"odds": "{:.2f}", "stake": "{:.0f}", "model_prob": "{:.1%}", "profit": "{:+.1f}"}, na_rep="-"),
                         hide_index=True, width="stretch")
            st.caption("A ticket wins only if every selection wins. Void selections drop out. One lost selection settles the ticket as a loss. "
                       "'Model chance' multiplies the legs, so it assumes they are independent.")

    with t_cmp:
        tix = tk.ticket_table(st.session_state["legs"]) if len(st.session_state["legs"]) else pd.DataFrame()
        ms = tk.method_summary(tix) if len(tix) else pd.DataFrame()
        if ms.empty:
            st.info("Settle some tickets (Win or Loss) to compare the rules.")
        else:
            fmt = {"hit rate": "{:.0%}", "average legs": "{:.1f}", "average odds": "{:.2f}", "model chance (avg)": "{:.1%}",
                   "expected wins": "{:.1f}", "staked": "{:.0f}", "profit": "{:+.1f}", "return on stakes": "{:+.1%}",
                   "range low": "{:+.0%}", "range high": "{:+.0%}"}
            st.dataframe(ms.style.format(fmt, na_rep="-"), hide_index=True, width="stretch")
            st.bar_chart(ms.set_index("method")["profit"])
            best = ms.sort_values("return on stakes", ascending=False).iloc[0]
            tot = int(ms["tickets"].sum()); least = int(ms["tickets"].min())
            st.write(f"Best so far: **{best['method']}** ({best['return on stakes']:+.1%} on stakes from {int(best['tickets'])} tickets).")
            (st.info if least < 30 else st.success)(
                "Too few tickets per rule to say which is really better. Results this small are mostly luck. Aim for 30 or more tickets "
                "per rule, and compare 'won' with 'expected wins' as well as profit." if least < 30 else
                "Enough tickets to start comparing. A rule is only convincing if its range (low to high) stays above the Random control.")
            rnd = ms[ms["method"].str.startswith("Random")]
            if len(rnd):
                st.caption(f"Random control: {rnd.iloc[0]['return on stakes']:+.1%} on stakes. A rule is only worth keeping if it clearly beats this.")
            cum = tix[tix["status"].isin(["Win", "Loss"])].sort_values("date").copy()
            cum["running"] = cum.groupby("method")["profit"].cumsum()
            cum["n"] = cum.groupby("method").cumcount() + 1
            st.markdown("**Running profit by rule** (ticket number on the bottom)")
            st.line_chart(cum.pivot_table(index="n", columns="method", values="running"))

    with t_pat:
        tix = tk.ticket_table(st.session_state["legs"]) if len(st.session_state["legs"]) else pd.DataFrame()
        if tix.empty or tk.settled_tickets(tix).empty:
            st.info("Settle some tickets to look for patterns.")
        else:
            st.write("Patterns need many results. With a few dozen tickets, treat anything you see as a clue to test, not a fact.")
            for title, key in (("By number of selections", "legs_band"), ("By ticket odds", "odds_band")):
                t_ = tk.method_summary(tix, key)
                if not t_.empty:
                    st.markdown(f"**{title}**")
                    st.dataframe(t_[[key, "tickets", "won", "hit rate", "expected wins", "profit", "return on stakes"]].style.format(
                        {"hit rate": "{:.0%}", "expected wins": "{:.1f}", "profit": "{:+.1f}", "return on stakes": "{:+.1%}"}, na_rep="-"),
                        hide_index=True, width="stretch")
            st.markdown("**Single selections** (every settled selection, whichever ticket it was in)")
            for title, key in (("By market type", "market_type"), ("By league", "league"), ("By selection odds", "odds_band")):
                lp = tk.leg_patterns(st.session_state["legs"], key)
                if not lp.empty:
                    st.markdown(f"*{title}*")
                    st.dataframe(lp.style.format({"hit rate": "{:.0%}", "model chance (avg)": "{:.0%}", "market chance (avg)": "{:.0%}",
                                                  "average odds": "{:.2f}", "return if backed as singles": "{:+.1%}"}, na_rep="-"),
                                 hide_index=True, width="stretch")
            st.caption("Look for where the hit rate is clearly above the model's own chance, or where the return is positive across many selections. "
                       "Selections are more reliable than tickets for this, because there are far more of them.")

with tab_about:
    st.markdown("""
**How it works.** Recent results count more than old ones. Each team gets attack and defence strengths
compared with the league average, mixing all games with home/away form, and small samples are pulled
toward average. Expected goals feed a Poisson score grid with a Dixon-Coles adjustment for low scores.
Past meetings adjust it slightly, and optional bookmaker odds are blended in. Every market comes from the final score grid.

**Limits.** Injuries, suspensions and rest days are not included. Even strong models get the result
right only about half the time, so judge by the Backtest tab, not by single matches. Data comes from
football-data.co.uk (22 leagues in 11 countries plus 16 other countries); some leagues have gaps.

**Not betting advice.** Bookmaker availability and legality depend on where you live.
""")


# ------------------------------------------------------------ auto-save to Google Sheets
if STORE is not None and st.session_state.get("store_ok"):
    _now = _state_hash()
    if _now != st.session_state.get("saved_hash"):
        try:
            STORE.save_all(st.session_state["legs"], st.session_state["slip"])
            st.session_state["saved_hash"] = _now
            st.session_state["last_saved"] = dt.datetime.now().strftime("%H:%M:%S")
        except Exception as e:
            st.warning(f"Could not save to Google Sheets: {type(e).__name__}: {e}")
