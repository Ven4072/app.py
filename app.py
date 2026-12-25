"""Football Predictor: a phone-friendly web app (run with: streamlit run app.py)."""
import datetime as dt
import os

import numpy as np
import pandas as pd
import streamlit as st

import data as fd
import model as fm
import tracker as tk

st.set_page_config(page_title="Football Predictor", page_icon="⚽", layout="centered")

pct = lambda x: "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.0%}"
pct1 = lambda x: "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.1%}"


@st.cache_data(ttl=6 * 3600, show_spinner="Downloading results...")
def load(code: str, kind: str, demo: bool) -> pd.DataFrame:
    return fd.demo_data() if demo else fd.fetch_league(code, kind)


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

tab_pred, tab_goals, tab_h2h, tab_bt, tab_bets, tab_about = st.tabs(["Prediction", "Goals & odds", "Head-to-head", "Backtest", "Paper bets", "About"])
if "bets" not in st.session_state:
    st.session_state["bets"] = pd.DataFrame(columns=tk.COLS)

# ------------------------------------------------------------ odds input (goals tab)
with tab_goals:
    st.subheader("Bookmaker odds (optional)")
    st.caption("Type decimal odds from your bookmaker, for example 1.85. Enter BOTH over and under for a line, "
               "and leave lines blank if they are not offered. Odds are used only in this session and are not saved.")
    lines_df = pd.DataFrame({"Line": fm.LINES, "Over odds": [None] * 9, "Under odds": [None] * 9})
    edited = st.data_editor(lines_df, hide_index=True, use_container_width=True, disabled=["Line"], key="lines",
                            column_config={"Line": st.column_config.NumberColumn(format="%.1f"),
                                           "Over odds": st.column_config.NumberColumn(min_value=1.01, format="%.2f"),
                                           "Under odds": st.column_config.NumberColumn(min_value=1.01, format="%.2f")})
    res_df = pd.DataFrame({"Home": [None], "Draw": [None], "Away": [None]})
    res_ed = st.data_editor(res_df, hide_index=True, use_container_width=True, key="result",
                            column_config={c: st.column_config.NumberColumn(min_value=1.01, format="%.2f") for c in res_df.columns})

nz = lambda v: None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)
totals_odds = {float(ln): (nz(o), nz(u)) for ln, o, u in zip(edited["Line"], edited["Over odds"], edited["Under odds"])
               if nz(o) is not None and nz(u) is not None}
ro = [nz(res_ed.iloc[0][c]) for c in ("Home", "Draw", "Away")]
result_odds = tuple(ro) if all(x is not None for x in ro) else None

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
                 hide_index=True, use_container_width=True)
    st.markdown("**Other markets**")
    om = fm.other_markets(grid)
    st.dataframe(pd.DataFrame([(k, pct(v)) for k, v in om.items()], columns=["Market", "Chance"]), hide_index=True, use_container_width=True)
    st.markdown("**Score grid** (home goals down, away goals across)")
    gdf = pd.DataFrame(grid[:7, :7], index=range(7), columns=range(7))
    st.dataframe(gdf.style.format("{:.1%}").background_gradient(cmap="Blues"), use_container_width=True)
    with st.expander("Log a PAPER bet on this match (pretend money)"):
        pm = st.selectbox("Market", tk.MARKETS, key="pb_market")
        q1, q2 = st.columns(2)
        pb_odds = q1.number_input("Bookmaker decimal odds", 1.01, 100.0, 2.00, 0.01, key="pb_odds")
        pb_stake = q2.number_input("Pretend stake", 1.0, 10000.0, 10.0, 1.0, key="pb_stake")
        mp_ = tk.market_prob(grid, pm)
        bp_ = tk.book_market_prob(pm, totals_odds, result_odds, pb_odds)
        st.caption(f"Model chance {mp_:.1%}. Bookmaker chance {bp_:.1%}. Fair odds from the model: {1 / mp_:.2f}.")
        if st.button("Add paper bet"):
            row = dict(date=pd.Timestamp(as_of), league=league, home=home, away=away, market=pm, odds=pb_odds,
                       stake=pb_stake, model_prob=round(mp_, 4), market_prob=round(bp_, 4), result="")
            st.session_state["bets"] = pd.concat([st.session_state["bets"], pd.DataFrame([row])], ignore_index=True)
            st.success("Added. See the Paper bets tab.")

with tab_goals:
    st.subheader("Over / under, exact total and between")
    rows = []
    for ln in fm.LINES:
        pr = totals_odds.get(ln)
        mk = fm.remove_margin_two(*pr) if pr else None
        o_final = fm.over(grid, ln)
        rows.append({"Line": f"{ln:.1f}", "Model over": pct(fm.over(diag["model_grid"], ln)),
                     "Bookmaker over*": pct(mk), "Final over": pct(o_final), "Final under": pct(1 - o_final)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("*Odds with the bookmaker margin removed. Final = model blended with the odds using the weights above.")
    ex = []
    for k in range(10):
        mod = fm.exact_total(diag["model_grid"], k) if k < 9 else fm.over(diag["model_grid"], 8.5)
        fin = fm.exact_total(grid, k) if k < 9 else fm.over(grid, 8.5)
        ex.append({"Total goals": str(k) if k < 9 else "9 or more", "Model": pct1(mod), "Final": pct1(fin)})
    st.markdown("**Exact total goals**")
    st.dataframe(pd.DataFrame(ex), hide_index=True, use_container_width=True)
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
                                   "Final": [pct(x) for x in R["probs"]]}), hide_index=True, use_container_width=True)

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
                     hide_index=True, use_container_width=True)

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
                         hide_index=True, use_container_width=True)

with tab_bets:
    st.subheader("Paper bets")
    st.write("Track pretend bets to find out whether the model really beats the bookmaker. Use pretend money only.")
    st.caption("Your bets live in this session only. Download the file after each visit and upload it next time, "
               "because free hosting forgets everything when the app restarts.")
    up = st.file_uploader("Load saved bets (CSV)", type="csv", key="bets_up")
    if up is not None and st.session_state.get("bets_up_name") != up.name:
        loaded = pd.read_csv(up)
        loaded["date"] = pd.to_datetime(loaded["date"], errors="coerce")
        st.session_state["bets"] = loaded.reindex(columns=tk.COLS)
        st.session_state["bets_up_name"] = up.name
    bets = st.session_state["bets"].copy()
    bets["date"] = pd.to_datetime(bets["date"], errors="coerce")
    edited_bets = st.data_editor(
        bets, num_rows="dynamic", use_container_width=True, hide_index=True, key="bets_editor",
        column_config={"date": st.column_config.DateColumn("Date"),
                       "result": st.column_config.SelectboxColumn("Result", options=tk.RESULTS),
                       "odds": st.column_config.NumberColumn("Odds", min_value=1.01, format="%.2f"),
                       "stake": st.column_config.NumberColumn("Stake", min_value=0.0),
                       "model_prob": st.column_config.NumberColumn("Model chance", format="%.3f"),
                       "market_prob": st.column_config.NumberColumn("Market chance", format="%.3f")})
    st.session_state["bets"] = edited_bets
    cA, cB = st.columns(2)
    if cA.button("Settle finished matches automatically"):
        b = st.session_state["bets"].copy(); done = 0
        for i, r in b.iterrows():
            if str(r.get("result") or "") or pd.isna(r.get("date")) or r.get("league") not in fd.LEAGUE_NAMES:
                continue
            c_, k_ = fd.LEAGUE_NAMES[r["league"]]
            d_ = fm.clean(load(c_, k_, demo))
            hit = d_[(d_["date"] == pd.Timestamp(r["date"]).normalize()) & (d_["home"] == r["home"]) & (d_["away"] == r["away"])]
            if len(hit):
                b.at[i, "result"] = tk.settle_market(r["market"], hit.iloc[0]["hg"], hit.iloc[0]["ag"]); done += 1
        st.session_state["bets"] = b
        st.rerun() if done else st.info("No finished matches found to settle (the results site may not have them yet).")
    cB.download_button("Download my bets (CSV)", st.session_state["bets"].to_csv(index=False), "paper_bets.csv", "text/csv")
    sm_ = tk.summary(st.session_state["bets"])
    if sm_ is None:
        st.info("Settle some bets (Result = Win or Loss) to see how you are doing.")
    else:
        x1, x2, x3 = st.columns(3)
        x1.metric("Settled bets", sm_["n"]); x2.metric("Profit (pretend)", f"{sm_['profit']:+.1f}"); x3.metric("Return on stakes", f"{sm_['roi']:+.1%}")
        st.write(f"Won {sm_['wins']} of {sm_['n']} ({pct1(sm_['strike'])}). Model said {pct1(sm_['avg_model'])} on average; "
                 f"the bookmaker said {pct1(sm_['avg_market'])}. Brier score (lower is better): model {sm_['model_brier']:.3f}, "
                 f"bookmaker {sm_['market_brier']:.3f}. The model expected a profit of {sm_['expected_profit']:+.1f}.")
        if sm_["n"] > 1:
            st.write(f"Likely range for the true return per unit staked: {sm_['range_low']:+.0%} to {sm_['range_high']:+.0%}.")
        (st.success if sm_["n"] >= 100 and sm_["range_low"] > 0 else st.info)(sm_["verdict"])
        eb = tk.enrich(st.session_state["bets"]); eb = eb[eb["running"].notna()]
        if len(eb): st.line_chart(eb["running"].reset_index(drop=True))
        st.caption("These are only the bets you chose to log, so results can look better or worse than the model overall.")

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
