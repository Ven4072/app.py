"""Paper-bet tracker: log pretend bets, settle them, and test whether the model beats the market."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

import model as fm

MARKETS = (["Home win", "Draw", "Away win"]
           + [f"Over {l:.1f}" for l in fm.LINES] + [f"Under {l:.1f}" for l in fm.LINES]
           + ["BTTS yes", "BTTS no", "Home or draw (1X)", "Draw or away (X2)", "Home or away (12)"])
COLS = ["date", "league", "home", "away", "market", "odds", "stake", "model_prob", "market_prob", "result"]
RESULTS = ["", "Win", "Loss", "Void"]


def market_prob(grid: np.ndarray, market: str) -> float:
    """Model chance of a market, from a score grid (rows = home goals, columns = away goals)."""
    I, J = fm._I, fm._J
    if market == "Home win": return float(grid[I > J].sum())
    if market == "Draw": return float(grid[I == J].sum())
    if market == "Away win": return float(grid[I < J].sum())
    if market.startswith("Over "): return fm.over(grid, float(market[5:]))
    if market.startswith("Under "): return 1 - fm.over(grid, float(market[6:]))
    if market == "BTTS yes": return float(grid[(I > 0) & (J > 0)].sum())
    if market == "BTTS no": return 1 - float(grid[(I > 0) & (J > 0)].sum())
    if market.startswith("Home or draw"): return float(grid[I >= J].sum())
    if market.startswith("Draw or away"): return float(grid[I <= J].sum())
    if market.startswith("Home or away"): return float(grid[I != J].sum())
    raise ValueError(f"Unknown market: {market}")


def settle_market(market: str, hg: float, ag: float) -> str:
    """Win or Loss for a market given the final score."""
    t = hg + ag
    ok = {"Home win": hg > ag, "Draw": hg == ag, "Away win": hg < ag, "BTTS yes": hg > 0 and ag > 0,
          "BTTS no": not (hg > 0 and ag > 0)}.get(market)
    if ok is None:
        if market.startswith("Over "): ok = t > float(market[5:])
        elif market.startswith("Under "): ok = t < float(market[6:])
        elif market.startswith("Home or draw"): ok = hg >= ag
        elif market.startswith("Draw or away"): ok = hg <= ag
        elif market.startswith("Home or away"): ok = hg != ag
        else: raise ValueError(f"Unknown market: {market}")
    return "Win" if ok else "Loss"


def book_market_prob(market: str, totals_odds=None, result_odds=None, odds=None):
    """Bookmaker chance for a market with the margin removed when both sides are known, else 1/odds."""
    if result_odds and market in ("Home win", "Draw", "Away win"):
        mk = fm.remove_margin_three(*result_odds)
        if mk: return mk[("Home win", "Draw", "Away win").index(market)]
    if totals_odds and market.startswith(("Over ", "Under ")):
        line = float(market.split()[1])
        pair = totals_odds.get(line)
        if pair:
            p = fm.remove_margin_two(*pair)
            if p is not None: return p if market.startswith("Over") else 1 - p
    return 1 / odds if odds and odds > 1 else np.nan


def enrich(bets: pd.DataFrame) -> pd.DataFrame:
    b = bets.copy()
    for c in COLS:
        if c not in b.columns: b[c] = np.nan if c in ("odds", "stake", "model_prob", "market_prob") else ""
    for c in ("odds", "stake", "model_prob", "market_prob"): b[c] = pd.to_numeric(b[c], errors="coerce")
    r = b["result"].fillna("")
    b["profit"] = np.where(r == "Win", b["stake"] * (b["odds"] - 1), np.where(r == "Loss", -b["stake"], np.where(r == "Void", 0.0, np.nan)))
    b["win"] = np.where(r == "Win", 1.0, np.where(r == "Loss", 0.0, np.nan))
    b["running"] = pd.Series(b["profit"]).fillna(0).cumsum().where(b["profit"].notna())
    return b


def summary(bets: pd.DataFrame) -> dict | None:
    b = enrich(bets)
    s = b[b["win"].notna() & b["odds"].notna() & b["stake"].notna() & (b["stake"] > 0)]
    n = len(s)
    if n == 0: return None
    staked = s["stake"].sum(); profit = s["profit"].sum()
    ret = s["profit"] / s["stake"]
    mean_ret = float(ret.mean())
    sd = float(ret.std(ddof=1)) if n > 1 else float("nan")
    se = sd / math.sqrt(n) if n > 1 else float("nan")
    lo, hi = mean_ret - 1.96 * se, mean_ret + 1.96 * se
    mb = float(((s["model_prob"] - s["win"]) ** 2).mean())
    kb = float(((s["market_prob"] - s["win"]) ** 2).mean())
    if n < 100: verdict = f"Too few bets to tell ({n} so far, aim for 100 or more). Results this small are mostly luck."
    elif lo > 0: verdict = "Profit looks real so far, but keep testing: this assumes you picked bets the same way every time."
    elif hi < 0: verdict = "Losing so far, and not just by bad luck. Do not bet real money on this."
    else: verdict = "Cannot tell luck from skill yet. Keep tracking."
    return dict(n=n, wins=int(s["win"].sum()), strike=float(s["win"].mean()), staked=float(staked), profit=float(profit),
                roi=float(profit / staked), mean_return=mean_ret, range_low=lo, range_high=hi,
                avg_model=float(s["model_prob"].mean()), avg_market=float(s["market_prob"].mean()),
                model_brier=mb, market_brier=kb,
                expected_profit=float((s["stake"] * (s["model_prob"] * s["odds"] - 1)).sum()), verdict=verdict)


# =====================================================================  TICKETS (multi-leg bets)
LEG_COLS = ["ticket_id", "method", "stake", "date", "league", "home", "away", "market", "odds", "model_prob", "market_prob", "result"]
SLIP_COLS = ["date", "league", "home", "away", "market", "odds", "model_prob", "market_prob"]
METHODS = ["Safest legs", "Biggest model-vs-market gap", "Highest odds", "Random (control)", "Singles (one bet per leg)"]


def market_type(m: str) -> str:
    if m in ("Home win", "Draw", "Away win"): return "Match result"
    if m.startswith("Over "): return "Over goals"
    if m.startswith("Under "): return "Under goals"
    if m.startswith("BTTS"): return "Both teams score"
    return "Double chance"


def odds_band(o) -> str:
    if pd.isna(o): return "unknown"
    return "under 1.50" if o < 1.5 else "1.50 to 1.99" if o < 2 else "2.00 to 2.99" if o < 3 else "3.00 or more"


def normalise_legs(df: pd.DataFrame) -> pd.DataFrame:
    """Accept new ticket files and old single-bet files (each row becomes its own ticket)."""
    d = df.copy()
    if "ticket_id" not in d.columns or d["ticket_id"].isna().all():
        d["ticket_id"] = [f"T{i + 1:04d}" for i in range(len(d))]
        if "method" not in d.columns: d["method"] = "Single"
    for c in LEG_COLS:
        if c not in d.columns: d[c] = np.nan if c in ("stake", "odds", "model_prob", "market_prob") else ""
    for c in ("stake", "odds", "model_prob", "market_prob"): d[c] = pd.to_numeric(d[c], errors="coerce")
    d["result"] = d["result"].fillna("").astype(str)
    d["method"] = d["method"].fillna("").astype(str).replace("", "My own pick")
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    return d[LEG_COLS].reset_index(drop=True)


def _prod(s: pd.Series) -> float:
    return float(np.prod(s.values)) if len(s) and not s.isna().any() else float("nan")


def ticket_table(legs: pd.DataFrame) -> pd.DataFrame:
    """One row per ticket. Loss as soon as any leg loses; void legs drop out (odds 1); pending until all legs settle."""
    d = normalise_legs(legs)
    rows = []
    for tid, g in d.groupby("ticket_id", sort=False):
        r = g["result"]
        live = g[r != "Void"]
        if (r == "Loss").any(): status = "Loss"
        elif (~r.isin(["Win", "Loss", "Void"])).any(): status = "Pending"
        elif len(live) == 0: status = "Void"
        else: status = "Win"
        stake = g["stake"].iloc[0]
        odds = _prod(live["odds"]) if len(live) else 1.0
        profit = (stake * (odds - 1) if status == "Win" else -stake if status == "Loss" else 0.0 if status == "Void" else np.nan)
        rows.append(dict(ticket_id=tid, method=g["method"].iloc[0], stake=stake, legs=len(live) if status != "Pending" else len(g),
                         odds=odds, model_prob=_prod(live["model_prob"]) if len(live) else 1.0,
                         market_prob=_prod(live["market_prob"]) if len(live) else 1.0, status=status, profit=profit,
                         date=g["date"].min(), win=1.0 if status == "Win" else 0.0 if status == "Loss" else np.nan))
    return pd.DataFrame(rows, columns=["ticket_id", "method", "stake", "legs", "odds", "model_prob", "market_prob", "status", "profit", "date", "win"])


def _group_summary(s: pd.DataFrame, key: str) -> pd.DataFrame:
    rows = []
    for k, g in s.groupby(key, sort=True):
        n = len(g); ret = g["profit"] / g["stake"]
        sd = ret.std(ddof=1) if n > 1 else float("nan"); se = sd / math.sqrt(n) if n > 1 else float("nan")
        rows.append({key: k, "tickets": n, "won": int(g["win"].sum()), "hit rate": g["win"].mean(),
                     "average legs": g["legs"].mean(), "average odds": g["odds"].mean(),
                     "model chance (avg)": g["model_prob"].mean(), "expected wins": g["model_prob"].sum(),
                     "staked": g["stake"].sum(), "profit": g["profit"].sum(), "return on stakes": g["profit"].sum() / g["stake"].sum(),
                     "range low": ret.mean() - 1.96 * se, "range high": ret.mean() + 1.96 * se})
    return pd.DataFrame(rows)


def settled_tickets(tickets: pd.DataFrame) -> pd.DataFrame:
    return tickets[tickets["status"].isin(["Win", "Loss"]) & tickets["stake"].gt(0) & tickets["odds"].notna()].copy()


def method_summary(tickets: pd.DataFrame, key: str = "method") -> pd.DataFrame:
    s = settled_tickets(tickets)
    if s.empty: return pd.DataFrame()
    if key == "legs_band":
        s["legs_band"] = s["legs"].map(lambda n: "1 (single)" if n == 1 else "2 (double)" if n == 2 else "3 (treble)" if n == 3 else "4 to 5" if n <= 5 else "6 or more")
    if key == "odds_band": s["odds_band"] = s["odds"].map(odds_band)
    return _group_summary(s, key)


def leg_patterns(legs: pd.DataFrame, key: str) -> pd.DataFrame:
    """Per-leg hit rate vs the model's chance, grouped by market type, league or odds band. Uses legs of settled tickets and singles."""
    d = normalise_legs(legs)
    d = d[d["result"].isin(["Win", "Loss"])].copy()
    if d.empty: return pd.DataFrame()
    d["market_type"] = d["market"].map(market_type); d["odds_band"] = d["odds"].map(odds_band)
    d["win"] = (d["result"] == "Win").astype(float)
    d["unit_return"] = np.where(d["win"] == 1, d["odds"] - 1, -1.0)
    out = d.groupby(key).agg(legs=("win", "size"), hit_rate=("win", "mean"), model_chance=("model_prob", "mean"),
                             market_chance=("market_prob", "mean"), avg_odds=("odds", "mean"), single_bet_return=("unit_return", "mean")).reset_index()
    return out.rename(columns={"hit_rate": "hit rate", "model_chance": "model chance (avg)", "market_chance": "market chance (avg)",
                               "avg_odds": "average odds", "single_bet_return": "return if backed as singles"})


def _chunks(order: pd.DataFrame, n: int, k: int) -> list[list[int]]:
    """Fill k tickets of n legs each from an ordered list, never putting two legs from one match in a ticket."""
    tickets: list[list[int]] = []; cur: list[int] = []; keys: set = set(); used: set = set()
    while len(tickets) < k:
        progressed = False
        for idx, r in order.iterrows():
            if idx in used: continue
            mk = (r["date"], r["home"], r["away"])
            if mk in keys: continue
            cur.append(idx); keys.add(mk); used.add(idx); progressed = True
            if len(cur) == n:
                tickets.append(cur); cur = []; keys = set()
                break
        if not progressed: break
    return tickets


def build_tickets(slip: pd.DataFrame, method: str, n: int, k: int, stake: float, seed: int | None = None, start: int = 1) -> pd.DataFrame:
    """Create ticket legs from a pool of candidate legs using a stated selection rule."""
    s = slip.copy().reset_index(drop=True)
    s = s[s["odds"].notna()]
    if s.empty: return pd.DataFrame(columns=LEG_COLS)
    if method.startswith("Singles"):
        groups = [[i] for i in s.index]
    else:
        if method == "Safest legs": order = s.sort_values("model_prob", ascending=False)
        elif method.startswith("Biggest"): order = s.assign(g=s["model_prob"] - s["market_prob"]).sort_values("g", ascending=False)
        elif method == "Highest odds": order = s.sort_values("odds", ascending=False)
        elif method.startswith("Random"): order = s.sample(frac=1, random_state=seed)
        else: raise ValueError(f"Unknown method: {method}")
        groups = _chunks(order, max(1, n), max(1, k))
        if method.startswith("Random"):  # fresh shuffle per ticket so tickets differ
            rng = np.random.default_rng(seed); groups = []
            for _ in range(max(1, k)):
                got = _chunks(s.sample(frac=1, random_state=int(rng.integers(1e9))), max(1, n), 1)
                if got: groups.append(got[0])
    rows = []
    for gi, idxs in enumerate(groups):
        tid = f"T{start + gi:04d}"
        for i in idxs:
            r = s.loc[i]
            rows.append(dict(ticket_id=tid, method=method, stake=stake, date=r["date"], league=r["league"], home=r["home"],
                             away=r["away"], market=r["market"], odds=r["odds"], model_prob=r["model_prob"],
                             market_prob=r["market_prob"], result=""))
    return pd.DataFrame(rows, columns=LEG_COLS)


def next_ticket_number(legs: pd.DataFrame) -> int:
    if legs is None or legs.empty or "ticket_id" not in legs.columns: return 1
    nums = pd.to_numeric(legs["ticket_id"].astype(str).str.extract(r"(\d+)")[0], errors="coerce").dropna()
    return int(nums.max()) + 1 if len(nums) else 1


def normalise_slip(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    for c in SLIP_COLS:
        if c not in d.columns: d[c] = np.nan if c in ("odds", "model_prob", "market_prob") else ""
    for c in ("odds", "model_prob", "market_prob"): d[c] = pd.to_numeric(d[c], errors="coerce")
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    return d[SLIP_COLS].reset_index(drop=True)
