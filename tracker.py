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
