"""Football match prediction model.

Recency-weighted attack/defence strengths, a Poisson score grid with the
Dixon-Coles low-score adjustment, a head-to-head blend, and an optional blend
with bookmaker odds. This mirrors the Excel workbook (football_predictor_v6).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

MAXG = 8  # score grid covers 0..8 goals per side
LINES = [0.5 + i for i in range(9)]  # total-goals lines 0.5 .. 8.5


@dataclass(frozen=True)
class Params:
    half_life: float = 300.0   # days until a result counts half as much
    lookback: float = 1000.0   # ignore results older than this many days
    shrink: float = 6.0        # pseudo-games pulling small samples to average
    venue_w: float = 0.35      # weight on home/away form vs all games
    h2h_w: float = 0.15        # largest head-to-head weight
    h2h_full_n: int = 10       # meetings needed for that full weight
    rho: float = -0.10         # Dixon-Coles low-score adjustment
    mkt_w: float = 0.5         # weight on bookmaker total goals
    mkt_w1: float = 0.5        # weight on bookmaker home/draw/away odds
    min_history: int = 30      # backtest: results needed before a match


# ---------------------------------------------------------------- data shape
def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Expect columns date, home, away, hg, ag. Returns a sorted copy."""
    out = df[["date", "home", "away", "hg", "ag"]].copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.dropna()
    out["hg"] = out["hg"].astype(float)
    out["ag"] = out["ag"].astype(float)
    return out.sort_values("date").reset_index(drop=True)


# ---------------------------------------------------------------- strengths
def _weights(df: pd.DataFrame, as_of, p: Params) -> pd.DataFrame:
    as_of = pd.Timestamp(as_of)
    age = (as_of - df["date"]).dt.days
    use = df[(df["date"] < as_of) & (age <= p.lookback)].copy()
    use["w"] = 0.5 ** ((as_of - use["date"]).dt.days / p.half_life)
    return use


def _team_sums(use: pd.DataFrame, team: str, side: str) -> dict:
    ih, ia = use["home"] == team, use["away"] == team
    w = use["w"]
    g_all = w[ih | ia].sum()
    s_all = (w * np.where(ih, use["hg"], 0)).sum() + (w * np.where(ia, use["ag"], 0)).sum()
    c_all = (w * np.where(ih, use["ag"], 0)).sum() + (w * np.where(ia, use["hg"], 0)).sum()
    if side == "H":
        g_v, s_v, c_v = w[ih].sum(), (w[ih] * use["hg"][ih]).sum(), (w[ih] * use["ag"][ih]).sum()
    else:
        g_v, s_v, c_v = w[ia].sum(), (w[ia] * use["ag"][ia]).sum(), (w[ia] * use["hg"][ia]).sum()
    return dict(G=g_all, S=s_all, C=c_all, Gv=g_v, Sv=s_v, Cv=c_v)


def _ratio(num, den, default=1.0):
    return num / den if den else default


def strengths(df: pd.DataFrame, as_of, home: str, away: str, p: Params) -> dict:
    use = _weights(df, as_of, p)
    sw = use["w"].sum()
    if sw == 0:
        raise ValueError("No earlier results in the look-back window.")
    mu_h = (use["w"] * use["hg"]).sum() / sw
    mu_a = (use["w"] * use["ag"]).sum() / sw
    mb = (mu_h + mu_a) / 2
    h = _team_sums(use, home, "H")
    a = _team_sums(use, away, "A")

    def mix(all_num, g_all, v_num, g_v, mv):
        k, v = p.shrink, p.venue_w
        part_all = _ratio(all_num + k * mb, g_all + k) / mb
        part_ven = _ratio(v_num + k * mv, g_v + k) / mv
        return (1 - v) * part_all + v * part_ven

    att_h = mix(h["S"], h["G"], h["Sv"], h["Gv"], mu_h)
    def_h = mix(h["C"], h["G"], h["Cv"], h["Gv"], mu_a)
    att_a = mix(a["S"], a["G"], a["Sv"], a["Gv"], mu_a)
    def_a = mix(a["C"], a["G"], a["Cv"], a["Gv"], mu_h)
    return dict(mu_h=mu_h, mu_a=mu_a, att_h=att_h, def_h=def_h, att_a=att_a, def_a=def_a,
                home_games=h["Gv"], away_games=a["Gv"],
                xg_h=mu_h * att_h * def_a, xg_a=mu_a * att_a * def_h)


# ---------------------------------------------------------------- head to head
def head_to_head(df: pd.DataFrame, as_of, home: str, away: str) -> pd.DataFrame:
    as_of = pd.Timestamp(as_of)
    m = ((df["home"] == home) & (df["away"] == away)) | ((df["home"] == away) & (df["away"] == home))
    return df[m & (df["date"] < as_of)].sort_values("date", ascending=False)


def h2h_summary(meet: pd.DataFrame, home: str) -> dict:
    n = len(meet)
    if n == 0:
        return dict(n=0, home_goals=0.0, away_goals=0.0, home_wins=0, draws=0, away_wins=0,
                    avg_total=None, btts=None, over25=None)
    hg = np.where(meet["home"] == home, meet["hg"], meet["ag"])
    ag = np.where(meet["home"] == home, meet["ag"], meet["hg"])
    return dict(n=n, home_goals=hg.mean(), away_goals=ag.mean(),
                home_wins=int((hg > ag).sum()), draws=int((hg == ag).sum()), away_wins=int((hg < ag).sum()),
                avg_total=float((hg + ag).mean()), btts=float(((hg > 0) & (ag > 0)).mean()),
                over25=float(((hg + ag) > 2).mean()))


# ---------------------------------------------------------------- score grid
def poisson_pmf(lam: float, n: int = MAXG) -> np.ndarray:
    k = np.arange(n + 1)
    lam = max(lam, 1e-9)
    return np.exp(-lam + k * math.log(lam) - np.array([math.lgamma(i + 1) for i in k]))


def poisson_cdf(lam: float, k: int) -> float:
    return float(sum(math.exp(-lam) * lam ** i / math.factorial(i) for i in range(k + 1)))


def dc_grid(lh: float, la: float, rho: float) -> np.ndarray:
    """Normalised (MAXG+1)x(MAXG+1) grid, rows = home goals, columns = away goals."""
    g = np.outer(poisson_pmf(lh), poisson_pmf(la))
    g[0, 0] *= 1 - lh * la * rho
    g[0, 1] *= 1 + lh * rho
    g[1, 0] *= 1 + la * rho
    g[1, 1] *= 1 - rho
    return g / g.sum()


_I, _J = np.meshgrid(np.arange(MAXG + 1), np.arange(MAXG + 1), indexing="ij")
_TOT = _I + _J


def result_probs(grid: np.ndarray) -> tuple[float, float, float]:
    return float(grid[_I > _J].sum()), float(grid[_I == _J].sum()), float(grid[_I < _J].sum())


def over(grid: np.ndarray, line: float) -> float:
    return float(grid[_TOT > line].sum())


def exact_total(grid: np.ndarray, k: int) -> float:
    return float(grid[_TOT == k].sum())


def between(grid: np.ndarray, lo: int, hi: int) -> float:
    return float(grid[(_TOT >= lo) & (_TOT <= hi)].sum())


def other_markets(grid: np.ndarray) -> dict:
    btts = float(grid[(_I > 0) & (_J > 0)].sum())
    o25 = _TOT > 2
    return {
        "Both teams score: yes": btts,
        "Both teams score: no": 1 - btts,
        "Home or draw (1X)": float(grid[_I >= _J].sum()),
        "Draw or away (X2)": float(grid[_I <= _J].sum()),
        "Home or away (12)": float(grid[_I != _J].sum()),
        "Home win or over 2.5": float(grid[(_I > _J) | o25].sum()),
        "Draw or over 2.5": float(grid[(_I == _J) | o25].sum()),
        "Away win or over 2.5": float(grid[(_I < _J) | o25].sum()),
    }


def top_scores(grid: np.ndarray, n: int = 3) -> list[tuple[str, float]]:
    idx = np.dstack(np.unravel_index(np.argsort(-grid, axis=None), grid.shape))[0][:n]
    return [(f"{i} - {j}", float(grid[i, j])) for i, j in idx]


# ---------------------------------------------------------------- bookmaker odds
def remove_margin_two(over_odds: float, under_odds: float) -> float | None:
    """Over probability with the bookmaker margin removed."""
    if over_odds and under_odds and over_odds > 1 and under_odds > 1:
        a, b = 1 / over_odds, 1 / under_odds
        return a / (a + b)
    return None


def remove_margin_three(h: float, d: float, a: float):
    if all(x and x > 1 for x in (h, d, a)):
        inv = [1 / h, 1 / d, 1 / a]
        s = sum(inv)
        return tuple(x / s for x in inv)
    return None


def implied_total(p_over: float, line: float) -> float | None:
    """Total goals T such that P(Poisson(T) > line) equals p_over."""
    k = int(line)
    f = lambda t: 1 - poisson_cdf(t, k) - p_over
    lo, hi = 0.05, 8.0
    if f(lo) > 0 or f(hi) < 0:
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def market_total(totals_odds: dict | None) -> float | None:
    """Average implied total goals over lines 0.5 .. 5.5 that have both odds."""
    if not totals_odds:
        return None
    ts = []
    for line, pair in totals_odds.items():
        if line > 5.5 or not pair:
            continue
        p = remove_margin_two(*pair)
        if p is not None:
            t = implied_total(p, line)
            if t is not None:
                ts.append(t)
    return float(np.mean(ts)) if ts else None


def apply_market(lh, la, p: Params, totals_odds=None, result_odds=None):
    """Blend the model with bookmaker odds. Returns (final grid, diagnostics)."""
    model_grid = dc_grid(lh, la, p.rho)
    t0 = lh + la
    tm = market_total(totals_odds)
    target = (1 - p.mkt_w) * t0 + p.mkt_w * tm if tm is not None else t0
    f = target / t0 if t0 > 0 else 1.0
    adj = dc_grid(lh * f, la * f, p.rho)
    pH, pD, pA = result_probs(adj)
    mk = remove_margin_three(*result_odds) if result_odds else None
    if mk is not None:
        tgt = [(1 - p.mkt_w1) * a + p.mkt_w1 * b for a, b in zip((pH, pD, pA), mk)]
        fac = np.where(_I > _J, tgt[0] / pH, np.where(_I == _J, tgt[1] / pD, tgt[2] / pA))
        final = adj * fac
    else:
        final = adj
    return final, dict(model_grid=model_grid, model_total=t0, market_total=tm, target_total=target,
                       scale=f, market_result=mk, lh_adj=lh * f, la_adj=la * f)


# ---------------------------------------------------------------- prediction
def predict_match(df: pd.DataFrame, home: str, away: str, as_of, p: Params = Params(),
                  totals_odds=None, result_odds=None) -> dict:
    df = clean(df)
    st = strengths(df, as_of, home, away, p)
    meet = head_to_head(df, as_of, home, away)
    hs = h2h_summary(meet, home)
    w = p.h2h_w * min(hs["n"], p.h2h_full_n) / p.h2h_full_n if hs["n"] else 0.0
    lh = (1 - w) * st["xg_h"] + w * hs["home_goals"]
    la = (1 - w) * st["xg_a"] + w * hs["away_goals"]
    grid, diag = apply_market(lh, la, p, totals_odds, result_odds)
    return dict(strengths=st, h2h=hs, meetings=meet, h2h_weight=w, lh=lh, la=la,
                grid=grid, diag=diag, probs=result_probs(grid), model_probs=result_probs(diag["model_grid"]))


# ---------------------------------------------------------------- backtest
def backtest(df: pd.DataFrame, p: Params = Params(), n: int = 150) -> tuple[pd.DataFrame, dict]:
    """Predict each of the last n matches using only earlier results (no odds)."""
    df = clean(df)
    start = max(0, len(df) - n)
    freq = np.array([(df.hg > df.ag).mean(), (df.hg == df.ag).mean(), (df.hg < df.ag).mean()])
    rows = []
    for i in range(start, len(df)):
        r = df.iloc[i]
        if (df["date"] < r["date"]).sum() < p.min_history:
            continue
        try:
            res = predict_match(df, r["home"], r["away"], r["date"], replace(p, mkt_w=0, mkt_w1=0))
        except ValueError:
            continue
        pr = np.array(res["probs"])
        act = 0 if r["hg"] > r["ag"] else (1 if r["hg"] == r["ag"] else 2)
        onehot = np.eye(3)[act]
        rows.append(dict(date=r["date"], home=r["home"], away=r["away"], hg=r["hg"], ag=r["ag"],
                         p_home=pr[0], p_draw=pr[1], p_away=pr[2], actual=act, pick=int(pr.argmax()),
                         correct=int(pr.argmax() == act), top=pr.max(),
                         brier=float(((pr - onehot) ** 2).sum()), logloss=float(-math.log(max(pr[act], 1e-4))),
                         base_brier=float(((freq - onehot) ** 2).sum()), base_logloss=float(-math.log(max(freq[act], 1e-4)))))
    out = pd.DataFrame(rows)
    if out.empty:
        return out, {}
    summary = dict(matches=len(out), accuracy=out.correct.mean(), baseline_accuracy=float(freq.max()),
                   brier=out.brier.mean(), base_brier=out.base_brier.mean(),
                   logloss=out.logloss.mean(), base_logloss=out.base_logloss.mean(),
                   skill=1 - out.brier.mean() / out.base_brier.mean(),
                   avg_pred=(out.p_home.mean(), out.p_draw.mean(), out.p_away.mean()),
                   actual=tuple(float((out.actual == k).mean()) for k in range(3)))
    return out, summary


def calibration(bt: pd.DataFrame) -> pd.DataFrame:
    bands = [(0, .4, "under 40%"), (.4, .5, "40% to 50%"), (.5, .6, "50% to 60%"), (.6, .7, "60% to 70%"), (.7, 1.01, "70% or more")]
    rows = []
    for lo, hi, lab in bands:
        s = bt[(bt.top >= lo) & (bt.top < hi)]
        rows.append({"Confidence": lab, "Matches": len(s),
                     "Average confidence": s.top.mean() if len(s) else np.nan,
                     "Actually right": s.correct.mean() if len(s) else np.nan})
    return pd.DataFrame(rows)


def compare_backtests(df: pd.DataFrame, pa: Params, pb: Params, n: int = 150) -> dict:
    """Run two settings on the same matches. Reports each summary plus a paired test on Brier score differences."""
    a, sa = backtest(df, pa, n)
    b, sb = backtest(df, pb, n)
    if a.empty or b.empty:
        return {}
    k = ["date", "home", "away"]
    j = a[k + ["brier", "logloss", "correct"]].merge(b[k + ["brier", "logloss", "correct"]], on=k, suffixes=("_a", "_b"))
    d = (j["brier_b"] - j["brier_a"])          # negative = B is better
    se = float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else float("nan")
    z = float(d.mean() / se) if se and not math.isnan(se) and se > 0 else float("nan")
    return dict(a=sa, b=sb, matches=len(j), brier_diff=float(d.mean()), brier_diff_se=se, z=z,
                verdict=("B is better" if z < -2 else "A is better" if z > 2 else "no clear difference") if not math.isnan(z) else "no clear difference")
