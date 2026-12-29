"""Download results from football-data.co.uk and return a tidy DataFrame."""
from __future__ import annotations

import datetime as dt
import io
import os

import pandas as pd
import requests

LEAGUES = [
    ("England", "Premier League", "E0", "M"), ("England", "Championship", "E1", "M"),
    ("England", "League One", "E2", "M"), ("England", "League Two", "E3", "M"),
    ("England", "National League", "EC", "M"), ("Scotland", "Premiership", "SC0", "M"),
    ("Scotland", "Championship", "SC1", "M"), ("Scotland", "League One", "SC2", "M"),
    ("Scotland", "League Two", "SC3", "M"), ("Germany", "Bundesliga", "D1", "M"),
    ("Germany", "2. Bundesliga", "D2", "M"), ("Italy", "Serie A", "I1", "M"), ("Italy", "Serie B", "I2", "M"),
    ("Spain", "La Liga", "SP1", "M"), ("Spain", "Segunda Division", "SP2", "M"),
    ("France", "Ligue 1", "F1", "M"), ("France", "Ligue 2", "F2", "M"),
    ("Netherlands", "Eredivisie", "N1", "M"), ("Belgium", "Pro League", "B1", "M"),
    ("Portugal", "Primeira Liga", "P1", "M"), ("Greece", "Super League", "G1", "M"),
    ("Turkey", "Super Lig", "T1", "M"),
    ("Argentina", "Primera Division", "ARG", "X"), ("Austria", "Bundesliga", "AUT", "X"),
    ("Brazil", "Serie A", "BRA", "X"), ("China", "Super League", "CHN", "X"),
    ("Denmark", "Superliga", "DNK", "X"), ("Finland", "Veikkausliiga", "FIN", "X"),
    ("Ireland", "Premier Division", "IRL", "X"), ("Japan", "J-League", "JPN", "X"),
    ("Mexico", "Liga MX", "MEX", "X"), ("Norway", "Eliteserien", "NOR", "X"),
    ("Poland", "Ekstraklasa", "POL", "X"), ("Romania", "Liga 1", "ROU", "X"),
    ("Russia", "Premier League", "RUS", "X"), ("Sweden", "Allsvenskan", "SWE", "X"),
    ("Switzerland", "Super League", "SWZ", "X"), ("USA", "MLS", "USA", "X"),
]
LEAGUE_NAMES = {f"{c} - {l}": (code, kind) for c, l, code, kind in LEAGUES}
BASE = "https://www.football-data.co.uk"
YEARS_BACK = 5


def season_codes(today: dt.date | None = None, n: int = YEARS_BACK + 1) -> list[str]:
    """Season file codes such as '2526', newest last, for the last n seasons."""
    today = today or dt.date.today()
    start = today.year if today.month >= 7 else today.year - 1
    return [f"{(y % 100):02d}{((y + 1) % 100):02d}" for y in range(start - n + 1, start + 1)]


def _read(url: str) -> pd.DataFrame | None:
    try:
        r = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0 football-predictor"})
        r.raise_for_status()
        raw = r.content
    except requests.RequestException:
        return None
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.StringIO(raw.decode(enc)), on_bad_lines="skip")
        except Exception:
            continue
    return None


def _tidy(df: pd.DataFrame, home: str, away: str, hg: str, ag: str) -> pd.DataFrame:
    if df is None or not {"Date", home, away, hg, ag} <= set(df.columns):
        return pd.DataFrame(columns=["date", "home", "away", "hg", "ag"])
    out = pd.DataFrame({
        "date": pd.to_datetime(df["Date"], dayfirst=True, errors="coerce"),
        "home": df[home], "away": df[away],
        "hg": pd.to_numeric(df[hg], errors="coerce"), "ag": pd.to_numeric(df[ag], errors="coerce"),
    })
    return out.dropna()


def fetch_league(code: str, kind: str, years_back: int = YEARS_BACK) -> pd.DataFrame:
    """All finished matches for one league over roughly the last `years_back` years."""
    if kind == "M":
        parts = [_tidy(_read(f"{BASE}/mmz4281/{s}/{code}.csv"), "HomeTeam", "AwayTeam", "FTHG", "FTAG")
                 for s in season_codes(n=years_back + 1)]
        out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    else:
        out = _tidy(_read(f"{BASE}/new/{code}.csv"), "Home", "Away", "HG", "AG")
        out = out[out["date"] >= pd.Timestamp.today() - pd.DateOffset(years=years_back)]
    out = _add_extra(out, code)
    return out.drop_duplicates(["date", "home", "away"]).sort_values("date").reset_index(drop=True)


def _add_extra(df: pd.DataFrame, code: str) -> pd.DataFrame:
    """Optional extra_results.csv (date,league,home,away,hg,ag) for matches the site has not added yet."""
    path = os.path.join(os.path.dirname(__file__), "extra_results.csv")
    if not os.path.exists(path):
        return df
    ex = pd.read_csv(path)
    ex = ex[ex["league"] == code][["date", "home", "away", "hg", "ag"]]
    ex["date"] = pd.to_datetime(ex["date"])
    return pd.concat([df, ex], ignore_index=True)


def demo_data() -> pd.DataFrame:
    """Made-up results so the app can be tried without an internet connection."""
    import random
    rnd = random.Random(4)
    teams = ["Sample Lions", "Sample Hawks", "Sample Wolves", "Sample Bears"]
    rows, k = [], 0
    for _ in range(6):
        for i in range(4):
            for j in range(4):
                if i != j:
                    rows.append((pd.Timestamp("2025-03-01") + pd.Timedelta(days=6 * k), teams[i], teams[j],
                                 rnd.randint(0, 3), rnd.randint(0, 2)))
                    k += 1
    return pd.DataFrame(rows, columns=["date", "home", "away", "hg", "ag"])


FIXTURE_ODDS_COLS = ["AvgH", "AvgD", "AvgA", "Avg>2.5", "Avg<2.5", "B365H", "B365D", "B365A", "B365>2.5", "B365<2.5"]
DIV_TO_LEAGUE = {code: f"{c} - {l}" for c, l, code, kind in LEAGUES if kind == "M"}


def fetch_fixtures() -> pd.DataFrame:
    """Upcoming fixtures (main leagues only) from football-data.co.uk/fixtures.csv, with odds when present.

    The site collects these odds on Friday afternoons (weekend games) and Tuesday afternoons (midweek games).
    Columns: date, time, code, league, home, away, plus any odds columns found.
    """
    raw = _read(f"{BASE}/fixtures.csv")
    cols = ["date", "time", "code", "league", "home", "away"] + FIXTURE_ODDS_COLS
    if raw is None or not {"Div", "Date", "HomeTeam", "AwayTeam"} <= set(raw.columns):
        return pd.DataFrame(columns=cols)
    out = pd.DataFrame({
        "date": pd.to_datetime(raw["Date"], dayfirst=True, errors="coerce"),
        "time": raw["Time"] if "Time" in raw.columns else "",
        "code": raw["Div"], "home": raw["HomeTeam"], "away": raw["AwayTeam"]})
    out["league"] = out["code"].map(DIV_TO_LEAGUE)
    for c in FIXTURE_ODDS_COLS:
        out[c] = pd.to_numeric(raw[c], errors="coerce") if c in raw.columns else float("nan")
    out = out.dropna(subset=["date", "home", "away", "league"])
    return out.drop_duplicates(["date", "home", "away"]).sort_values(["date", "time"]).reset_index(drop=True)[cols]


def demo_fixtures() -> pd.DataFrame:
    """Made-up upcoming fixtures for demo mode."""
    d = pd.Timestamp.today().normalize() + pd.Timedelta(days=1)
    rows = [(d, "15:00", "E0", "England - Premier League", "Sample Lions", "Sample Hawks", 2.1, 3.4, 3.6, 1.9, 1.9, *[float("nan")] * 5),
            (d, "17:30", "E0", "England - Premier League", "Sample Wolves", "Sample Bears", 2.6, 3.3, 2.8, 2.1, 1.75, *[float("nan")] * 5),
            (d + pd.Timedelta(days=1), "20:00", "E0", "England - Premier League", "Sample Bears", "Sample Lions", 3.3, 3.4, 2.2, 1.85, 1.95, *[float("nan")] * 5)]
    cols = ["date", "time", "code", "league", "home", "away"] + FIXTURE_ODDS_COLS
    return pd.DataFrame(rows, columns=cols)
