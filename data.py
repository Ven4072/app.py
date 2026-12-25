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
