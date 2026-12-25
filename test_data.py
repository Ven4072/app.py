import io, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import data as fd

MAIN = "Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR\nE0,15/08/2025,20:00,Arsenal,Chelsea,2,1,H\nE0,16/08/2025,15:00,Man City,Spurs,,,\n"
EXTRA = "Country,League,Season,Date,Time,Home,Away,HG,AG,Res\nBrazil,Serie A,2025,10/09/2026,19:00,Flamengo,Santos,3,0,H\nBrazil,Serie A,2020,10/09/2020,19:00,Old,Team,1,1,D\n"


def fake_read(url):
    if "/new/" in url:
        return pd.read_csv(io.StringIO(EXTRA))
    return pd.read_csv(io.StringIO(MAIN)) if url.endswith("/E0.csv") and "/2526/" in url else None


def test_main_format(monkeypatch):
    monkeypatch.setattr(fd, "_read", fake_read)
    monkeypatch.setattr(fd, "season_codes", lambda n=6, today=None: ["2526"])
    out = fd.fetch_league("E0", "M")
    assert list(out.columns) == ["date", "home", "away", "hg", "ag"]
    assert len(out) == 1 and out.iloc[0].home == "Arsenal" and out.iloc[0].date == pd.Timestamp("2025-08-15")


def test_extra_format_filters_old_seasons(monkeypatch):
    monkeypatch.setattr(fd, "_read", fake_read)
    out = fd.fetch_league("BRA", "X", years_back=5)
    assert list(out.home) == ["Flamengo"]


def test_missing_file_gives_empty(monkeypatch):
    monkeypatch.setattr(fd, "_read", lambda url: None)
    assert fd.fetch_league("E0", "M").empty
