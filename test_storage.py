import os, sys
import numpy as np, pandas as pd, pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import storage as sg, tracker as tk


class FakeBackend:
    def __init__(self): self.sheets = {}
    def read(self, name): return [list(r) for r in self.sheets.get(name, [])]
    def write(self, name, rows): self.sheets[name] = [list(r) for r in rows]


LEGS = pd.DataFrame([
    dict(ticket_id="T0001", method="Safest legs", stake=10.0, date=pd.Timestamp("2026-02-01"), league="England - Premier League", home="Arsenal",
         away="Chelsea", market="Over 2.5", odds=1.85, model_prob=0.56, market_prob=0.52, result="Win"),
    dict(ticket_id="T0001", method="Safest legs", stake=10.0, date=pd.Timestamp("2026-02-02"), league="Spain - La Liga", home="Real Madrid",
         away="Getafe", market="Home win", odds=1.4, model_prob=0.7, market_prob=np.nan, result=""),
])
SLIP = pd.DataFrame([dict(date=pd.Timestamp("2026-02-03"), league="L", home="A", away="B", market="Draw", odds=3.2, model_prob=0.3, market_prob=0.28)])


def test_round_trip_keeps_values_and_types():
    st = sg.Store(FakeBackend())
    st.save_all(LEGS, SLIP)
    legs, slip = st.load_all()
    assert len(legs) == 2 and legs.loc[0, "market"] == "Over 2.5" and legs.loc[0, "result"] == "Win"
    assert legs.loc[0, "odds"] == pytest.approx(1.85) and legs.loc[0, "date"] == pd.Timestamp("2026-02-01")
    assert pd.isna(legs.loc[1, "market_prob"]) and legs.loc[1, "result"] == ""
    assert slip.loc[0, "odds"] == pytest.approx(3.2) and slip.loc[0, "date"] == pd.Timestamp("2026-02-03")
    # the loaded tickets work with the maths
    t = tk.ticket_table(legs)
    assert t.iloc[0]["status"] == "Pending" and t.iloc[0]["odds"] == pytest.approx(1.85 * 1.4)


def test_values_are_plain_python_numbers_and_iso_dates():
    rows = sg.to_rows(LEGS, tk.LEG_COLS)
    assert rows[0] == tk.LEG_COLS
    assert rows[1][3] == "2026-02-01" and isinstance(rows[1][7], str) and type(rows[1][8]) is float
    assert rows[2][10] == ""  # missing market chance becomes an empty cell
    assert type(rows[1][2]) is float


def test_empty_sheet_loads_as_empty():
    legs, slip = sg.Store(FakeBackend()).load_all()
    assert legs.empty and slip.empty and list(legs.columns) == tk.LEG_COLS


def test_save_keeps_backup_of_previous_version():
    b = FakeBackend(); st = sg.Store(b)
    st.save_all(LEGS, SLIP)
    st.save_all(LEGS.head(1), SLIP)
    assert len(b.sheets["tickets_backup"]) == 3          # header + the 2 earlier rows
    assert len(b.sheets["tickets"]) == 2                  # header + 1 row now
    st.save_all(LEGS.iloc[0:0], SLIP)                     # even clearing everything keeps the last version
    assert len(b.sheets["tickets_backup"]) == 2
