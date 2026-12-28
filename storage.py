"""Save and load paper tickets in a Google Sheet so they survive app restarts.

Uses a Google service account (a robot login). The Store class works with any backend that has
read(name) -> list of rows and write(name, rows), so it can be tested without Google.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

import tracker as tk

TICKETS_SHEET = "tickets"
SLIP_SHEET = "slip"
SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]


class SheetsBackend:
    """Real Google Sheets backend (needs gspread). Share the sheet with the service account's email as Editor."""

    def __init__(self, service_account_info: dict, sheet_id: str):
        import gspread
        from google.oauth2.service_account import Credentials
        creds = Credentials.from_service_account_info(dict(service_account_info), scopes=SCOPES)
        self._gspread = gspread
        self.sh = gspread.authorize(creds).open_by_key(sheet_id)
        self.email = service_account_info.get("client_email", "")

    def _ws(self, name: str):
        try:
            return self.sh.worksheet(name)
        except self._gspread.WorksheetNotFound:
            return self.sh.add_worksheet(title=name, rows=1000, cols=26)

    def read(self, name: str) -> list[list]:
        return self._ws(name).get_all_values()

    def write(self, name: str, rows: list[list]) -> None:
        ws = self._ws(name)
        ws.clear()
        if rows:
            ws.update(range_name="A1", values=rows)


def _cell(v):
    if v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NaT:
        return ""
    if isinstance(v, pd.Timestamp):
        return "" if pd.isna(v) else v.strftime("%Y-%m-%d")
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, (np.floating,)): return "" if np.isnan(v) else float(v)
    return v


def to_rows(df: pd.DataFrame, columns: list[str]) -> list[list]:
    d = df.reindex(columns=columns)
    return [list(columns)] + [[_cell(v) for v in row] for row in d.itertuples(index=False, name=None)]


def from_rows(rows: list[list], columns: list[str]) -> pd.DataFrame:
    if len(rows) < 2:
        return pd.DataFrame(columns=columns)
    header = [str(h) for h in rows[0]]
    body = [list(r) + [""] * (len(header) - len(r)) for r in rows[1:]]
    df = pd.DataFrame(body, columns=header)
    return df.reindex(columns=columns)


class Store:
    def __init__(self, backend):
        self.backend = backend

    def load(self, name: str, columns: list[str]) -> pd.DataFrame:
        return from_rows(self.backend.read(name), columns)

    def save(self, name: str, df: pd.DataFrame, columns: list[str]) -> None:
        """Overwrite a sheet, first keeping the previous contents in '<name>_backup'."""
        existing = self.backend.read(name)
        if len(existing) > 1:
            self.backend.write(f"{name}_backup", existing)
        self.backend.write(name, to_rows(df, columns))

    # convenience for the app
    def load_all(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        legs = self.load(TICKETS_SHEET, tk.LEG_COLS)
        slip = self.load(SLIP_SHEET, tk.SLIP_COLS)
        legs = tk.normalise_legs(legs) if len(legs) else pd.DataFrame(columns=tk.LEG_COLS)
        slip = tk.normalise_slip(slip) if len(slip) else pd.DataFrame(columns=tk.SLIP_COLS)
        return legs, slip

    def save_all(self, legs: pd.DataFrame, slip: pd.DataFrame) -> None:
        self.save(TICKETS_SHEET, legs, tk.LEG_COLS)
        self.save(SLIP_SHEET, slip, tk.SLIP_COLS)
