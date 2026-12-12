"""BTS On-Time Performance: one file per month with every domestic flight of the
large US airlines, including delay minutes by cause and taxi times.

We only keep a small per-airport monthly summary of each file.
"""
from __future__ import annotations

import io
import zipfile
from datetime import date

import pandas as pd
import requests

from ..config import CACHE_DIR
from .schema import CODE_CHANGES

URL = "https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip"
SUMMARY = CACHE_DIR / "ontime_monthly.parquet"

COLUMNS = ["Year", "Month", "Origin", "Dest", "DepDel15", "Cancelled", "CancellationCode",
           "TaxiOut", "WeatherDelay", "NASDelay"]


def month_available(year: int, month: int, session: requests.Session) -> bool:
    return session.head(URL.format(year=year, month=month), timeout=30).status_code == 200


def latest_months(count: int = 12, session: requests.Session | None = None) -> list[tuple[int, int]]:
    """The most recent `count` months BTS has published, newest first."""
    session = session or requests.Session()
    today = date.today()
    n = today.year * 12 + today.month - 1
    # Publication lags a couple of months, so walk back until we find the newest file.
    while not month_available(n // 12, n % 12 + 1, session):
        n -= 1
        if today.year * 12 + today.month - 1 - n > 12:
            raise RuntimeError("Couldn't find any recent on-time files on BTS")
    return [((n - i) // 12, (n - i) % 12 + 1) for i in range(count)]


def summarize_month(year: int, month: int, session: requests.Session) -> pd.DataFrame:
    resp = session.get(URL.format(year=year, month=month), timeout=600)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        with z.open(name) as f:
            flights = pd.read_csv(f, usecols=COLUMNS, low_memory=False)

    flown = flights[flights["Cancelled"] == 0]

    # NAS and weather delays are recorded against the arrival, so count them at the destination.
    arrivals = flown.groupby("Dest").agg(
        arrivals=("Dest", "size"),
        nas_delayed=("NASDelay", lambda x: (x > 0).sum()),
        weather_delayed=("WeatherDelay", lambda x: (x > 0).sum()),
    )
    departures = flights.groupby("Origin").agg(
        scheduled=("Origin", "size"),
        dep_delayed=("DepDel15", "sum"),
        departed=("TaxiOut", "count"),
        taxi_out_minutes=("TaxiOut", "sum"),
        # Cancellation code B = weather, C = National Aviation System.
        weather_cancelled=("CancellationCode", lambda x: (x == "B").sum()),
        nas_cancelled=("CancellationCode", lambda x: (x == "C").sum()),
    )
    summary = departures.join(arrivals, how="outer").fillna(0)
    summary.index.name = "airport"
    summary.insert(0, "year", year)
    summary.insert(1, "month", month)
    return summary.reset_index()


def refresh(months: int = 12) -> pd.DataFrame:
    session = requests.Session()
    wanted = latest_months(months, session)

    existing = pd.read_parquet(SUMMARY) if SUMMARY.exists() else pd.DataFrame(columns=["year", "month"])
    have = set(zip(existing["year"], existing["month"]))

    frames = [existing[[(y, m) in wanted for y, m in zip(existing["year"], existing["month"])]]]
    for year, month in wanted:
        if (year, month) in have:
            continue
        print(f"Downloading on-time data {year}-{month:02d}...")
        frames.append(summarize_month(year, month, session))

    summary = pd.concat(frames, ignore_index=True)
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    summary.to_parquet(SUMMARY, index=False)
    return summary


def load() -> pd.DataFrame | None:
    if not SUMMARY.exists():
        return None
    summary = pd.read_parquet(SUMMARY)
    summary["airport"] = summary["airport"].replace(CODE_CHANGES)
    # Months from before and after a rename become one airport.
    return summary.groupby(["airport", "year", "month"], as_index=False).sum(numeric_only=True)
