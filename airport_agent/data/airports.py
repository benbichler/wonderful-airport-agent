"""US airport reference data from OurAirports (public domain)."""
from __future__ import annotations

import io
from functools import lru_cache

import pandas as pd
import requests

from ..config import CACHE_DIR
from .schema import REGIONS

URL = "https://raw.githubusercontent.com/davidmegginson/ourairports-data/main/airports.csv"
CACHE = CACHE_DIR / "ourairports_us.csv"
SIZE_ORDER = {"large_airport": 0, "medium_airport": 1, "small_airport": 2}


def refresh() -> pd.DataFrame:
    resp = requests.get(URL, timeout=60)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text), keep_default_na=False)

    us = df[(df["iso_country"] == "US") & (df["iata_code"] != "")].copy()
    us["state"] = us["iso_region"].str.split("-").str[1]
    us = us.rename(columns={"iata_code": "iata", "ident": "icao", "latitude_deg": "lat", "longitude_deg": "lon"})
    us = us[["iata", "icao", "name", "municipality", "state", "type", "scheduled_service", "lat", "lon"]]

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    us.to_csv(CACHE, index=False)
    load.cache_clear()
    return us


@lru_cache(maxsize=1)
def load() -> pd.DataFrame:
    if not CACHE.exists():
        return refresh()
    return pd.read_csv(CACHE, keep_default_na=False)


def lookup(query: str) -> dict | None:
    """Find an airport by IATA code ("SFO"), ICAO code ("KSFO") or city/name ("Anchorage")."""
    df = load()
    q = query.strip()

    by_code = df[(df["iata"] == q.upper()) | (df["icao"] == q.upper())]
    if not by_code.empty:
        return by_code.iloc[0].to_dict()

    by_name = df[(df["scheduled_service"] == "yes") & (
        df["name"].str.contains(q, case=False, regex=False)
        | df["municipality"].str.contains(q, case=False, regex=False))]
    if by_name.empty:
        return None
    # If a city has several airports, pick the biggest one.
    best = by_name["type"].map(SIZE_ORDER).fillna(9).idxmin()
    return by_name.loc[best].to_dict()


def states_for(region: str) -> list[str]:
    r = region.strip().lower()
    if r in REGIONS:
        return REGIONS[r]
    if len(r) == 2:
        return [r.upper()]
    raise ValueError(f"Unknown region '{region}'. Try one of {sorted(REGIONS)} or a state code.")
