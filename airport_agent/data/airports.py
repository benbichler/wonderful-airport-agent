"""US airport reference data from OurAirports (public domain)."""
from __future__ import annotations

import io
import re
from functools import lru_cache

import pandas as pd
import requests

from ..config import CACHE_DIR
from .schema import REGIONS, STATE_NAMES

URL = "https://raw.githubusercontent.com/davidmegginson/ourairports-data/main/airports.csv"
CACHE = CACHE_DIR / "ourairports_us.csv"
SIZE_ORDER = {"large_airport": 0, "medium_airport": 1, "small_airport": 2}

# Nicknames people actually use that don't match an airport or city name.
NICKNAMES = {"la": "LAX", "nyc": "JFK", "new york": "JFK", "sf": "SFO", "dc": "DCA",
             "washington": "DCA", "vegas": "LAS", "orange county": "SNA", "bay area": "SFO",
             "chicago": "ORD", "houston": "IAH", "dallas": "DFW"}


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
    q = NICKNAMES.get(query.strip().lower(), query.strip())

    by_code = df[(df["iata"] == q.upper()) | (df["icao"] == q.upper())]
    if not by_code.empty:
        return by_code.iloc[0].to_dict()

    # Match whole words only, so "LA" doesn't match "Atlanta".
    pattern = rf"\b{re.escape(q)}\b"
    scheduled = df[df["scheduled_service"] == "yes"]
    by_name = scheduled[scheduled["municipality"].str.contains(pattern, case=False, regex=True)
                        | scheduled["name"].str.contains(pattern, case=False, regex=True)]
    if by_name.empty:
        return None
    # Prefer an exact city match, then the biggest airport.
    exact_city = (by_name["municipality"].str.lower() == q.lower()).map({True: 0, False: 1})
    size = by_name["type"].map(SIZE_ORDER).fillna(9)
    best = (exact_city * 10 + size).idxmin()
    return by_name.loc[best].to_dict()


def states_for(region: str) -> list[str]:
    r = region.strip().lower()
    if r in REGIONS:
        return REGIONS[r]
    if r in STATE_NAMES:
        return [STATE_NAMES[r]]
    if len(r) == 2 and r.upper() in STATE_NAMES.values():
        return [r.upper()]
    raise ValueError(f"Unknown region '{region}'. Use a state name or code, or one of {sorted(REGIONS)}.")
