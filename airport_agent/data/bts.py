"""Read TranStats T-100 exports into the normalized segment table."""
from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd

from .schema import CARGO_CLASSES, PASSENGER_CLASSES, SEGMENT_COLUMNS

RENAME = {
    "YEAR": "year", "MONTH": "month",
    "ORIGIN": "origin", "DEST": "dest",
    "ORIGIN_STATE_ABR": "origin_state", "DEST_COUNTRY": "dest_country",
    "UNIQUE_CARRIER": "carrier", "CLASS": "service_class",
    "DEPARTURES_SCHEDULED": "departures_scheduled", "DEPARTURES_PERFORMED": "departures_performed",
    "SEATS": "seats", "PASSENGERS": "passengers", "FREIGHT": "freight_lbs",
    "DISTANCE": "distance_mi", "RAMP_TO_RAMP": "ramp_minutes", "AIR_TIME": "air_minutes",
}


def load_files(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        print(f"  reading {path.name}")
        frames.append(normalize(read_export(path)))
    return pd.concat(frames, ignore_index=True)


def read_export(path: Path) -> pd.DataFrame:
    if path.suffix.lower() != ".zip":
        return pd.read_csv(path, low_memory=False)
    # The zip holds the data CSV plus a Documentation.csv we don't need.
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.upper().startswith("T_T100"))
        with z.open(name) as f:
            return pd.read_csv(f, low_memory=False)


def normalize(raw: pd.DataFrame) -> pd.DataFrame:
    missing = set(RENAME) - set(raw.columns)
    if missing:
        raise ValueError(f"Export is missing columns: {sorted(missing)}")
    df = raw[list(RENAME)].rename(columns=RENAME)

    service_class = df.pop("service_class").astype(str).str.strip()
    df["service"] = None
    df.loc[service_class.isin(PASSENGER_CLASSES), "service"] = "passenger"
    df.loc[service_class.isin(CARGO_CLASSES), "service"] = "cargo"
    df = df.dropna(subset=["service"])

    for col, kind in SEGMENT_COLUMNS.items():
        if kind == "float":
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        elif kind == "int":
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(int)
        else:
            df[col] = df[col].fillna("").astype(str).str.strip()

    df = df[df["departures_performed"] > 0]

    # BTS splits rows by aircraft type; we don't need that level of detail.
    keys = ["year", "month", "origin", "dest", "origin_state", "dest_country", "carrier", "service"]
    sums = [c for c, kind in SEGMENT_COLUMNS.items() if kind == "float" and c != "distance_mi"]
    agg = {c: "sum" for c in sums} | {"distance_mi": "max"}
    return df.groupby(keys, as_index=False).agg(agg)[list(SEGMENT_COLUMNS)]
