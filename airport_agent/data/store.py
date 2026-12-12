"""Local parquet cache of the normalized segments, plus where they came from."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from functools import lru_cache

import pandas as pd

from ..config import CACHE_DIR
from .schema import CODE_CHANGES

SEGMENTS = CACHE_DIR / "segments.parquet"
META = CACHE_DIR / "segments_meta.json"


def save(segments: pd.DataFrame, source: str) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    segments.to_parquet(SEGMENTS, index=False)

    months = segments["year"] * 100 + segments["month"]
    meta = {
        "source": source,
        "refreshed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows": len(segments),
        "first_month": f"{months.min() // 100}-{months.min() % 100:02d}",
        "last_month": f"{months.max() // 100}-{months.max() % 100:02d}",
    }
    META.write_text(json.dumps(meta, indent=2))
    load.cache_clear()
    return meta


@lru_cache(maxsize=1)  # the table is ~20MB, read it once per process
def load() -> pd.DataFrame:
    if not SEGMENTS.exists():
        raise FileNotFoundError("No data yet. Run: python -m airport_agent.refresh")
    segments = pd.read_parquet(SEGMENTS)
    for col in ("origin", "dest"):
        segments[col] = segments[col].replace(CODE_CHANGES)
    return segments


def meta() -> dict:
    return json.loads(META.read_text()) if META.exists() else {}


def age_days() -> float | None:
    refreshed = meta().get("refreshed_at")
    if not refreshed:
        return None
    return (datetime.now(timezone.utc) - datetime.fromisoformat(refreshed)).total_seconds() / 86400
