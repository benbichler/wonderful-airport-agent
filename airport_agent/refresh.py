"""Download the latest BTS data and rebuild the local cache.

    python -m airport_agent.refresh          # only if the data is older than REFRESH_AFTER_DAYS
    python -m airport_agent.refresh --force  # always
"""
from __future__ import annotations

import argparse
import time
from datetime import date

import requests

from .config import BASELINE_YEAR, REFRESH_AFTER_DAYS
from .data import airports, bts, ontime, store, transtats


def years_needed(today: date | None = None) -> list[int]:
    # The pre-COVID baseline, plus enough recent years for two full
    # trailing-12-month windows (24 months) on top of BTS's ~3 month lag.
    today = today or date.today()
    months_back = 24 + 3
    first_year = (today.year * 12 + today.month - 1 - months_back) // 12
    return [BASELINE_YEAR] + list(range(first_year, today.year + 1))


def is_stale() -> bool:
    age = store.age_days()
    return age is None or age > REFRESH_AFTER_DAYS


def refresh(force: bool = False) -> dict | None:
    if not force and not is_stale():
        print(f"Data is {store.age_days():.0f} days old, nothing to do.")
        return None

    print("Updating airport list (OurAirports)...")
    airports.refresh()

    years = years_needed()
    latest_two = years[-2:]
    session = requests.Session()
    files = []
    for year in years:
        path = transtats.file_for(year)
        # Older years don't change, so keep them. The last two get revised
        # and extended every month, so always re-download those.
        if path.exists() and year not in latest_two:
            files.append(path)
            continue
        print(f"Downloading T-100 {year} from BTS...")
        try:
            files.append(transtats.download_year(year, session))
        except Exception as e:
            # Early in January the new year may have no data published yet.
            if year == years[-1]:
                print(f"  skipped {year}: {e}")
                continue
            raise
        time.sleep(2)

    print("Building the T-100 table...")
    segments = bts.load_files(files)

    # Only months we don't have yet are downloaded, about 30MB each.
    # Saved last, so a failed delay download doesn't leave the data marked as fresh.
    print("Updating on-time / delay data...")
    delays = ontime.refresh()
    print(f"  {delays[['year', 'month']].drop_duplicates().shape[0]} months of delay data")

    meta = store.save(segments, "BTS TranStats T-100 Segment (All Carriers)")
    print(f"  {meta['rows']:,} rows, {meta['first_month']} to {meta['last_month']}")
    print("Done.")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Refresh BTS data")
    parser.add_argument("--force", action="store_true")
    refresh(force=parser.parse_args().force)


if __name__ == "__main__":
    main()
