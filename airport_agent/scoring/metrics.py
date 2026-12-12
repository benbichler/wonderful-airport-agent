"""Per-airport metrics computed from the T-100 segment table."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import BASELINE_YEAR

SUM_COLUMNS = ["departures_performed", "seats", "passengers", "ramp_minutes", "air_minutes"]

# If 2019 traffic was under a quarter of today's, the airport is essentially a new
# market (e.g. an airline opened a base there) and comparing to 2019 means nothing.
NEW_MARKET_RATIO = 0.25


def month_number(df: pd.DataFrame) -> pd.Series:
    """Months since year 0, so date ranges become simple integer comparisons."""
    return df["year"] * 12 + df["month"] - 1


def month_label(n: int) -> str:
    return f"{n // 12}-{n % 12 + 1:02d}"


def latest_windows(segments: pd.DataFrame) -> dict[str, tuple[int, int]]:
    last = int(month_number(segments).max())
    return {
        "current": (last - 11, last),           # last 12 months
        "previous": (last - 23, last - 12),     # the 12 months before that
        "baseline": (BASELINE_YEAR * 12, BASELINE_YEAR * 12 + 11),
    }


def window_label(window: tuple[int, int]) -> str:
    return f"{month_label(window[0])} to {month_label(window[1])}"


def totals(segments: pd.DataFrame, window: tuple[int, int], by: str = "origin") -> pd.DataFrame:
    months = month_number(segments)
    in_window = segments[(months >= window[0]) & (months <= window[1])]
    return in_window.groupby(by)[SUM_COLUMNS].sum()


def airport_metrics(segments: pd.DataFrame) -> pd.DataFrame:
    # Flights from foreign airports into the US have no state; we only rank US airports.
    us = segments[segments["origin_state"] != ""]
    passenger = us[us["service"] == "passenger"]
    cargo = us[us["service"] == "cargo"]
    w = latest_windows(us)

    now = totals(passenger, w["current"])
    before = totals(passenger, w["previous"]).reindex(now.index)
    base = totals(passenger, w["baseline"]).reindex(now.index)
    cargo_now = totals(cargo, w["current"]).reindex(now.index).fillna(0)

    m = pd.DataFrame(index=now.index)
    m.index.name = "airport"
    m["state"] = passenger.groupby("origin")["origin_state"].first()

    m["passengers"] = now["passengers"]
    m["passengers_prev_year"] = before["passengers"]
    m["passengers_2019"] = base["passengers"]
    m["departures"] = now["departures_performed"]

    m["load_factor"] = now["passengers"] / now["seats"]
    m["seats_per_departure"] = now["seats"] / now["departures_performed"]
    m["upgauge_vs_2019"] = m["seats_per_departure"] / (base["seats"] / base["departures_performed"]) - 1

    years_since_2019 = (w["current"][1] - w["baseline"][1]) / 12
    m["yoy_growth"] = m["passengers"] / m["passengers_prev_year"] - 1
    m["growth_vs_2019"] = (m["passengers"] / m["passengers_2019"]) ** (1 / years_since_2019) - 1

    # Gate-to-gate minus airborne time is the time spent taxiing. Each segment
    # includes taxi-out at the origin and taxi-in at the destination, so we
    # average over flights in both directions.
    both_ways = pd.concat([totals(passenger, w["current"], "origin"),
                           totals(passenger, w["current"], "dest")]).groupby(level=0).sum()
    taxi = (both_ways["ramp_minutes"] - both_ways["air_minutes"]) / both_ways["departures_performed"]
    m["taxi_minutes_per_flight"] = taxi.reindex(m.index)

    new_market = m["passengers_2019"].fillna(0) < NEW_MARKET_RATIO * m["passengers"]
    m["new_market"] = new_market
    m.loc[new_market, ["growth_vs_2019", "upgauge_vs_2019"]] = np.nan

    m["cargo_share"] = cargo_now["departures_performed"] / (cargo_now["departures_performed"] + m["departures"])

    m.attrs["window"] = window_label(w["current"])
    return m.replace([np.inf, -np.inf], np.nan)


def delay_metrics(ontime: pd.DataFrame) -> pd.DataFrame:
    """Per-airport delay rates over all months in the on-time summary."""
    t = ontime.groupby("airport").sum(numeric_only=True)
    d = pd.DataFrame(index=t.index)
    # Delays are counted on arrivals and cancellations on scheduled departures.
    # The score uses their sum as a disruption index, the answers show them apart.
    d["nas_arrival_delay_rate"] = t["nas_delayed"] / t["arrivals"]
    d["nas_cancel_rate"] = t["nas_cancelled"] / t["scheduled"]
    d["nas_delay_rate"] = d["nas_arrival_delay_rate"] + d["nas_cancel_rate"]
    d["weather_disruption_rate"] = t["weather_delayed"] / t["arrivals"] + t["weather_cancelled"] / t["scheduled"]
    d["taxi_out_minutes"] = t["taxi_out_minutes"] / t["departed"]
    d["delay_months"] = ontime.groupby("airport").size()
    return d.replace([np.inf, -np.inf], np.nan)


def all_metrics(segments: pd.DataFrame, ontime: pd.DataFrame | None) -> pd.DataFrame:
    m = airport_metrics(segments)
    if ontime is not None:
        attrs = dict(m.attrs)  # join() drops them
        m = m.join(delay_metrics(ontime))
        m.attrs.update(attrs)
    else:
        for col in ["nas_arrival_delay_rate", "nas_cancel_rate", "nas_delay_rate", "weather_disruption_rate",
                    "taxi_out_minutes"]:
            m[col] = np.nan
    return m
