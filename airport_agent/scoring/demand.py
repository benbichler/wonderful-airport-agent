"""Unmet ("spilled") passenger demand, using the standard airline spill model.

Demand for a flight varies day to day. When planes are nearly full, on some
days more people want to fly than there are seats, and they're turned away.
We only see the passengers who actually flew, so we work backwards: find the
average demand that, with normal day-to-day variation, would produce the
load we observed. Spill = that demand minus the passengers who flew.

Assumptions: demand per flight is normally distributed with a coefficient of
variation k (0.3 by default, we also report 0.2 and 0.4), every flight on a
route in a month has the average seat count, and nobody who was turned away
rebooked on another flight.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .metrics import latest_windows, month_number, window_label

MAX_DEMAND_MULTIPLE = 1.6  # cap demand at 1.6x seats when a route is always full


def _normal_cdf(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))


def expected_boarded(demand: np.ndarray, seats: np.ndarray, k: float) -> np.ndarray:
    """Average passengers flown per flight, E[min(D, seats)] with D ~ Normal(demand, k*demand)."""
    sigma = np.maximum(k * demand, 1e-9)
    z = (seats - demand) / sigma
    pdf = np.exp(-z * z / 2) / math.sqrt(2 * math.pi)
    return demand - sigma * (pdf - z * (1 - _normal_cdf(z)))


def solve_demand(boarded: np.ndarray, seats: np.ndarray, k: float) -> np.ndarray:
    """The demand that produces the observed boarded passengers (found by bisection)."""
    boarded = np.minimum(boarded, seats * 0.9999)
    low, high = boarded.copy(), seats * MAX_DEMAND_MULTIPLE
    for _ in range(60):
        mid = (low + high) / 2
        too_low = expected_boarded(mid, seats, k) < boarded
        low = np.where(too_low, mid, low)
        high = np.where(too_low, high, mid)
    return (low + high) / 2


def unmet_demand(segments: pd.DataFrame, airport: str, k: float = 0.3, target_load_factor: float = 0.85) -> dict:
    window = latest_windows(segments)["current"]
    months = month_number(segments)
    flights = segments[(segments["origin"] == airport) & (segments["service"] == "passenger")
                       & months.between(*window)]
    routes = (flights.groupby(["year", "month", "dest"])[["departures_performed", "seats", "passengers"]]
              .sum().reset_index())
    routes = routes[(routes["departures_performed"] > 0) & (routes["seats"] > 0)]
    if routes.empty:
        return {"airport": airport, "error": "no passenger flights in the last 12 months"}

    deps = routes["departures_performed"].to_numpy()
    seats_per_flight = routes["seats"].to_numpy() / deps
    flown_per_flight = routes["passengers"].to_numpy() / deps

    def spilled(kk: float) -> np.ndarray:
        demand = solve_demand(flown_per_flight, seats_per_flight, kk)
        return np.maximum(demand - flown_per_flight, 0) * deps

    routes["spilled"] = spilled(k)
    flown = routes["passengers"].sum()
    total_spilled = routes["spilled"].sum()
    avg_seats = routes["seats"].sum() / deps.sum()

    by_route = routes.groupby("dest")[["spilled", "passengers", "seats"]].sum()
    by_route["load_factor_pct"] = (by_route["passengers"] / by_route["seats"] * 100).round(1)
    top = by_route.sort_values("spilled", ascending=False).head(6)

    by_month = routes.groupby(["year", "month"])[["spilled", "passengers", "seats"]].sum()
    busiest = by_month.sort_values("spilled", ascending=False).head(3)

    low, high = spilled(max(k - 0.1, 0.05)).sum(), spilled(k + 0.1).sum()
    return {
        "airport": airport,
        "period": window_label(window),
        "headline": (f"Estimated unmet demand: about {total_spilled / 1e6:.2f} million passengers a year "
                     f"({total_spilled / (flown + total_spilled) * 100:.1f}% of demand), with a range of "
                     f"{low / 1e6:.2f} to {high / 1e6:.2f} million depending on how much daily demand varies. "
                     f"This is a model estimate, not a count of people who failed to book."),
        "passengers_flown": int(flown),
        "unmet_passengers": {"low_k0.2": int(low), "central": int(total_spilled), "high_k0.4": int(high)},
        "unmet_share_of_demand_pct": round(total_spilled / (flown + total_spilled) * 100, 2),
        "extra_flights_per_year_to_serve_it": int(total_spilled / (avg_seats * target_load_factor)),
        "routes_with_most_unmet_demand": [
            {"dest": d, "unmet": int(r.spilled), "load_factor_pct": r.load_factor_pct} for d, r in top.iterrows()
        ],
        "peak_months": [
            {"month": f"{y}-{m:02d}", "unmet": int(r.spilled), "load_factor_pct": round(r.passengers / r.seats * 100, 1)}
            for (y, m), r in busiest.iterrows()
        ],
        "assumptions": "spill model, demand variability k=0.3 (band 0.2-0.4), monthly route averages, "
                       "demand capped at 1.6x seats, no rebooking of turned-away passengers; "
                       "extra flights assume an 85% load factor",
        "what_it_is_not": "the range is a sensitivity to the k assumption, not a confidence interval. "
                          "Turned-away passengers may book another flight or airport, so this isn't the "
                          "number of trips lost, and extra flights also need gates and slots this data "
                          "doesn't show.",
    }
