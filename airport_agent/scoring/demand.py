"""Unmet ("spilled") passenger demand, using the classic airline spill model.

Idea: demand for a flight varies from day to day. When planes are nearly
full, some days' demand exceeds the seats and those passengers are turned
away (spilled). We only observe boarded passengers, so we back out the
unconstrained mean demand that would produce the observed average load:

    D ~ Normal(mu, (k * mu)^2)        k = demand coefficient of variation
    boarded = E[min(D, C)] = mu - sigma * L((C - mu) / sigma)
    L(z) = phi(z) - z * (1 - Phi(z))   standard normal loss function

Solve for mu per route-month, spill = mu - boarded, times departures.

Assumptions (also surfaced to the user): k = 0.30 by default, every flight on
a route-month has the average seat count, no recapture of spilled passengers
onto other flights. Results are an estimate with a wide band, so we report
k = 0.2 / 0.3 / 0.4 as low / central / high.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .metrics import latest_windows, month_number, window_label

SQRT2 = math.sqrt(2.0)
MAX_DEMAND_MULT = 1.6  # cap mu at 1.6x capacity when planes are essentially always full


def _loss(z: np.ndarray) -> np.ndarray:
    phi = np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    Phi = 0.5 * (1 + np.vectorize(math.erf)(z / SQRT2))
    return phi - z * (1 - Phi)


def expected_boarded(mu: np.ndarray, cap: np.ndarray, k: float) -> np.ndarray:
    sigma = np.maximum(k * mu, 1e-9)
    return mu - sigma * _loss((cap - mu) / sigma)


def unconstrained_demand(boarded: np.ndarray, cap: np.ndarray, k: float = 0.3, iters: int = 60) -> np.ndarray:
    """Bisection for mu such that expected_boarded(mu, cap) == boarded (vectorized)."""
    boarded = np.minimum(boarded, cap * 0.9999)
    lo = boarded.copy()
    hi = cap * MAX_DEMAND_MULT
    for _ in range(iters):
        mid = (lo + hi) / 2
        too_low = expected_boarded(mid, cap, k) < boarded
        lo = np.where(too_low, mid, lo)
        hi = np.where(too_low, hi, mid)
    return (lo + hi) / 2


def spill_estimate(segments: pd.DataFrame, airport: str, k: float = 0.3,
                   target_load_factor: float = 0.85) -> dict:
    cur = latest_windows(segments)["current"]
    idx = month_number(segments)
    s = segments[(segments["origin"] == airport) & (segments["service"] == "passenger")
                 & (idx >= cur[0]) & (idx <= cur[1])]
    s = (s.groupby(["year", "month", "dest"])[["departures_performed", "seats", "passengers"]]
         .sum().reset_index())
    s = s[(s["departures_performed"] > 0) & (s["seats"] > 0)]
    if s.empty:
        return {"airport": airport, "error": "no passenger segments in the latest 12 months"}

    cap = (s["seats"] / s["departures_performed"]).to_numpy()
    board = (s["passengers"] / s["departures_performed"]).to_numpy()

    def run(kk: float) -> np.ndarray:
        mu = unconstrained_demand(board, cap, kk)
        return np.maximum(mu - np.minimum(board, cap), 0) * s["departures_performed"].to_numpy()

    central = run(k)
    low, high = run(max(k - 0.1, 0.05)).sum(), run(k + 0.1).sum()
    s = s.assign(spilled=central, load_factor=s["passengers"] / s["seats"])

    pax = s["passengers"].sum()
    spilled = central.sum()
    avg_seats = s["seats"].sum() / s["departures_performed"].sum()
    by_route = (s.groupby("dest").agg(spilled=("spilled", "sum"), passengers=("passengers", "sum"),
                                      seats=("seats", "sum"))
                .assign(load_factor=lambda d: (d["passengers"] / d["seats"]).round(3))
                .sort_values("spilled", ascending=False).head(8))
    by_month = (s.groupby(["year", "month"]).agg(spilled=("spilled", "sum"), passengers=("passengers", "sum"),
                                                seats=("seats", "sum"))
                .assign(load_factor=lambda d: (d["passengers"] / d["seats"]).round(3)).reset_index())
    high_lf_share = float(s.loc[s["load_factor"] >= 0.85, "passengers"].sum() / pax)

    return {
        "airport": airport,
        "window": window_label(cur),
        "passengers_carried": int(pax),
        "spilled_passengers": {"low": int(low), "central": int(spilled), "high": int(high)},
        "spill_rate_pct": round(spilled / (pax + spilled) * 100, 2),
        "extra_departures_needed_per_year": int(round(spilled / (avg_seats * target_load_factor))),
        "share_of_passengers_on_routes_above_85pct_lf": round(high_lf_share * 100, 1),
        "top_routes_by_spill": by_route.round(0).reset_index().to_dict("records"),
        "by_month": by_month.round(0).to_dict("records"),
        "assumptions": {
            "demand_cv_k": k, "band": "k-0.1 to k+0.1",
            "target_load_factor_for_extra_flights": target_load_factor,
            "recapture": "none assumed (some spilled travellers rebook other flights, so this is an upper-leaning estimate)",
            "unit": "route-month averages; within-month day-of-week peaks are not visible in T-100",
        },
    }
