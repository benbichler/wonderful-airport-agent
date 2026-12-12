"""Haul-length mix of an airport's departures."""
from __future__ import annotations

import pandas as pd

from .metrics import latest_windows, month_number, window_label

# Statute miles. 3,000 mi is roughly a 6+ hour flight, a common long-haul cut-off.
SHORT_HAUL_MAX = 800
LONG_HAUL_MIN = 3000


def route_mix(segments: pd.DataFrame, airport: str, long_haul_min: float = LONG_HAUL_MIN,
              short_haul_max: float = SHORT_HAUL_MAX) -> dict:
    window = latest_windows(segments)["current"]
    months = month_number(segments)
    out = segments[(segments["origin"] == airport) & months.between(*window)]
    if out.empty:
        return {"airport": airport, "error": "no departures in the last 12 months"}

    band = pd.cut(out["distance_mi"], [0, short_haul_max, long_haul_min, float("inf")],
                  labels=["short", "medium", "long"], right=False)
    out = out.assign(band=band)

    result = {
        "airport": airport,
        "period": window_label(window),
        "definition": f"long haul = {long_haul_min:,.0f}+ miles, short haul = under {short_haul_max:,.0f} miles",
    }
    # Report passenger and cargo flights separately: at cargo hubs they tell very different stories.
    for name, part in [("all_flights", out), ("passenger_flights", out[out["service"] == "passenger"]),
                       ("cargo_flights", out[out["service"] == "cargo"])]:
        deps = part.groupby("band", observed=False)["departures_performed"].sum()
        total = deps.sum()
        result[name] = {
            "departures": int(total),
            "share_pct": {b: round(deps[b] / total * 100, 1) if total else None for b in deps.index},
        }

    shares = {k: result[k]["share_pct"]["long"] for k in ("passenger_flights", "cargo_flights", "all_flights")}
    result["headline"] = (
        f"Long-haul ({long_haul_min:,.0f}+ miles) share of departures: {shares['passenger_flights']}% of "
        f"passenger flights, {shares['cargo_flights']}% of cargo flights, {shares['all_flights']}% of all flights.")

    top = (out[out["band"] == "long"]
           .groupby(["dest", "service"])
           .agg(departures=("departures_performed", "sum"), miles=("distance_mi", "max"))
           .sort_values("departures", ascending=False)
           .head(8)
           .reset_index())
    result["top_long_haul_routes"] = [
        {"dest": r.dest, "service": r.service, "departures": int(r.departures), "miles": int(r.miles)}
        for r in top.itertuples()
    ]
    return result
