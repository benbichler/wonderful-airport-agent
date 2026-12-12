"""Route mix: haul-length distribution of an airport's departures."""
from __future__ import annotations

import pandas as pd

from .metrics import latest_windows, month_number, window_label

# Statute miles. Long-haul >= 3,000 mi is roughly a 6+ hour flight, a common
# industry cut-off. Adjustable per question.
DEFAULT_BANDS = {"short_haul": (0, 800), "medium_haul": (800, 3000), "long_haul": (3000, float("inf"))}


def route_mix(segments: pd.DataFrame, airport: str, long_haul_mi: float = 3000,
              short_haul_mi: float = 800) -> dict:
    """Share of an airport's outbound departures, seats and passengers by haul band,
    split by passenger vs all-cargo service, over the latest 12 months."""
    cur = latest_windows(segments)["current"]
    idx = month_number(segments)
    s = segments[(segments["origin"] == airport) & (idx >= cur[0]) & (idx <= cur[1])]
    if s.empty:
        return {"airport": airport, "error": "no outbound segments in the latest 12 months"}

    bands = {"short_haul": (0, short_haul_mi), "medium_haul": (short_haul_mi, long_haul_mi),
             "long_haul": (long_haul_mi, float("inf"))}
    s = s.assign(band=pd.cut(s["distance_mi"], bins=[b[0] for b in bands.values()] + [float("inf")],
                             labels=list(bands), right=False))

    def shares(df: pd.DataFrame) -> dict:
        tot = df["departures_performed"].sum()
        g = df.groupby("band", observed=False)[["departures_performed", "seats", "passengers"]].sum()
        return {
            "departures": int(tot),
            "share_of_departures": {b: _pct(g.loc[b, "departures_performed"], tot) for b in bands},
            "share_of_seats": {b: _pct(g.loc[b, "seats"], g["seats"].sum()) for b in bands},
            "share_of_passengers": {b: _pct(g.loc[b, "passengers"], g["passengers"].sum()) for b in bands},
        }

    long_routes = (s[s["band"] == "long_haul"]
                   .groupby(["dest", "service"])
                   .agg(departures=("departures_performed", "sum"), distance_mi=("distance_mi", "max"))
                   .sort_values("departures", ascending=False).head(10).reset_index())

    return {
        "airport": airport,
        "window": window_label(cur),
        "bands_miles": {k: [v[0], None if v[1] == float("inf") else v[1]] for k, v in bands.items()},
        "all_service": shares(s),
        "passenger_only": shares(s[s["service"] == "passenger"]),
        "cargo_only": shares(s[s["service"] == "cargo"]),
        "top_long_haul_routes": long_routes.to_dict("records"),
    }


def _pct(a, b) -> float | None:
    return None if not b else round(float(a) / float(b) * 100, 1)
