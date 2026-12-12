"""Expansion Opportunity Score: a deterministic 0-100 ranking of US airports.

Each component is 0-100: the average of its metrics' percentiles against US
airports above the size floor. Size fit is a fixed curve that favors mid-size
airports with room to grow. The real percentile of each component and of the
final score is computed separately, since an average of percentiles isn't one.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_PASSENGERS = 500_000

DEFAULT_WEIGHTS = {
    "capacity_pressure": 0.35,
    "demand_growth": 0.25,
    "congestion": 0.15,
    "size_fit": 0.15,
    "weather_resilience": 0.10,
}

# component -> metrics that feed it, and whether a higher value means a better opportunity
COMPONENT_METRICS = {
    "capacity_pressure": [("load_factor", True), ("upgauge_vs_2019", True)],
    "demand_growth": [("growth_vs_2019", True), ("yoy_growth", True)],
    # Delays caused by traffic volume are something expansion can fix...
    "congestion": [("nas_delay_rate", True), ("taxi_out_minutes", True)],
    # ...delays caused by severe weather are not, so they count against an airport.
    "weather_resilience": [("weather_disruption_rate", False)],
}

DESCRIPTIONS = {
    "capacity_pressure": "How full the planes are, and whether airlines fly bigger planes than in 2019.",
    "demand_growth": "Passenger growth per year since 2019, and over the last year.",
    "congestion": "Delays caused by airport and airspace traffic (BTS 'NAS' delays), and average taxi-out time.",
    "size_fit": "Full marks for 1M-15M passengers a year, lower for very small or very large airports.",
    "weather_resilience": "How rarely severe weather delays or cancels flights. Expansion can't fix weather.",
}

# Size fit curve, in passengers per year.
SIZE_RAMP_UP = (500_000, 1_000_000)
SIZE_RAMP_DOWN = (15_000_000, 30_000_000)


def normalize_weights(weights: dict | None) -> dict[str, float]:
    """Weights the user sets are kept as given; the other components share
    what's left in their default proportions. {"demand_growth": 0.6} means
    growth is 60% of the score. If the given weights add up to more than 1,
    or every component is given, everything is rescaled to sum to 1.
    """
    if not weights:
        return dict(DEFAULT_WEIGHTS)
    unknown = set(weights) - set(DEFAULT_WEIGHTS)
    if unknown:
        raise ValueError(f"Unknown components {sorted(unknown)}, expected some of {sorted(DEFAULT_WEIGHTS)}")
    given = {k: float(v) for k, v in weights.items()}
    if any(v < 0 for v in given.values()):
        raise ValueError("Weights can't be negative")
    if any(v > 1 for v in given.values()):
        given = {k: v / 100 for k, v in given.items()}  # sent as percentages, 60 means 0.6

    rest = {k: v for k, v in DEFAULT_WEIGHTS.items() if k not in given}
    given_total = sum(given.values())
    if rest and given_total <= 1:
        scale = (1 - given_total) / sum(rest.values())
        return {k: given.get(k, DEFAULT_WEIGHTS[k] * scale) for k in DEFAULT_WEIGHTS}

    w = {k: given.get(k, 0.0) for k in DEFAULT_WEIGHTS}
    total = sum(w.values())
    if total == 0:
        raise ValueError("At least one weight must be positive")
    return {k: v / total for k, v in w.items()}


def size_fit(passengers: pd.Series) -> pd.Series:
    # Linear on a log scale, so going 0.5M -> 1M counts as much as 15M -> 30M.
    x = np.log10(passengers.clip(lower=1))
    up_lo, up_hi = np.log10(SIZE_RAMP_UP)
    down_lo, down_hi = np.log10(SIZE_RAMP_DOWN)
    rising = (x - up_lo) / (up_hi - up_lo)
    falling = (down_hi - x) / (down_hi - down_lo)
    return (np.minimum(rising, falling).clip(0, 1) * 100).round(1)


def percentile(values: pd.Series, reference: pd.Series) -> pd.Series:
    """Share of the reference airports each value beats, 0-100."""
    ref = np.sort(reference.dropna().to_numpy())
    if len(ref) == 0:
        return pd.Series(np.nan, index=values.index)
    v = values.to_numpy(dtype=float)
    below = np.searchsorted(ref, v, side="left")
    ties = np.searchsorted(ref, v, side="right") - below
    pct = (below + ties / 2) / len(ref) * 100
    return pd.Series(np.where(np.isnan(v), np.nan, pct), index=values.index).round(1)


def score_airports(metrics: pd.DataFrame, weights: dict | None = None) -> pd.DataFrame:
    weights = normalize_weights(weights)
    s = metrics.copy()
    ranked = s[s["passengers"] >= MIN_PASSENGERS]

    for component, metric_list in COMPONENT_METRICS.items():
        cols = []
        for name, higher_is_better in metric_list:
            pct = percentile(s[name], ranked[name])
            s[f"pct_{name}"] = pct if higher_is_better else 100 - pct
            cols.append(f"pct_{name}")
        # A missing metric shouldn't zero the component, so average what we have.
        s[component] = s[cols].mean(axis=1)
    s["size_fit"] = size_fit(s["passengers"])

    # A missing component counts as average (50) rather than zero.
    s["score"] = sum(s[c].fillna(50) * w for c, w in weights.items()).round(1)
    s["eligible"] = s["passengers"] >= MIN_PASSENGERS
    s["rank"] = s["score"].where(s["eligible"]).rank(ascending=False, method="min")
    # A score of 58 doesn't mean "beats 58% of airports", so work that out separately.
    eligible = s[s["eligible"]]
    for c in [*weights, "score"]:
        s[f"{c}_percentile"] = percentile(s[c], eligible[c])
    s["notes"] = s.apply(_notes, axis=1)

    s.attrs.update(metrics.attrs, weights=weights, ranked_airports=len(ranked))
    return s.sort_values("score", ascending=False)


def breakdown(row: pd.Series, weights: dict[str, float]) -> list[dict]:
    """How many points each component contributed to an airport's score."""
    parts = []
    for component, weight in weights.items():
        value = row[component]
        parts.append({
            "component": component,
            "weight": round(weight, 2),
            "value": None if pd.isna(value) else round(float(value), 1),
            "points": round((50 if pd.isna(value) else float(value)) * weight, 1),
            "meaning": DESCRIPTIONS[component],
        })
    return parts


def _notes(row: pd.Series) -> str:
    notes = []
    if not row["eligible"]:
        notes.append(f"under {MIN_PASSENGERS:,} passengers a year, not ranked")
    if row["new_market"]:
        notes.append("new market with little 2019 traffic, so it isn't compared to 2019")
    if pd.isna(row.get("nas_delay_rate")):
        notes.append("no on-time data (no large US airline flights here), delay components set to average")
    if row["cargo_share"] > 0.3:
        notes.append("cargo-heavy airport, passenger metrics understate activity")
    return "; ".join(notes)
