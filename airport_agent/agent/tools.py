"""The tools the LLM can call. They return small JSON-ready dicts: the numbers,
the data period, and any caveats. The LLM explains them but never computes them.
"""
from __future__ import annotations

import inspect
import json

import numpy as np
import pandas as pd
import yaml

from ..config import REFERENCE_DIR
from ..data import airports, faa, ontime, store
from ..scoring.demand import unmet_demand as compute_unmet_demand
from ..scoring.metrics import all_metrics
from ..scoring.routes import route_mix as compute_route_mix
from ..scoring.score import DEFAULT_WEIGHTS, DESCRIPTIONS, MIN_PASSENGERS, breakdown, score_airports


class AirportData:
    """Loads the data once and answers the questions behind each tool."""

    def __init__(self, segments: pd.DataFrame | None = None, delays: pd.DataFrame | None = None):
        self.segments = store.load() if segments is None else segments
        self.metrics = all_metrics(self.segments, ontime.load() if segments is None else delays)
        self.default_scores = score_airports(self.metrics)
        context_file = REFERENCE_DIR / "airport_context.yaml"
        self.context = yaml.safe_load(context_file.read_text()) if context_file.exists() else {}

    def scores(self, weights: dict | None = None) -> pd.DataFrame:
        if not weights:
            return self.default_scores
        return score_airports(self.metrics, weights)

    def summary(self, code: str, scores: pd.DataFrame) -> dict:
        row = scores.loc[code]
        info = airports.lookup(code) or {}
        return {
            "airport": code,
            "name": info.get("name"),
            "state": row["state"],
            "score": row["score"],
            "rank": None if pd.isna(row["rank"]) else f"{int(row['rank'])} of {scores.attrs['ranked_airports']}",
            "score_percentile": _round(row["score_percentile"]),
            "components": {c: _round(row[c]) for c in DEFAULT_WEIGHTS},
            "components_percentile": {c: _round(row[f"{c}_percentile"]) for c in DEFAULT_WEIGHTS},
            "passengers_last_12m": _round(row["passengers"], 0),
            "load_factor_pct": _pct(row["load_factor"]),
            "growth_per_year_since_2019_pct": _pct(row["growth_vs_2019"]),
            "growth_last_year_pct": _pct(row["yoy_growth"]),
            "bigger_planes_than_2019_pct": _pct(row["upgauge_vs_2019"]),
            "nas_arrival_delay_pct": _pct(row["nas_arrival_delay_rate"]),
            "nas_cancelled_pct": _pct(row["nas_cancel_rate"]),
            "weather_disruption_rate_pct": _pct(row["weather_disruption_rate"]),
            "taxi_out_minutes": _round(row["taxi_out_minutes"]),
            "notes": row["notes"] or None,
        }

    def period(self) -> str:
        return self.metrics.attrs["window"]


NATIONWIDE = {"us", "usa", "u.s.", "united states", "all", "national", "nationwide", "america"}


def resolve(airport: str) -> str:
    hit = airports.lookup(airport)
    if not hit:
        raise ValueError(f"Unknown airport '{airport}'. Use a code like SFO or a city name.")
    return hit["iata"]


# ---- tools -------------------------------------------------------------------

def rank_airports(data: AirportData, region: str | None = None, airports_list: list[str] | None = None,
                  weights: dict | None = None, top_n: int = 5) -> dict:
    scores = data.scores(weights)
    eligible = scores[scores["eligible"]]
    if region and region.strip().lower() in NATIONWIDE:
        region = None
    if airports_list:
        codes = [resolve(a) for a in airports_list]
        picked = scores.loc[[c for c in codes if c in scores.index]]
    elif region:
        picked = eligible[eligible["state"].isin(airports.states_for(region))]
    else:
        picked = eligible
    too_small = [c for c in picked.index if not scores.loc[c, "eligible"]]
    matching = picked[picked["eligible"]].sort_values("score", ascending=False)
    picked = matching.head(top_n)
    # If the last shown airport is tied with ones that didn't fit, say how many share that score.
    tied = int((matching["score"] == picked["score"].iloc[-1]).sum()) if len(picked) else 0
    tied_beyond = len(matching) > len(picked) and tied > (picked["score"] == picked["score"].iloc[-1]).sum()
    return {
        "scope": region or airports_list or "all US airports",
        "period": data.period(),
        "weights": {k: round(v, 2) for k, v in scores.attrs["weights"].items()},
        "only_ranks_airports_with_at_least": f"{MIN_PASSENGERS:,} passengers a year",
        "total_matching_airports": len(matching),
        "airports_tied_at_cutoff": tied if tied_beyond else None,
        "results": [data.summary(c, scores) for c in picked.index],
        # Asked for by name but too small to rank, shown apart so they don't push out ranked ones.
        "not_ranked_too_small": [data.summary(c, scores) for c in too_small] or None,
    }


def busiest_airports(data: AirportData, by: str = "passengers", region: str | None = None, top_n: int = 10) -> dict:
    if by not in ("passengers", "departures"):
        raise ValueError("by must be 'passengers' or 'departures'")
    m = data.metrics
    if region and region.strip().lower() not in NATIONWIDE:
        m = m[m["state"].isin(airports.states_for(region))]
    top = m.sort_values(by, ascending=False).head(top_n)
    scores = data.default_scores
    return {
        "period": data.period(),
        "sorted_by": f"{by} in the last 12 months (departing passenger flights)",
        "results": [{"airport": code, "name": (airports.lookup(code) or {}).get("name"), "state": row["state"],
                     "passengers": _round(row["passengers"], 0), "departures": _round(row["departures"], 0),
                     "opportunity_score": scores.loc[code, "score"],
                     "opportunity_rank": None if pd.isna(scores.loc[code, "rank"])
                     else f"{int(scores.loc[code, 'rank'])} of {scores.attrs['ranked_airports']}"}
                    for code, row in top.iterrows()],
    }


def airport_profile(data: AirportData, airport: str, weights: dict | None = None) -> dict:
    code = resolve(airport)
    scores = data.scores(weights)
    if code not in scores.index:
        return {"airport": code, "error": "no passenger flights from this airport in the last 12 months"}
    result = data.summary(code, scores)
    result["score_breakdown"] = breakdown(scores.loc[code], scores.attrs["weights"])
    result["context"] = data.context.get(code, [])
    result["period"] = data.period()
    return result


def compare_airports(data: AirportData, airports_list: list[str], weights: dict | None = None) -> dict:
    codes = [resolve(a) for a in airports_list]
    scores = data.scores(weights)
    return {
        "period": data.period(),
        "airports": [data.summary(c, scores) for c in codes if c in scores.index],
        "context": {c: data.context[c] for c in codes if c in data.context},
        "how_to_read": "nas_arrival_delay_pct = share of arrivals delayed by airport/airspace traffic; "
                       "nas_cancelled_pct = share of departures cancelled for the same reason; "
                       "weather_disruption_rate_pct = weather delays plus weather cancellations, an index; "
                       "taxi_out_minutes = average time from gate to takeoff.",
    }


def route_mix(data: AirportData, airport: str, long_haul_miles: float = 3000) -> dict:
    code = resolve(airport)
    result = compute_route_mix(data.segments, code, long_haul_min=long_haul_miles)
    result["source"] = "BTS T-100 Segment data, all US and foreign airlines"
    result["context"] = data.context.get(code, [])
    return result


def unmet_demand(data: AirportData, airport: str) -> dict:
    code = resolve(airport)
    result = compute_unmet_demand(data.segments, code)
    result["source"] = "BTS T-100 Segment data, spill model computed by this tool"
    result["context"] = data.context.get(code, [])
    return result


def live_status(data: AirportData, airports_list: list[str]) -> dict:
    return faa.status_for([resolve(a) for a in airports_list])


def methodology(data: AirportData) -> dict:
    return {
        "score": "0-100, weighted sum of the components below",
        "weights": DEFAULT_WEIGHTS,
        "components": DESCRIPTIONS,
        "ranked_airports": f"US airports with at least {MIN_PASSENGERS:,} passengers a year",
        "period": data.period(),
        "data_sources": ["BTS T-100 Segment (all carriers): passengers, seats, routes",
                         "BTS On-Time Performance: delays by cause (large US airlines, domestic flights)",
                         "FAA airport status: live delays (not used in the score)",
                         "OurAirports: airport names and states"],
        "limitations": [
            "No data on gates, terminal size or runway capacity; pressure is inferred from load factors and delays.",
            "Monthly totals hide daily and hourly peaks.",
            "BTS counts ordinary weather (like fog) as traffic delays; only severe weather is 'weather'.",
            "The score shows where demand presses on capacity, not construction cost or deal availability.",
        ],
    }


# ---- what the LLM sees -------------------------------------------------------

_AIRPORTS = {"type": "array", "items": {"type": "string"}, "description": "Airport codes or city names, e.g. ['LAX', 'Santa Ana']"}
_WEIGHTS = {"type": "object", "description": "Optional: set a component's share of the score, e.g. "
            "{\"demand_growth\": 0.5} makes growth 50%; the other components share the rest.",
            "properties": {k: {"type": "number"} for k in DEFAULT_WEIGHTS}}

TOOLS = {
    "rank_airports": (rank_airports, "Rank airports by expansion opportunity score in a region or a given list. "
                      "Use for 'which airports are good candidates' questions.", {
        "region": {"type": "string", "description": "e.g. 'new england', 'pacific', 'california', or a state code "
                   "like 'TX'. Leave out for the whole US."},
        "airports_list": _AIRPORTS, "weights": _WEIGHTS,
        "top_n": {"type": "integer", "description": "how many to return, default 5"}}, []),
    "busiest_airports": (busiest_airports, "The airports with the most passengers or flights. Use for traffic "
                         "questions ('where are the most flights'). Busiest is not the same as best investment.", {
        "by": {"type": "string", "enum": ["passengers", "departures"]},
        "region": {"type": "string", "description": "optional region or state code; leave out for the whole US"},
        "top_n": {"type": "integer", "description": "default 10"}}, []),
    "airport_profile": (airport_profile, "Full breakdown of one airport: score, each component, metrics and known context.", {
        "airport": {"type": "string"}, "weights": _WEIGHTS}, ["airport"]),
    "compare_airports": (compare_airports, "Compare several airports side by side, including congestion and delays.", {
        "airports_list": _AIRPORTS, "weights": _WEIGHTS}, ["airports_list"]),
    "route_mix": (route_mix, "Share of an airport's flights that are short, medium or long haul, "
                  "for passenger and cargo flights separately.", {
        "airport": {"type": "string"},
        "long_haul_miles": {"type": "number", "description": "Only set this if the user's question contains "
                            "a number of miles. Leave it out otherwise."}}, ["airport"]),
    "unmet_demand": (unmet_demand, "Estimate passengers turned away because flights were full (spill model), "
                     "with the routes and months where it happens most.", {
        "airport": {"type": "string"}}, ["airport"]),
    "live_status": (live_status, "Current FAA delays, ground stops and ground delay programs. A live snapshot.", {
        "airports_list": _AIRPORTS}, ["airports_list"]),
    "methodology": (methodology, "How the score works, its data sources and its limitations.", {}, []),
}


def _optional(spec: dict) -> dict:
    # Models often send null for optional arguments, and some providers reject that unless allowed.
    return {**spec, "type": [spec["type"], "null"]} if isinstance(spec.get("type"), str) else spec


def tool_specs() -> list[dict]:
    return [{"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "required": required,
                       "properties": {k: v if k in required else _optional(v) for k, v in params.items()}}}}
        for name, (_, description, params, required) in TOOLS.items()]


def run_tool(data: AirportData, name: str, arguments: str) -> dict:
    if name not in TOOLS:
        return {"error": f"unknown tool {name}"}
    try:
        func = TOOLS[name][0]
        args = json.loads(arguments or "{}")
        # Smaller models sometimes send junk arguments; drop anything the tool doesn't take.
        accepted = set(inspect.signature(func).parameters) - {"data"}
        # null means "not set", so the tool's default applies.
        return func(data, **{k: v for k, v in args.items() if k in accepted and v is not None})
    except Exception as e:
        # Send the error back to the model so it can fix its call or explain the problem.
        return {"error": f"{type(e).__name__}: {e}"}


def _round(value, digits: int = 1):
    if value is None or pd.isna(value):
        return None
    return round(float(value), digits) if digits else int(round(float(value)))


def _pct(value):
    return None if value is None or pd.isna(value) else round(float(value) * 100, 1)


def to_json(result: dict) -> str:
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if np.isnan(o) else float(o)
        return str(o)
    return json.dumps(result, default=default)
