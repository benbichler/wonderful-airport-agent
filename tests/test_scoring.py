import numpy as np
import pytest

from airport_agent.scoring.demand import expected_boarded, spill_estimate, unconstrained_demand
from airport_agent.scoring.metrics import airport_metrics, all_metrics
from airport_agent.scoring.routes import route_mix
from airport_agent.scoring.score import breakdown, normalize_weights, score_airports, size_fit
from tests.synthetic import make_ontime, make_segments

SEG = make_segments()
METRICS = all_metrics(SEG, make_ontime())


def test_metrics_recover_known_inputs():
    m = airport_metrics(SEG)
    assert m.loc["HOT", "load_factor"] == pytest.approx(0.90, abs=1e-6)
    assert m.loc["HOT", "yoy_growth"] == pytest.approx(0.06, abs=1e-6)
    assert m.loc["COLD", "growth_vs_2019"] == pytest.approx(-0.03, abs=1e-3)
    assert m.loc["HOT", "taxi_minutes_per_flight"] > m.loc["COLD", "taxi_minutes_per_flight"]


def test_ranking_order_is_intuitive():
    s = score_airports(METRICS)
    assert s.index[0] == "HOT"
    assert s.index[-1] == "COLD"
    assert s["score"].between(0, 100).all()


def test_weights_change_ranking():
    m = METRICS
    size_only = score_airports(m, {"capacity_pressure": 0, "demand_growth": 0, "size_fit": 1, "congestion": 0, "weather_resilience": 0})
    assert size_only.loc["HUB", "score"] == 100  # 10.8M a year sits in the sweet spot


def test_size_fit_curve():
    import pandas as pd
    fit = size_fit(pd.Series([300_000, 750_000, 5_000_000, 21_000_000, 50_000_000]))
    assert list(fit) == [0, fit[1], 100, fit[3], 0]
    assert 0 < fit[1] < 100 and 0 < fit[3] < 100


def test_weights_validation():
    assert sum(normalize_weights({"size_fit": 2}).values()) == pytest.approx(1)
    with pytest.raises(ValueError):
        normalize_weights({"vibes": 1})
    with pytest.raises(ValueError):
        normalize_weights({"size_fit": -1})


def test_explanation_points_sum_to_score():
    s = score_airports(METRICS)
    row = s.loc["MID"]
    parts = breakdown(row, s.attrs["weights"])
    assert sum(p["points"] for p in parts) == pytest.approx(row["score"], abs=0.3)


def test_route_mix_separates_cargo():
    r = route_mix(SEG, "HUB")
    assert r["passenger_only"]["share_of_departures"]["long_haul"] < r["all_service"]["share_of_departures"]["long_haul"]
    assert r["cargo_only"]["share_of_departures"]["long_haul"] == 100.0


def test_spill_model_inverts_correctly():
    mu = np.array([100.0, 150.0, 200.0])
    cap = np.array([180.0, 180.0, 180.0])
    boarded = expected_boarded(mu, cap, 0.3)
    assert unconstrained_demand(boarded, cap, 0.3) == pytest.approx(mu, rel=1e-3)


def test_spill_higher_when_fuller():
    hot = spill_estimate(SEG, "HOT")["spill_rate_pct"]
    cold = spill_estimate(SEG, "COLD")["spill_rate_pct"]
    assert hot > cold
    band = spill_estimate(SEG, "HOT")["spilled_passengers"]
    assert band["low"] <= band["central"] <= band["high"]


def test_weather_counts_against_an_airport():
    s = score_airports(METRICS)
    assert s.loc["COLD", "weather_resilience"] < s.loc["HOT", "weather_resilience"]
    assert s.loc["HOT", "congestion"] > s.loc["COLD", "congestion"]


def test_scoring_works_without_ontime_data():
    s = score_airports(all_metrics(SEG, None))
    assert s["score"].notna().all()
