import numpy as np
import pandas as pd
import pytest

from airport_agent.scoring.demand import expected_boarded, solve_demand, unmet_demand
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


def test_given_weight_is_kept_and_rest_share_the_remainder():
    w = normalize_weights({"demand_growth": 0.6})
    assert w["demand_growth"] == pytest.approx(0.6)
    assert sum(w.values()) == pytest.approx(1)
    # the others keep their relative proportions
    assert w["capacity_pressure"] / w["congestion"] == pytest.approx(0.35 / 0.15)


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
    assert r["passenger_flights"]["share_pct"]["long"] < r["all_flights"]["share_pct"]["long"]
    assert r["cargo_flights"]["share_pct"]["long"] == 100.0


def test_spill_model_inverts_correctly():
    demand = np.array([100.0, 150.0, 200.0])
    seats = np.array([180.0, 180.0, 180.0])
    boarded = expected_boarded(demand, seats, 0.3)
    assert solve_demand(boarded, seats, 0.3) == pytest.approx(demand, rel=1e-3)


def test_fuller_airport_has_more_unmet_demand():
    hot = unmet_demand(SEG, "HOT")
    cold = unmet_demand(SEG, "COLD")
    assert hot["unmet_share_of_demand_pct"] > cold["unmet_share_of_demand_pct"]
    band = hot["unmet_passengers"]
    assert band["low_k0.2"] <= band["central"] <= band["high_k0.4"]


def test_weather_counts_against_an_airport():
    s = score_airports(METRICS)
    assert s.loc["COLD", "weather_resilience"] < s.loc["HOT", "weather_resilience"]
    assert s.loc["HOT", "congestion"] > s.loc["COLD", "congestion"]


def test_scoring_works_without_ontime_data():
    s = score_airports(all_metrics(SEG, None))
    assert s["score"].notna().all()


def test_renamed_airport_codes_merge_in_delay_data(tmp_path, monkeypatch):
    from airport_agent.data import ontime
    old = make_ontime()
    old = old[old["airport"] == old["airport"].iloc[0]].assign(airport="PBI")
    new = old.assign(airport="DJT", month=old["month"] + 12)
    path = tmp_path / "ontime.parquet"
    pd.concat([old, new]).to_parquet(path, index=False)
    monkeypatch.setattr(ontime, "SUMMARY", path)
    loaded = ontime.load()
    assert set(loaded["airport"]) == {"DJT"} and len(loaded) == 24


def test_weights_sent_as_percentages():
    assert normalize_weights({"demand_growth": 60}) == normalize_weights({"demand_growth": 0.6})
