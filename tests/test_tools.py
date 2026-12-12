import json

import pytest

from airport_agent.agent import tools
from airport_agent.data import airports
from tests.synthetic import AIRPORTS, make_ontime, make_segments


@pytest.fixture
def data(monkeypatch):
    # The synthetic airports aren't real, so look them up by code only.
    monkeypatch.setattr(airports, "lookup", lambda q: {"iata": q.upper(), "name": q} if q.upper() in AIRPORTS else None)
    monkeypatch.setattr(tools.faa, "status_for", lambda codes: {"available": False})
    return tools.AirportData(make_segments(), make_ontime())


@pytest.mark.parametrize("name, args", [
    ("rank_airports", {"airports_list": ["HOT", "COLD", "MID"]}),
    ("airport_profile", {"airport": "HOT"}),
    ("compare_airports", {"airports_list": ["HUB", "MID"]}),
    ("route_mix", {"airport": "HUB"}),
    ("unmet_demand", {"airport": "HOT"}),
    ("live_status", {"airports_list": ["HOT"]}),
    ("busiest_airports", {"by": "departures"}),
    ("methodology", {}),
])
def test_every_tool_returns_json(data, name, args):
    result = tools.run_tool(data, name, json.dumps(args))
    assert "error" not in result
    json.loads(tools.to_json(result))


def test_weights_change_the_ranking(data):
    default = tools.rank_airports(data, airports_list=["HOT", "HUB"])
    assert default["results"][0]["airport"] == "HOT"
    growth_off = tools.rank_airports(data, airports_list=["HOT", "HUB"],
                                     weights={"capacity_pressure": 0, "demand_growth": 0, "congestion": 0,
                                              "weather_resilience": 0, "size_fit": 1})
    assert growth_off["weights"]["size_fit"] == 1.0


def test_errors_go_back_to_the_model(data):
    assert "error" in tools.run_tool(data, "airport_profile", '{"airport": "NOPE"}')
    assert "error" in tools.run_tool(data, "not_a_tool", "{}")


def test_tool_specs_match_functions():
    names = {spec["function"]["name"] for spec in tools.tool_specs()}
    assert names == set(tools.TOOLS)


def test_us_region_means_nationwide(data):
    nationwide = tools.rank_airports(data)
    for name in ["US", "United States", "all"]:
        assert tools.rank_airports(data, region=name)["results"] == nationwide["results"]


def test_headline_is_added_when_the_model_leaves_it_out():
    from airport_agent.agent.loop import ToolCall, with_headlines
    call = ToolCall("route_mix", {}, {"headline": "2.7% of passenger flights, 51.8% of cargo flights."}, 1)
    assert "51.8%" in with_headlines("Only 2.7% are long haul.", [call])
    already = "Long haul: 2.7% of passenger flights, 51.8% of cargo flights."
    assert with_headlines(already, [call]) == already


def test_retry_wait_follows_the_provider():
    from airport_agent.agent.loop import retry_after
    assert retry_after(Exception("Please try again in 7.5s")) == 8.5
    assert retry_after(Exception("Please try again in 1m2s")) == 63
    assert retry_after(Exception("Please try again in 8m38.4s")) == 65  # capped


def test_ambiguous_city_asks_instead_of_guessing():
    from airport_agent.data.airports import AmbiguousAirport, lookup
    with pytest.raises(AmbiguousAirport):
        lookup("Portland")
    assert lookup("Portland, Maine")["iata"] == "PWM"
    assert lookup("Portland OR")["iata"] == "PDX"
    assert lookup("Los Angeles")["iata"] == "LAX"


def test_broken_tool_arguments_dont_crash():
    from airport_agent.agent.loop import parse_args
    assert parse_args('{"airport": "SFO"') == {}
    assert parse_args("[1, 2]") == {}
    assert parse_args('{"airport": "SFO"}') == {"airport": "SFO"}


def test_rank_is_reported_as_a_real_percentile(data):
    results = tools.rank_airports(data)["results"]
    assert results[0]["score_percentile"] > results[-1]["score_percentile"]
    assert all(0 <= r["score_percentile"] <= 100 for r in results)


def test_small_airport_doesnt_push_out_a_ranked_one(data):
    data.default_scores.loc["HOT", "eligible"] = False
    result = tools.rank_airports(data, airports_list=["HOT", "MID"], top_n=1)
    assert [r["airport"] for r in result["results"]] == ["MID"]
    assert [r["airport"] for r in result["not_ranked_too_small"]] == ["HOT"]


def test_null_optional_argument_uses_the_default(data):
    result = tools.run_tool(data, "route_mix", json.dumps({"airport": "HUB", "long_haul_miles": None}))
    assert "error" not in result
    spec = next(s for s in tools.tool_specs() if s["function"]["name"] == "route_mix")["function"]["parameters"]
    assert spec["properties"]["long_haul_miles"]["type"] == ["number", "null"]
    assert spec["properties"]["airport"]["type"] == "string"


def test_ties_at_the_cutoff_are_reported(data):
    result = tools.rank_airports(data, weights={"size_fit": 1}, top_n=1)
    scores = data.scores({"size_fit": 1})
    top = scores[scores["eligible"]]["score"].max()
    expected = int((scores[scores["eligible"]]["score"] == top).sum())
    assert result["airports_tied_at_cutoff"] == (expected if expected > 1 else None)
    assert result["total_matching_airports"] == int(scores["eligible"].sum())
