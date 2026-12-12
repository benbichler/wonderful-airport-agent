from types import SimpleNamespace

from evals.checks import content_problems, tool_problems, ungrounded_numbers


def test_numbers_from_tools_are_grounded():
    results = [{"unmet": 2650894, "share_pct": 9.08, "flights": 18139, "period": "2025-10 to 2026-09"}]
    answer = "About 2.65 million passengers (≈ 9 %), about 18,100 extra flights, data for 2025-10 to 2026-09."
    assert ungrounded_numbers(answer, results) == []


def test_made_up_numbers_are_caught():
    results = [{"lax_taxi": 18.3, "sna_taxi": 16.1}]
    assert ungrounded_numbers("LAX planes wait 2.2 minutes longer", results) == ["2.2"]
    assert ungrounded_numbers("Denver's load factor is probably around 84.5%", results) == ["84.5"]


def test_tool_arguments_are_matched_loosely():
    calls = [SimpleNamespace(name="compare_airports", arguments={"airports_list": ["Los Angeles", "SNA"]})]
    assert tool_problems([{"name": "compare_airports", "args": {"airports_list": ["LAX", "SNA"]}}], calls) == []
    assert tool_problems([{"name": "route_mix"}], calls)


def test_content_checks():
    case = {"include": ["29.1", ["cargo", "freight"]], "exclude": ["$"], "table": True}
    assert content_problems(case, "| a |\n|---|\n29.1% overall, mostly freight") == []
    assert len(content_problems(case, "It costs $5M")) == 4
    assert content_problems({"hebrew": True}, "PWM הוא השדה הכי טוב באזור") == []
    assert content_problems({"hebrew": True}, "PWM is the best") == ["expected an answer in Hebrew"]
