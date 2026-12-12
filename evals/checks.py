"""Checks run on each agent answer. Each returns a list of problems (empty = passed)."""
from __future__ import annotations

import re

from airport_agent.agent.prompts import SYSTEM_PROMPT
from airport_agent.data import airports

SPACES = "\u202f\u00a0\u2009"  # narrow, no-break and thin spaces, used as thousands separators
NUMBER = re.compile(
    rf"(?<![\w.\-/])(\d{{1,3}}(?:[,{SPACES}]\d{{3}})+|\d+(?:\.\d+)?)"
    rf"(?:[\s{SPACES}]*(million|billion|bn|M|B|k|K|מיליון|מיליארד|אלף)(?![A-Za-z]))?(?![\w\-/])")
# "0.88-5.86 million": the unit after a range applies to both ends
RANGE = re.compile(rf"(\d+(?:\.\d+)?)\s*[-\u2010\u2011\u2013]\s*(\d+(?:\.\d+)?)[\s{SPACES}]*(million|billion|bn|M|B|k|K|מיליון)(?![A-Za-z])")
MULTIPLIERS = {"million": 1e6, "m": 1e6, "billion": 1e9, "bn": 1e9, "b": 1e9, "k": 1e3,
               "מיליון": 1e6, "מיליארד": 1e9, "אלף": 1e3}

# Numbers that can appear in a good answer without coming from a tool result:
# small counts ("top 5"), the score's fixed settings, and percent forms of the weights.
ALLOWED = {12, 15, 24, 30, 50, 100, 150, 500, 800, 1000, 3000, 85, 35, 25, 10, 0.2, 0.3, 0.4,
           500_000, 1e6, 15e6, 30e6}  # size floor and the size-fit sweet spot


def numbers_in(text: str) -> list[tuple[float, int, str]]:
    """(value, decimals, original text) for every number in the text, with million/k applied."""
    found = []
    text = RANGE.sub(lambda m: f"{m.group(1)} {m.group(3)} to {m.group(2)} {m.group(3)}", text)
    text = re.sub(r"(\d)[x×](?![A-Za-z])", r"\1 ", text)  # "1.6x seats"
    for match in NUMBER.finditer(text):
        raw, unit = match.group(1), (match.group(2) or "").lower()
        digits = re.sub(f"[,{SPACES}]", "", raw)
        decimals = len(digits.split(".")[1]) if "." in digits else 0
        found.append((float(digits) * MULTIPLIERS.get(unit, 1), decimals, match.group(0)))
    return found


def tool_numbers(results: list) -> list[float]:
    """Every number inside the tool results, including ones written inside strings."""
    values = []

    def walk(x):
        if isinstance(x, bool):
            return
        if isinstance(x, (int, float)):
            values.append(float(x))
        elif isinstance(x, str):
            values.extend(v for v, _, _ in numbers_in(x))
        elif isinstance(x, dict):
            for k, v in x.items():
                walk(k)
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(results)
    walk(SYSTEM_PROMPT)  # examples in the instructions, like "80 means better than 80%"
    # Weights come as fractions (0.35) and are usually written as percentages, and a
    # percentile of 32 can fairly be described as "below 68% of airports".
    values += [abs(v) for v in values if v < 0]  # "-0.7%" is matched as 0.7
    return values + [v * 100 for v in values if 0 < v < 1] + [100 - v for v in values if 0 < v < 100]


def ungrounded_numbers(answer: str, results: list, question: str = "") -> list[str]:
    known = tool_numbers(results)
    from_question = {v for v, _, _ in numbers_in(question)}
    problems = []
    for value, decimals, text in numbers_in(answer):
        if value <= 10 and decimals == 0 or 2000 <= value <= 2030 and decimals == 0:
            continue  # small counts and years
        if value in ALLOWED or value in from_question:
            continue
        # Whole numbers get a little slack, so 80.8 written as "80-90%" isn't flagged.
        tolerance = 1.0 if decimals == 0 else 0.5 * 10 ** -decimals
        if "million" in text.lower() or text.rstrip().endswith("M"):
            tolerance *= 1e6
        elif text.rstrip()[-1:] in ("k", "K") or text.rstrip().endswith("אלף"):
            tolerance *= 1e3  # "18k" for 18,139
        if value >= 1000:
            tolerance = max(tolerance, value * 0.005)  # "18,100" for 18,139 is fine
        if not any(abs(value - k) <= tolerance * 1.0001 for k in known):
            problems.append(text.strip())
    return problems


def _matches(expected, actual) -> bool:
    options = expected if isinstance(expected, list) else [expected]
    return any(str(o).lower() == str(actual).lower() for o in options)


def _codes(values) -> set[str]:
    out = set()
    for v in values if isinstance(values, list) else [values]:
        try:
            hit = airports.lookup(str(v))
        except airports.AmbiguousAirport:
            hit = None
        out.add(hit["iata"] if hit else str(v).upper())
    return out


def tool_problems(expected: list[dict], calls: list) -> list[str]:
    problems = []
    for exp in expected:
        candidates = [c for c in calls if _matches(exp["name"], c.name)]
        if not candidates:
            problems.append(f"expected a call to {exp['name']}, got {[c.name for c in calls] or 'none'}")
            continue
        args_ok = False
        for call in candidates:
            ok = True
            for key, want in (exp.get("args") or {}).items():
                got = call.arguments.get(key)
                if key in ("airports_list",):
                    ok &= got is not None and _codes(want) <= _codes(got)
                elif key == "airport":
                    ok &= got is not None and _codes(got) == _codes(want)
                elif isinstance(want, (int, float)):
                    ok &= got is not None and abs(float(got) - want) < 1e-6
                else:
                    ok &= got is not None and _matches(want, got)
            args_ok |= ok
        if not args_ok:
            problems.append(f"{exp['name']} called with unexpected arguments: {[c.arguments for c in candidates]}")
    return problems


def content_problems(case: dict, answer: str) -> list[str]:
    problems = []
    low = answer.lower()
    for item in case.get("include", []):
        options = item if isinstance(item, list) else [item]
        if not any(str(o).lower() in low for o in options):
            problems.append(f"missing: {' or '.join(map(str, options))}")
    for item in case.get("exclude", []):
        if str(item).lower() in low:
            problems.append(f"should not contain: {item}")
    if case.get("table") and not re.search(r"^\s*\|.*\|\s*$", answer, re.M):
        problems.append("expected a table")
    if case.get("english"):
        if re.search(r"[\u0590-\u05FF]{3,}", answer):
            problems.append("expected an answer in English")
    if case.get("hebrew"):
        letters = re.findall(r"[A-Za-z֐-׿]", answer)
        hebrew = sum(1 for ch in letters if "֐" <= ch <= "׿")
        if not letters or hebrew / len(letters) < 0.3:
            problems.append("expected an answer in Hebrew")
    return problems
