"""Run the evaluation cases against the real agent and write a report.

    python -m evals.run               # all cases
    python -m evals.run --only sfo_unmet_demand anchorage_long_haul
    python -m evals.run --delay 40    # seconds between cases (Groq free tier: 8k tokens/min)
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

import yaml

from airport_agent.agent.loop import Agent, is_daily_limit
from airport_agent.agent.tools import AirportData

from .checks import content_problems, tool_problems, ungrounded_numbers

HERE = Path(__file__).parent


def run_case(case: dict, data: AirportData, turn_delay: float) -> dict:
    agent = Agent(data)
    questions = case["ask"] if isinstance(case["ask"], list) else [case["ask"]]
    started = time.time()
    for i, question in enumerate(questions):
        if i:
            time.sleep(turn_delay)
        answer = agent.ask(question)

    if answer.provider_error:
        return {"id": case["id"], "question": questions[-1], "answer": answer.text, "calls": [],
                "problems": [], "skipped": answer.provider_error, "seconds": round(time.time() - started, 1)}

    problems = []
    if case.get("no_tools") and answer.tool_calls:
        problems.append(f"expected no tool calls, got {[c.name for c in answer.tool_calls]}")
    problems += tool_problems(case.get("tools", []), answer.tool_calls)
    problems += content_problems(case, answer.text)
    made_up = ungrounded_numbers(answer.text, [c.result for c in answer.tool_calls], questions[-1])
    if made_up:
        problems.append(f"numbers not found in any tool result: {made_up}")

    return {"id": case["id"], "question": questions[-1], "answer": answer.text,
            "calls": [f"{c.name}({c.arguments})" for c in answer.tool_calls],
            "problems": problems, "seconds": round(time.time() - started, 1)}


def is_rate_limit(detail: str) -> bool:
    return "429" in detail or "rate limit" in detail.lower() or is_daily_limit(detail)


def write_report(results: list[dict]) -> Path:
    ran = [r for r in results if not r.get("skipped")]
    passed = sum(not r["problems"] for r in ran)
    lines = [f"# Eval run {datetime.now():%Y-%m-%d %H:%M}", "",
             f"**{passed} of {len(ran)} passed**" + (f", {len(results) - len(ran)} not run" if len(ran) < len(results) else ""), "",
             "| case | result | tools called | problems |", "|---|---|---|---|"]
    for r in results:
        status = "not run" if r.get("skipped") else "pass" if not r["problems"] else "FAIL"
        lines.append(f"| {r['id']} | {status} | {'; '.join(r['calls']) or '-'} | {'; '.join(r['problems'])} |")
    lines += ["", "## Failed answers", ""]
    for r in results:
        if r["problems"] and not r.get("skipped"):
            lines += [f"### {r['id']}", f"**Q:** {r['question']}", "", r["answer"], "", "---", ""]

    out = HERE / "results" / f"{datetime.now():%Y-%m-%d_%H%M%S}.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+", help="case ids to run")
    parser.add_argument("--delay", type=float, default=30, help="seconds to wait between cases")
    args = parser.parse_args()

    cases = yaml.safe_load((HERE / "cases.yaml").read_text())
    if args.only:
        cases = [c for c in cases if c["id"] in args.only]

    print(f"Loading data, then running {len(cases)} cases...\n")
    data = AirportData()
    results = []
    for i, case in enumerate(cases):
        if i:
            time.sleep(args.delay)
        result = run_case(case, data, turn_delay=args.delay / 2)
        if result.get("skipped") and not is_rate_limit(result["skipped"]):
            # A real error (bad request, server error) is a failed case, not a reason to stop.
            result["problems"] = [f"provider error: {result.pop('skipped')[:200]}"]
        if result.get("skipped") and not is_daily_limit(result["skipped"]):
            print(f"[wait] {case['id']}: per-minute limit hit, retrying in 60s")
            time.sleep(60)
            result = run_case(case, data, turn_delay=args.delay / 2)
        results.append(result)
        if result.get("skipped"):
            # No point continuing: every remaining case would hit the same limit.
            print(f"[stop] {case['id']}: the AI provider refused the request.\n       {result['skipped'][:300]}")
            results += [{"id": c["id"], "question": "", "answer": "", "calls": [], "problems": [],
                         "skipped": "not run", "seconds": 0} for c in cases[i + 1:]]
            break
        mark = "pass" if not result["problems"] else "FAIL"
        print(f"[{mark}] {case['id']} ({result['seconds']}s)")
        for p in result["problems"]:
            print(f"       - {p}")

    report = write_report(results)
    ran = [r for r in results if not r.get("skipped")]
    passed = sum(not r["problems"] for r in ran)
    print(f"\n{passed}/{len(ran)} passed" + (f", {len(results) - len(ran)} not run" if len(ran) < len(results) else "")
          + f". Report: {report}")


if __name__ == "__main__":
    main()
