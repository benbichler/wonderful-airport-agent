"""Chat with the agent in the terminal: python -m airport_agent.chat"""
from __future__ import annotations

import json

from .agent.loop import Agent


def main() -> None:
    print("Loading data...")
    agent = Agent()
    print("Ask about US airports. Empty line to quit.\n")
    while True:
        try:
            question = input("you> ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            break
        if not question:
            break
        answer = agent.ask(question)
        for call in answer.tool_calls:
            print(f"  [tool] {call.name}({json.dumps(call.arguments)}) {call.ms}ms")
        print(f"\n{answer.text}\n")


if __name__ == "__main__":
    main()
