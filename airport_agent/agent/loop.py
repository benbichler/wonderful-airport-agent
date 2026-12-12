"""Tool-calling loop over any OpenAI-compatible API (Groq by default)."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from openai import APIConnectionError, APIStatusError, OpenAI, RateLimitError

from .. import config
from .prompts import SYSTEM_PROMPT
from .tools import AirportData, run_tool, to_json, tool_specs

MAX_STEPS = 6
MAX_ANSWER_TOKENS = 1200
# Groq's free tier allows 8,000 tokens a minute, so only the last few exchanges
# are sent with each question.
HISTORY_TURNS = 3
RETRIES = 3


@dataclass
class ToolCall:
    name: str
    arguments: dict
    result: dict
    ms: int


@dataclass
class Answer:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    provider_error: str | None = None  # set when the model provider refused the request


def with_headlines(text: str, calls: list[ToolCall]) -> str:
    """Make sure each tool's headline reaches the user, even if the model left it out."""
    missing = [c.result["headline"] for c in calls
               if isinstance(c.result, dict) and c.result.get("headline") and c.result["headline"] not in text]
    if not missing:
        return text
    return text.rstrip() + "\n\n**Data summary:** " + " ".join(dict.fromkeys(missing))


class Agent:
    def __init__(self, data: AirportData | None = None):
        if not config.LLM_API_KEY:
            raise RuntimeError("No API key set. Copy .env.example to .env and add GROQ_API_KEY.")
        self.client = OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL, max_retries=0)
        self.speech = OpenAI(api_key=config.GROQ_API_KEY, base_url=config.GROQ_BASE_URL) if config.GROQ_API_KEY else None
        self.data = data or AirportData()
        self.history: list[dict] = []  # past questions and final answers only

    def ask(self, question: str) -> Answer:
        recent = self.history[-HISTORY_TURNS * 2:]
        # Models follow an instruction right next to the question much better than one in
        # the system prompt, and some reply in English to Hebrew questions otherwise.
        prompt = question + ("\n\n(Answer in Hebrew.)" if re.search(r"[\u0590-\u05FF]", question) else "")
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *recent, {"role": "user", "content": prompt}]
        calls: list[ToolCall] = []

        try:
            for _ in range(MAX_STEPS):
                message = self._complete(messages)
                if not message.tool_calls:
                    text = with_headlines(message.content or "", calls)
                    # Keep the answer but not the raw tool results, the numbers are in the answer.
                    self.history += [{"role": "user", "content": question}, {"role": "assistant", "content": text}]
                    return Answer(text, calls)

                messages.append({"role": "assistant", "content": message.content or "",
                                 "tool_calls": [tc.model_dump() for tc in message.tool_calls]})
                for tc in message.tool_calls:
                    started = time.time()
                    result = run_tool(self.data, tc.function.name, tc.function.arguments)
                    calls.append(ToolCall(tc.function.name, json.loads(tc.function.arguments or "{}"), result,
                                          int((time.time() - started) * 1000)))
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": to_json(result)})
        except (RateLimitError, APIStatusError) as e:
            detail = str(e)
            if "per day" in detail or "TPD" in detail or "RPD" in detail:
                text = ("The AI provider's daily limit is used up, so I can't answer right now. "
                        "It resets within 24 hours, or set LLM_MODEL in .env to a model with its own quota.")
            else:
                text = "The AI provider is rate limiting requests right now. Wait a minute and ask again."
            return Answer(text, calls, provider_error=detail)
        except APIConnectionError as e:
            return Answer("I couldn't reach the AI provider. Check the internet connection and try again.",
                          calls, provider_error=str(e))

        return Answer("That question needed more steps than I allow. Try asking about one region or two airports.",
                      calls)

    def _complete(self, messages: list[dict]):
        for attempt in range(RETRIES):
            try:
                options = {}
                if config.LLM_TEMPERATURE:
                    options["temperature"] = float(config.LLM_TEMPERATURE)
                if config.REASONING_EFFORT:
                    # gpt-oss "thinks" before answering and that counts against the token limit;
                    # picking tools and reading tables doesn't need much of it.
                    options["reasoning_effort"] = config.REASONING_EFFORT
                response = self.client.chat.completions.create(
                    model=config.LLM_MODEL, messages=messages, tools=tool_specs(),
                    max_tokens=MAX_ANSWER_TOKENS, **options)
                return response.choices[0].message
            except RateLimitError:
                if attempt == RETRIES - 1:
                    raise
                time.sleep(10 * (attempt + 1))  # per-minute limit, so wait it out

    def reset(self) -> None:
        self.history = []

    def transcribe(self, audio: bytes, filename: str = "question.wav") -> str:
        if not self.speech:
            raise RuntimeError("Voice input needs GROQ_API_KEY for Whisper transcription.")
        return self.speech.audio.transcriptions.create(model=config.STT_MODEL, file=(filename, audio)).text
