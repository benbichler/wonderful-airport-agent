# Airport Investment Intelligence Agent

A chat agent that helps analysts find US airports where expansion is likely to pay off.
Ask in English or Hebrew, by text or voice:

- Which airports in New England are strong candidates for terminal expansion?
- Compare LA and Santa Ana airport congestion levels.
- What is the percentage of long haul flights out of Anchorage airport?
- What is the unmet flight demand in SFO airport and why?

Numbers come from deterministic Python over public BTS and FAA data; the LLM only chooses what
to look up and explains it. See [DESIGN.md](DESIGN.md) for the scoring methodology, trade-offs
and where AI is used.

## Run it

You need a free Groq API key (console.groq.com, API Keys). There are two ways to run the app.

### With Docker

```bash
cp .env.example .env          # then put your key after GROQ_API_KEY=
docker compose up --build
```

Open http://localhost:8501. Downloaded data is kept in `data/` on your machine, so restarts are fast.

### With Python

Needs Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env          # then put your key after GROQ_API_KEY=

streamlit run app.py
```

The first start downloads the BTS data (about 400MB, 10-15 minutes) and keeps a small cache in
`data/cache/`. After that it starts in seconds, and refreshes itself when the data is more than
35 days old. To refresh by hand: `python -m airport_agent.refresh --force`.

There's also a terminal chat: `python -m airport_agent.chat`.

### Using another model

Any OpenAI-compatible provider works. `.env.example` has ready settings for a smaller Groq
model, Gemini, OpenAI and Claude. Voice transcription always uses Whisper on Groq.

## Tests

```bash
pytest                       # 38 unit tests, no API key needed
python -m evals.run          # 25 questions against the real agent, ~15 min on the free tier
python -m evals.run --only sfo_unmet_demand anchorage_long_haul
```

Eval reports are saved in `evals/results/`.

## Layout

```
airport_agent/
  data/        downloads and caches BTS, FAA and airport reference data
  scoring/     metrics, opportunity score, route mix, unmet demand (no AI here)
  agent/       tools the LLM can call, system prompt, tool-calling loop
  refresh.py   one command to update all data
  chat.py      terminal chat
app.py         Streamlit chat UI
data/reference/airport_context.yaml   sourced facts the agent can cite
evals/         eval questions, checks and runner
tests/         unit tests
```

## How this was built

I researched the available data sources (APIs, open-data portals, Kaggle) with two AI
assistants, 6.1 Sol (OpenAI) and Claude Opus 5.5 (Anthropic), and wrote the code with Claude Opus 5.5 as a coding
assistant. The scoring logic and trade-offs were decided in discussion with it. I reviewed the
work and tested the agent with my own questions; the eval set grew out of that testing.

The agent itself runs on `gpt-oss-120b` (Groq), and was also tested on `gpt-oss-20b` and
`qwen3.8-27b`. Voice questions are transcribed with Whisper (`whisper-large-v3-turbo`).
