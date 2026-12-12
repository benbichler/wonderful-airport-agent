import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

RAW_DIR = ROOT / "data" / "raw"
CACHE_DIR = ROOT / "data" / "cache"
REFERENCE_DIR = ROOT / "data" / "reference"

# BTS publishes T-100 monthly, so checking more often than this is pointless.
REFRESH_AFTER_DAYS = int(os.getenv("REFRESH_AFTER_DAYS", "35"))

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
STT_MODEL = os.getenv("STT_MODEL", "whisper-large-v3-turbo")

# Last pre-COVID year, used to tell real growth apart from recovery.
BASELINE_YEAR = 2019
