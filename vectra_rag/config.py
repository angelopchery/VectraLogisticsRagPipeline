"""Settings for the assistant.

Everything that differs between machines (API key, database URL, model names) comes from
environment variables, loaded from a `.env` file at the project root if one exists.
"""
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

KB_DIR = PROJECT_ROOT / "kb"
CASES_PATH = PROJECT_ROOT / "evaluation" / "test_cases.yaml"
RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://vectra:vectra@localhost:5434/vectra_kb")
DB_CONNECT_TIMEOUT = 5  # seconds; fail fast when the database is down

EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
EMBED_DIM = 1536
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4.1-mini")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gpt-4.1")  # used only by the evaluation

TOP_K = 3                 # articles returned by search
MIN_SIMILARITY = 0.25     # below this the question is off-topic: abstain without calling the LLM
MAX_QUESTION_CHARS = 2000

TICKET_MESSAGE = (
    "I couldn't find this in the IT knowledge base, so I'd rather not guess. "
    "Please raise a ticket with the IT service desk and an agent will help you."
)

# USD per 1M tokens, used for cost estimates in the evaluation
PRICES = {
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
    "gpt-4.1": {"input": 2.00, "output": 8.00},
    "text-embedding-3-small": {"input": 0.02, "output": 0.0},
}


@lru_cache(maxsize=1)
def openai_client():
    from openai import OpenAI

    return OpenAI(timeout=30, max_retries=2)  # reads OPENAI_API_KEY from the environment
