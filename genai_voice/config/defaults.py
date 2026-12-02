"""Config"""

import os
from dataclasses import dataclass

from dotenv import load_dotenv


load_dotenv(override=True)


@dataclass
class Config:
    """LLM Config"""

    MODEL_GPT_TURBO_NAME = "gpt-4o-mini"
    GEMINI_MODEL_NAME = os.getenv("GEMINI_MODEL_NAME", "gemini-3.5-flash-lite")
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    OPENAI_ORG_ID = os.getenv("OPENAI_ORG_ID")
    OPENAI_PROJECT_ID = os.getenv("OPENAI_PROJECT_ID")
    TEMPERATURE = 0.0
    TOP_P = 0.97
    TOP_K = 40
    MAX_OUTPUT_TOKENS = 2048
    WEB_SCRAPER_OUTPUT_FILE = "data/context.txt"
