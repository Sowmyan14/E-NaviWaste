"""Constants and category IDs (defaults from the implementation plan)."""
from __future__ import annotations

from pathlib import Path

CATEGORY_IDS = (
    "phone_tablet", "computer", "smartwatch", "game_console", "tv_streaming",
    "router", "home_printer", "ereader", "bare_storage", "copier",
    "appliance", "cooling_appliance", "other", "not_electronic",
)
APPLIANCE_CATEGORIES = ("appliance", "cooling_appliance")

CONFIRM_BELOW = 0.25  # strictly less than

VLM_MODEL = "qwen3-vl:8b-instruct"
EMBED_MODEL = "nomic-embed-text"
OLLAMA_URL = "http://localhost:11434"
TEMPERATURE = 0
NUM_CTX = 8192  # placeholder
MODEL_TIMEOUT_S = 120  # no retries

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_SIDE = 4096
MODEL_IMAGE_SIDE = 1280
MAX_OBJECTS = 10
MAX_LABEL = 100
MAX_BRAND = 50
MAX_QUESTION = 500
MASK_MIN_POINTS = 3
MASK_MAX_POINTS = 2000

TOP_EACH = 10
RRF_K = 60
KEEP = 4
MIN_COSINE = 0.50  # placeholder

MAX_SENTENCES = 4
MAX_SENTENCE_CHARS = 300
REVIEW_DAYS = 90
EXPIRY_WARN_DAYS = 30  # `build` warns when visible records expire within this many days
EXPLANATION_ENABLED = True

# Resolved from the package, so the commands work from any directory.
_PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB = str(_PROJECT_DIR / "ewaste.db")
DEFAULT_DATA_DIR = str(_PROJECT_DIR / "data")

# Used when no database exists yet; categories.yaml carries the same text (descriptions need no review).
DEFAULT_DESCRIPTIONS = {
    "phone_tablet": "Mobile phones and tablets",
    "computer": "Laptops and desktop computers",
    "smartwatch": "Smartwatches and wearable trackers",
    "game_console": "Home and handheld game consoles",
    "tv_streaming": "Televisions, streaming devices and smart speakers",
    "router": "Home network routers",
    "home_printer": "Home printers, including home all-in-one printers",
    "ereader": "E-book readers",
    "bare_storage": "Loose drives, USB sticks and memory cards",
    "copier": "Office copiers and office multifunction printers",
    "appliance": "Household appliances without a cooling system",
    "cooling_appliance": "Refrigerators, freezers, air conditioners and dehumidifiers",
    "other": "Any other electronic item",
    "not_electronic": "Not an electronic item",
}
