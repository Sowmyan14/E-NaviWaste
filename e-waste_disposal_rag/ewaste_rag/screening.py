"""Private data checks for text fields: email addresses and long digit strings (IMEI-like)."""
from __future__ import annotations

import re
import unicodedata

_EMAIL = re.compile(r"[^\s@]+@[^\s@]+\.[^\s@]+")
# 14 or more digits, allowing a single space, hyphen, dot or slash between digits
_DIGITS = re.compile(r"(?<!\d)(?:\d[ \-./]?){13,}\d")


def contains_private_data(text: str) -> bool:
    """True if the text holds an email address or 14 or more digits. Never returns the match."""
    normalized = unicodedata.normalize("NFKC", text)
    return bool(_EMAIL.search(normalized) or _DIGITS.search(normalized))
