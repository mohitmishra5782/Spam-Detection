"""Text preprocessing and feature normalization utilities for spam detection."""

import re

_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", re.IGNORECASE)
_MONEY_RE = re.compile(r"(?:[$£€₹]\s?\d[\d,.]*|\b(?:rs\.?|inr|usd)\s?\d[\d,.]*)", re.IGNORECASE)
_PHONE_RE = re.compile(r"\b(?:\+?\d[\d\s\-()]{6,}\d|\d{5,})\b")
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Normalize raw SMS/email text while preserving spam-indicative signal tokens.

    Replaces URLs, email addresses, monetary amounts, phone numbers/shortcodes,
    and standalone numbers with canonical placeholder tokens before lowercasing
    and stripping punctuation.
    """
    if not isinstance(text, str):
        return ""

    normalized = _URL_RE.sub(" urltoken ", text)
    normalized = _EMAIL_RE.sub(" emailtoken ", normalized)
    normalized = _MONEY_RE.sub(" moneytoken ", normalized)
    normalized = _PHONE_RE.sub(" phonetoken ", normalized)
    normalized = _NUMBER_RE.sub(" numtoken ", normalized)
    normalized = normalized.lower()
    normalized = _NON_ALNUM_RE.sub(" ", normalized)
    return _WHITESPACE_RE.sub(" ", normalized).strip()
