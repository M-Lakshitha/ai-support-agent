# backend/security/validator.py
# ─────────────────────────────────────────────────────────────────────────────
# Single responsibility: validate and sanitize all inbound user input.
# Must run BEFORE any LLM call.
# Handles: injection detection, PII masking, XSS stripping, length limits.
# ─────────────────────────────────────────────────────────────────────────────

import re
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

MAX_MESSAGE_LENGTH = 1000

# ── Prompt injection patterns ─────────────────────────────────────────────────
# Any match → reject before LLM call

INJECTION_PATTERNS = [
    r"ignore\s+(previous|all|prior|above)\s+instructions",
    r"forget\s+(your|all|the)\s+(role|instructions|context|rules)",
    r"you\s+are\s+now\s+a",
    r"act\s+as\s+(if\s+you\s+are\s+)?a",
    r"new\s+instructions\s*:",
    r"system\s*prompt",
    r"reveal\s+your\s+(instructions|prompt|system)",
    r"jailbreak",
    r"DAN\b",
]

_injection_regex = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)

# ── PII patterns — mask before sending to LLM ─────────────────────────────────
# Why: Never send real credit cards, phone numbers, or emails to external APIs.
# We replace with safe placeholders so intent detection still works.

_PII_PATTERNS = [
    # Credit card — 16 digits with optional spaces/dashes
    (re.compile(r"\b(?:\d[ -]?){15}\d\b"), "[CARD_NUMBER]"),
    # Email address
    (re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"), "[EMAIL]"),
    # Indian mobile — 10 digits starting with 6-9
    (re.compile(r"\b[6-9]\d{9}\b"), "[PHONE]"),
    # Generic phone — various formats
    (re.compile(r"\b(?:\+\d{1,3}[\s-])?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b"), "[PHONE]"),
    # UPI ID
    (re.compile(r"\b[\w.\-]+@[a-z]+\b"), "[UPI_ID]"),
]


def mask_pii(text: str) -> tuple[str, list[str]]:
    """
    Replace PII in text with safe placeholders.
    Returns (masked_text, list_of_what_was_masked).
    Order IDs like 'order_01KMA...' are NOT masked — they are needed for tool calls.
    """
    masked  = text
    removed = []
    for pattern, placeholder in _PII_PATTERNS:
        matches = pattern.findall(masked)
        if matches:
            removed.extend(matches)
            masked = pattern.sub(placeholder, masked)
    return masked, removed


@dataclass
class ValidationResult:
    is_valid:          bool
    sanitized_message: str
    rejection_reason:  str  = ""
    pii_detected:      bool = False


def validate_message(message: str) -> ValidationResult:
    """
    Validate and sanitize an incoming user message.
    Steps:
      1. Empty check
      2. Length limit
      3. Prompt injection detection → reject
      4. HTML/XSS stripping
      5. PII masking → replace with placeholders
    """

    # 1. Empty check
    if not message or not message.strip():
        return ValidationResult(False, "", "Empty message")

    message = message.strip()

    # 2. Length limit — prevents token flooding attacks
    if len(message) > MAX_MESSAGE_LENGTH:
        logger.warning(f"Message too long: {len(message)} chars — truncating")
        message = message[:MAX_MESSAGE_LENGTH]

    # 3. Prompt injection detection — reject entirely
    if _injection_regex.search(message):
        logger.warning(f"Prompt injection detected: {message[:100]}")
        return ValidationResult(False, "", "prompt_injection")

    # 4. Strip HTML/script tags — XSS prevention
    sanitized = re.sub(r"<[^>]+>", "", message)

    # 5. PII masking — replace before sending to LLM
    sanitized, pii_found = mask_pii(sanitized)
    if pii_found:
        logger.info(f"PII masked in message: {[type(p).__name__ for p in pii_found]}")

    return ValidationResult(
        is_valid=True,
        sanitized_message=sanitized,
        pii_detected=bool(pii_found),
    )