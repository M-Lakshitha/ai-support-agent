# backend/security/validator.py
# ─────────────────────────────────────────────────────────────────────────────
# Single responsibility: validate and sanitize all inbound user input.
# Must run BEFORE any LLM call.
# ─────────────────────────────────────────────────────────────────────────────

import re
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

MAX_MESSAGE_LENGTH = 1000

# Prompt injection patterns — any match → reject before LLM call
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


@dataclass
class ValidationResult:
    is_valid: bool
    sanitized_message: str
    rejection_reason: str = ""


def validate_message(message: str) -> ValidationResult:
    """
    Validate and sanitize an incoming user message.
    Returns ValidationResult with is_valid=False if message should be rejected.
    """

    # 1. Basic sanity
    if not message or not message.strip():
        return ValidationResult(False, "", "Empty message")

    message = message.strip()

    # 2. Length limit — prevent token flooding
    if len(message) > MAX_MESSAGE_LENGTH:
        logger.warning(f"Message too long: {len(message)} chars")
        return ValidationResult(False, "", "Message too long")

    # 3. Prompt injection detection
    if _injection_regex.search(message):
        logger.warning(f"Prompt injection attempt detected: {message[:100]}")
        return ValidationResult(
            False, "",
            "prompt_injection"
        )

    # 4. Strip HTML/script tags — basic XSS prevention
    sanitized = re.sub(r"<[^>]+>", "", message)

    return ValidationResult(True, sanitized)
