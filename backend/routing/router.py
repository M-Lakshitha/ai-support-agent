# backend/routing/router.py
# ─────────────────────────────────────────────────────────────────────────────
# Single responsibility: decide execution path from structured detection output.
# NO LLM calls here. Pure deterministic logic.
# If routing fails everything downstream fails — it must be 100% reliable.
# ─────────────────────────────────────────────────────────────────────────────

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from enum import Enum
from dataclasses import dataclass
from config.thresholds import (
    ESCALATION_CONFIDENCE_THRESHOLD,
    MAX_TURNS_BEFORE_ESCALATION,
    MAX_FAILED_ATTEMPTS,
    FRUSTRATION_ESCALATION_THRESHOLD,
    HIGH_VALUE_ORDER_THRESHOLD,
)
from backend.detection.detector import DetectionResult
from backend.conversation.manager import ConversationSession


class Route(str, Enum):
    CLARIFY        = "CLARIFY"
    RAG            = "RAG"
    TOOL_EXECUTION = "TOOL_EXECUTION"
    ESCALATE       = "ESCALATE"


POLICY_INTENTS = {"POLICY_INQUIRY", "PRODUCT_INQUIRY"}

OPERATIONAL_INTENTS = {
    "ORDER_TRACKING",
    "CANCEL_ORDER",
    "RETURN_REQUEST",
    "REFUND_INQUIRY",
    "PAYMENT_ISSUE",
}

# Which entities are REQUIRED to execute each intent
REQUIRED_ENTITIES: dict[str, list[str]] = {
    "ORDER_TRACKING":  ["order_id"],
    "CANCEL_ORDER":    ["order_id"],
    "RETURN_REQUEST":  ["order_id"],
    "REFUND_INQUIRY":  ["order_id"],
    "PAYMENT_ISSUE":   ["transaction_id"],
    "ACCOUNT_ISSUE":   [],
}

# Template-based clarification messages — no LLM needed for this
CLARIFICATION_MESSAGES: dict[str, str] = {
    "order_id":        "Could you share your order number? It's a 5–6 digit number from your order confirmation email.",
    "transaction_id":  "Could you provide your transaction ID? You'll find it in your payment receipt or bank statement.",
    "product_id":      "Could you specify which product you're asking about?",
}


@dataclass
class RoutingDecision:
    route:              Route
    reason:             str             # for evaluation logging
    clarification_msg:  str  = ""       # populated when route == CLARIFY
    escalation_trigger: str  = ""       # populated when route == ESCALATE


def route(
    detection: DetectionResult,
    session: ConversationSession,
    order_amount: int = 0,             # pass current order amount for high-value check
) -> RoutingDecision:
    """
    Deterministic routing decision.
    Order of checks matters — hard blocks first.

    ESCALATION_CONFIDENCE_THRESHOLD is NOT hardcoded at 0.65.
    It is read from config/thresholds.py which is tuned via evaluation.
    See evaluation/metrics.py → find_optimal_threshold()
    """

    # ── Hard escalation checks ─────────────────────────────────────────────

    if detection.confidence < ESCALATION_CONFIDENCE_THRESHOLD:
        return RoutingDecision(
            Route.ESCALATE,
            reason="low_confidence",
            escalation_trigger=f"confidence={detection.confidence:.2f} below threshold={ESCALATION_CONFIDENCE_THRESHOLD}",
        )

    if detection.intent == "OUT_OF_SCOPE":
        return RoutingDecision(
            Route.ESCALATE,
            reason="out_of_scope",
            escalation_trigger="intent=OUT_OF_SCOPE",
        )

    if session.failed_attempts >= MAX_FAILED_ATTEMPTS:
        return RoutingDecision(
            Route.ESCALATE,
            reason="repeated_failure",
            escalation_trigger=f"failed_attempts={session.failed_attempts}",
        )

    if session.turn_count > MAX_TURNS_BEFORE_ESCALATION:
        return RoutingDecision(
            Route.ESCALATE,
            reason="conversation_too_long",
            escalation_trigger=f"turn_count={session.turn_count}",
        )

    if detection.sentiment == "frustrated":
        frustration_score = _compute_frustration_score(detection, session)
        if frustration_score >= FRUSTRATION_ESCALATION_THRESHOLD:
            return RoutingDecision(
                Route.ESCALATE,
                reason="user_frustration",
                escalation_trigger=f"frustration_score={frustration_score:.2f}",
            )

    if order_amount >= HIGH_VALUE_ORDER_THRESHOLD and detection.intent in {"CANCEL_ORDER", "REFUND_INQUIRY"}:
        return RoutingDecision(
            Route.ESCALATE,
            reason="high_value_order",
            escalation_trigger=f"order_amount={order_amount}",
        )

    # ── Policy / Product → RAG ─────────────────────────────────────────────

    if detection.intent in POLICY_INTENTS:
        return RoutingDecision(Route.RAG, reason="policy_or_product_inquiry")

    # ── Operational intents ────────────────────────────────────────────────

    if detection.intent in OPERATIONAL_INTENTS:
        required = REQUIRED_ENTITIES.get(detection.intent, [])
        # Check session entities + current detection entities combined
        available = {**session.entities, **detection.entities}
        missing = [f for f in required if not available.get(f)]

        if missing:
            field = missing[0]
            msg   = CLARIFICATION_MESSAGES.get(field, f"Could you provide your {field.replace('_', ' ')}?")
            return RoutingDecision(
                Route.CLARIFY,
                reason=f"missing_entity:{field}",
                clarification_msg=msg,
            )

        return RoutingDecision(Route.TOOL_EXECUTION, reason="operational_intent_complete")

    # ── ACCOUNT_ISSUE: partial handling ───────────────────────────────────

    if detection.intent == "ACCOUNT_ISSUE":
        return RoutingDecision(
            Route.ESCALATE,
            reason="account_issue_requires_human",
            escalation_trigger="Account issues handled by human agents",
        )

    # ── Safe default ───────────────────────────────────────────────────────
    return RoutingDecision(
        Route.ESCALATE,
        reason="unhandled_intent",
        escalation_trigger=f"No handler for intent={detection.intent}",
    )


def _compute_frustration_score(detection: DetectionResult, session: ConversationSession) -> float:
    """
    Composite frustration score: 0.0 to 1.0
    = 0.4 × keyword_score + 0.6 × turn_negative_trend

    Rationale for composite over pure sentiment:
    - Sarcasm ("great, another delay") fools single-pass sentiment models
    - Keyword signal alone over-triggers on dramatic phrasing
    - Trend over recent turns is more reliable than a single message
    """
    frustration_keywords = [
        "ridiculous", "terrible", "worst", "useless", "horrible",
        "unacceptable", "furious", "angry", "disgusting", "pathetic",
        "not working", "still not", "again", "why is this", "this is so",
    ]

    # Get the raw message from last user turn
    user_turns = [t for t in session.history if t.role == "user"]
    last_msg = user_turns[-1].content.lower() if user_turns else ""

    keyword_score = min(
        sum(1 for kw in frustration_keywords if kw in last_msg) / 3.0,
        1.0
    )

    # Sentiment-tagged as frustrated + keyword match amplifies score
    sentiment_boost = 0.3 if detection.sentiment == "frustrated" else 0.0

    # Turn trend: more turns without resolution = more frustration expected
    turn_trend = min(session.turn_count / MAX_TURNS_BEFORE_ESCALATION, 1.0) * 0.4

    score = (0.4 * keyword_score) + sentiment_boost + (0.3 * turn_trend)
    return min(score, 1.0)
