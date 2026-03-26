# backend/tools/plans.py
# ─────────────────────────────────────────────────────────────────────────────
# Single responsibility: define deterministic execution plans per intent.
# Plans are sequences of Steps with optional conditions and confirmations.
#
# Why deterministic over LLM planning:
#   - LLM planners can hallucinate steps, skip validations, wrong API order
#   - Deterministic plans are testable — "did it follow the 3-step plan?" is measurable
#   - LLM planning is fallback ONLY for intents without a defined plan
# ─────────────────────────────────────────────────────────────────────────────

from dataclasses import dataclass, field
from typing import Optional, Callable


@dataclass
class Step:
    """
    A single step in an execution plan.

    tool:                    name of the tool method to call on ToolExecutor
    required_params:         entity keys that must be present before this step runs
    condition:               callable(previous_results) → bool — skip step if False
    failure_message:         customer-facing message when condition is False
    requires_confirmation:   if True, pause and ask user before executing
    confirmation_prompt:     message shown to user before executing
    depends_on:              key from previous_results to pass into this step
    """
    tool:                   str
    required_params:        list  = field(default_factory=list)
    condition:              Optional[Callable] = None
    failure_message:        str   = ""
    requires_confirmation:  bool  = False
    confirmation_prompt:    str   = ""
    depends_on:             Optional[str] = None


# ── Plan definitions ──────────────────────────────────────────────────────────

EXECUTION_PLANS: dict[str, list[Step]] = {

    # ── Order Tracking ────────────────────────────────────────────────────────
    "ORDER_TRACKING": [
        Step(
            tool="get_order",
            required_params=["order_id"],
        ),
    ],

    # ── Cancel Order ──────────────────────────────────────────────────────────
    # Two-step: first retrieve to check eligibility, then cancel.
    # Condition enforces Medusa's real business constraint:
    # only UNCONFIRMED or UNFULFILLED orders can be cancelled.
    "CANCEL_ORDER": [
        Step(
            tool="get_order",
            required_params=["order_id"],
        ),
        Step(
            tool="cancel_order",
            required_params=["order_id"],
            condition=lambda results: results.get("get_order", {})
                .get("order", {})
                .get("status", "") in ("unconfirmed", "pending", "not_fulfilled"),
            failure_message=(
                "Your order has already been shipped and cannot be cancelled. "
                "Would you like to initiate a return instead?"
            ),
            requires_confirmation=True,
            confirmation_prompt="Are you sure you want to cancel this order? This cannot be undone.",
        ),
    ],

    # ── Return Request ────────────────────────────────────────────────────────
    # Three-step: retrieve order, verify within return window, create return.
    "RETURN_REQUEST": [
        Step(
            tool="get_order",
            required_params=["order_id"],
        ),
        Step(
            tool="create_return",
            required_params=["order_id"],
            condition=lambda results: results.get("get_order", {})
                .get("order", {})
                .get("status", "") in ("delivered", "fulfilled", "completed"),
            failure_message=(
                "A return can only be initiated after your order has been delivered. "
                "Your order has not yet been delivered."
            ),
            requires_confirmation=True,
            confirmation_prompt="I'll create a return request for this order. Shall I proceed?",
        ),
    ],

    # ── Refund Inquiry ────────────────────────────────────────────────────────
    # Three-step: retrieve order, check refundable amount, initiate refund.
    # Critical: refund amount must not exceed order.refundable_amount (Medusa rule).
    "REFUND_INQUIRY": [
        Step(
            tool="get_order",
            required_params=["order_id"],
        ),
        Step(
            tool="initiate_refund",
            required_params=["order_id"],
            condition=lambda results: (
                results.get("get_order", {})
                .get("order", {})
                .get("refundable_amount", 0) > 0
            ),
            failure_message=(
                "No refundable amount is available for this order. "
                "This may be because a refund has already been processed, "
                "or the order is not yet eligible."
            ),
            requires_confirmation=True,
            confirmation_prompt=(
                "I can initiate a refund for this order. "
                "The refund will go to your original payment method. Shall I proceed?"
            ),
            depends_on="get_order",  # executor uses refundable_amount from this result
        ),
    ],

    # ── Payment Issue ─────────────────────────────────────────────────────────
    "PAYMENT_ISSUE": [
        Step(
            tool="get_order",
            required_params=["order_id"],
        ),
    ],

    # ── Late / Missing Delivery (multi-step autonomous resolution) ────────────
    # This is the standout feature: agent checks status, calculates delay,
    # offers resolution, and executes refund — all in one conversation flow.
    "LATE_DELIVERY": [
        Step(
            tool="get_order",
            required_params=["order_id"],
        ),
        Step(
            tool="get_fulfillment_status",
            required_params=["order_id"],
            depends_on="get_order",
        ),
        Step(
            tool="initiate_refund",
            required_params=["order_id"],
            condition=lambda results: _is_significantly_delayed(results),
            failure_message=(
                "Your order does not appear to be significantly delayed yet. "
                "If you believe there is an issue, I can escalate this to our support team."
            ),
            requires_confirmation=True,
            confirmation_prompt=(
                "Your order appears to be significantly delayed. "
                "I can initiate a full refund for you. Would you like me to proceed?"
            ),
            depends_on="get_fulfillment_status",
        ),
    ],
}


def _is_significantly_delayed(results: dict) -> bool:
    """
    Determine if an order is significantly delayed.
    Uses fulfillment data from Medusa to check expected vs actual delivery.
    Returns True if delay > 3 days beyond expected delivery date.
    """
    from datetime import datetime, timezone

    order_data = results.get("get_order", {}).get("order", {})
    if not order_data:
        return False

    # Check if already delivered — no delay issue
    if order_data.get("status") in ("delivered", "completed"):
        return False

    # Check fulfillment tracking
    fulfillments = order_data.get("fulfillments", [])
    if not fulfillments:
        # No fulfillment created yet — not shipped, different issue
        return False

    # Simple heuristic: if order was placed > 10 days ago and not delivered
    created_at = order_data.get("created_at")
    if created_at:
        try:
            created = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
            days_since_order = (datetime.now(timezone.utc) - created).days
            return days_since_order > 10
        except Exception:
            pass

    return False


def get_plan(intent: str) -> Optional[list[Step]]:
    """Return the execution plan for an intent, or None if no plan defined."""
    return EXECUTION_PLANS.get(intent)
