# backend/response/generator.py
# ─────────────────────────────────────────────────────────────────────────────
# Single responsibility: convert structured results into customer-facing text.
# Does NOT make routing decisions. Does NOT call Medusa.
# All responses: 2-4 sentences, empathetic, no technical details.
# ─────────────────────────────────────────────────────────────────────────────

import logging
import os
from typing import Optional
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

client = AsyncOpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
)
MODEL  = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# ── Template responses (no LLM needed) ───────────────────────────────────────
# Used for predictable outcomes — faster, cheaper, consistent.

TEMPLATES = {
    "order_cancelled": (
        "Your order {order_id} has been successfully cancelled. "
        "A refund of {amount} has been initiated and will be credited to your "
        "original payment method within 5–7 business days."
    ),
    "return_created": (
        "A return request has been created for order {order_id}. "
        "Please ship the item back using the instructions that will be sent to your email. "
        "Once we receive and inspect the item, your refund will be processed within 5–7 business days."
    ),
    "refund_initiated": (
        "A refund of {amount} has been initiated for order {order_id}. "
        "It will be credited to your original payment method within 5–7 business days. "
        "You will receive a confirmation email shortly."
    ),
    "clarification": "{message}",
    "escalated": (
        "I'm connecting you with one of our support specialists who can better assist you. "
        "Your conversation history has been shared with them. "
        "You can expect a response within 2–4 hours."
    ),
    "injection_blocked": (
        "I'm here to help with order tracking, returns, refunds, and other shopping queries. "
        "How can I assist you today?"
    ),
}

SYSTEM_PROMPT = """You are a professional, empathetic e-commerce customer support agent.
Generate a concise customer response based on the action result provided.

Rules:
- 2 to 4 sentences maximum
- Acknowledge the customer's concern briefly
- State clearly what was done or found
- Provide next steps if applicable
- Never mention internal system names, error codes, API names, or technical details
- Never say "Medusa", "ChromaDB", "LLM", or any technical terms
- If action failed, explain what the customer can do next
- Tone: professional, warm, helpful"""

USER_PROMPT = """Customer query: {query}
Action performed: {action}
Result data: {result}

Write a 2-4 sentence customer response:"""


class ResponseGenerator:

    async def generate(
        self,
        query:   str,
        action:  str,
        result:  dict,
        intent:  str = "",
        use_template: bool = False,
    ) -> str:
        """
        Generate a customer-facing response.
        Uses templates for simple predictable outcomes.
        Uses LLM for nuanced or complex result data.
        """

        # ── Template-based responses (no LLM) ─────────────────────────────
        if use_template:
            template_response = self._try_template(intent, result)
            if template_response:
                return template_response

        # ── LLM-generated response ─────────────────────────────────────────
        try:
            response = await client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": USER_PROMPT.format(
                        query=query,
                        action=action,
                        result=self._summarise_result(result),
                    )},
                ],
                temperature=0.4,
                max_tokens=200,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"Response generation failed: {e}")
            return (
                "I've processed your request. "
                "If you have any further questions, please don't hesitate to ask."
            )

    def clarification(self, message: str) -> str:
        return message

    def escalation_message(self) -> str:
        return TEMPLATES["escalated"]

    def injection_blocked_message(self) -> str:
        return TEMPLATES["injection_blocked"]

    def confirmation_request(self, prompt: str) -> str:
        return f"{prompt} Please reply **yes** to confirm or **no** to cancel."

    def _try_template(self, intent: str, result: dict) -> Optional[str]:
        """Return a filled template for simple outcomes, or None."""
        order = result.get("cancel_order", {}).get("order") or \
                result.get("get_order", {}).get("order") or {}
        order_id = order.get("id", "your order")

        if intent == "CANCEL_ORDER" and result.get("cancel_order", {}).get("order"):
            amount = self._format_amount(order.get("refundable_amount", 0))
            return TEMPLATES["order_cancelled"].format(order_id=order_id, amount=amount)

        if intent == "RETURN_REQUEST" and result.get("create_return"):
            return TEMPLATES["return_created"].format(order_id=order_id)

        if intent == "REFUND_INQUIRY" and result.get("initiate_refund"):
            amount = self._format_amount(order.get("refundable_amount", 0))
            return TEMPLATES["refund_initiated"].format(order_id=order_id, amount=amount)

        return None

    def _summarise_result(self, result: dict) -> str:
        """Extract key fields for the LLM prompt — avoid sending raw nested dicts."""
        summary = {}
        for key, value in result.items():
            if isinstance(value, dict):
                order = value.get("order", {})
                if order:
                    summary[key] = {
                        "order_id":     order.get("id"),
                        "status":       order.get("status"),
                        "total":        order.get("total"),
                        "refundable":   order.get("refundable_amount"),
                        "created_at":   order.get("created_at"),
                        "fulfillments": len(order.get("fulfillments", [])),
                    }
                else:
                    summary[key] = str(value)[:200]
        return str(summary)

    def _format_amount(self, amount_in_smallest_unit: int) -> str:
        """Format paise/cents into readable currency string."""
        if amount_in_smallest_unit == 0:
            return "the applicable amount"
        return f"₹{amount_in_smallest_unit / 100:.2f}"
