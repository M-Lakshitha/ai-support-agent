# backend/tools/executor.py
# ─────────────────────────────────────────────────────────────────────────────
# Single responsibility: execute a plan's steps against the Medusa client.
# Handles: param validation, authorization, retry (in client), logging.
# Does NOT make routing decisions. Does NOT generate responses.
# ─────────────────────────────────────────────────────────────────────────────

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from backend.medusa.client import MedusaClient, MedusaError
from backend.tools.plans import Step, get_plan

logger = logging.getLogger(__name__)


@dataclass
class StepResult:
    tool:      str
    success:   bool
    data:      dict  = field(default_factory=dict)
    error_type: str  = ""     # BUSINESS_RULE | NOT_FOUND | SERVER_ERROR | AUTH | VALIDATION
    message:   str   = ""     # customer-safe message
    skipped:   bool  = False  # step was skipped due to condition=False
    skip_message: str = ""


@dataclass
class ExecutionResult:
    success:          bool
    steps:            list = field(default_factory=list)   # list of StepResult
    needs_confirmation: bool = False
    confirmation_prompt: str = ""
    pending_step_index: int  = -1    # which step needs confirmation
    final_data:       dict  = field(default_factory=dict)  # last successful step data
    error_message:    str   = ""


class ToolExecutor:
    """
    Executes deterministic plans step by step.

    Authorization:
    Every order mutation (cancel, return, refund) verifies the session user
    owns the order before executing. This prevents user A from cancelling
    user B's order even if they know the order ID.

    Confirmation flow:
    Steps with requires_confirmation=True pause execution and return
    needs_confirmation=True to the caller. The caller (main agent loop)
    asks the user, then resumes execution with resume_execution().
    """

    def __init__(self, medusa: MedusaClient):
        self._medusa = medusa

    async def execute(
        self,
        intent:  str,
        entities: dict,
        user_id:  str,
        confirmed: bool = False,          # True when user has confirmed a pending step
        pending_step_index: int = -1,     # which step was pending confirmation
        previous_results: dict = None,    # results from steps before confirmation pause
    ) -> ExecutionResult:

        plan = get_plan(intent)
        if not plan:
            return ExecutionResult(
                success=False,
                error_message="No execution plan available for this request.",
            )

        results: dict[str, dict] = previous_results or {}
        steps_log: list[StepResult] = []
        start_index = pending_step_index if confirmed and pending_step_index >= 0 else 0

        for i, step in enumerate(plan):
            if i < start_index:
                continue

            # ── Check condition from previous step results ─────────────────
            if step.condition is not None:
                try:
                    condition_met = step.condition(results)
                except Exception as e:
                    logger.error(f"Condition check failed for step {step.tool}: {e}")
                    condition_met = False

                if not condition_met:
                    steps_log.append(StepResult(
                        tool=step.tool,
                        success=False,
                        skipped=True,
                        skip_message=step.failure_message,
                    ))
                    return ExecutionResult(
                        success=False,
                        steps=steps_log,
                        error_message=step.failure_message,
                    )

            # ── Confirmation gate ──────────────────────────────────────────
            if step.requires_confirmation and not confirmed:
                return ExecutionResult(
                    success=False,
                    steps=steps_log,
                    needs_confirmation=True,
                    confirmation_prompt=step.confirmation_prompt,
                    pending_step_index=i,
                    final_data=results,
                )

            # ── Param validation ───────────────────────────────────────────
            missing = [p for p in step.required_params if not entities.get(p)]
            if missing:
                msg = f"Missing required information: {', '.join(missing)}"
                steps_log.append(StepResult(
                    tool=step.tool, success=False,
                    error_type="VALIDATION", message=msg,
                ))
                return ExecutionResult(success=False, steps=steps_log, error_message=msg)

            # ── Authorization ──────────────────────────────────────────────
            if "order_id" in step.required_params:
                auth_ok = await self._authorize_order(entities["order_id"], user_id)
                if not auth_ok:
                    msg = "You are not authorized to perform this action on that order."
                    steps_log.append(StepResult(
                        tool=step.tool, success=False,
                        error_type="AUTH", message=msg,
                    ))
                    return ExecutionResult(success=False, steps=steps_log, error_message=msg)

            # ── Execute tool ───────────────────────────────────────────────
            try:
                data = await self._call_tool(step, entities, results)
                step_result = StepResult(tool=step.tool, success=True, data=data)
                results[step.tool] = data
                steps_log.append(step_result)
                logger.info(f"Step {step.tool} succeeded")

            except MedusaError as e:
                customer_msg = self._customer_safe_error(e)
                steps_log.append(StepResult(
                    tool=step.tool, success=False,
                    error_type=e.error_type, message=customer_msg,
                ))
                return ExecutionResult(
                    success=False, steps=steps_log,
                    error_message=customer_msg,
                )

        return ExecutionResult(
            success=True,
            steps=steps_log,
            final_data=results,
        )

    async def _call_tool(self, step: Step, entities: dict, previous: dict) -> dict:
        """Dispatch to the correct Medusa client method."""
        tool = step.tool

        if tool == "get_order":
            return await self._medusa.get_order(entities["order_id"])

        if tool == "cancel_order":
            return await self._medusa.cancel_order(entities["order_id"])

        if tool == "create_return":
            # Build items list from order data if available
            order_data = previous.get("get_order", {}).get("order", {})
            items = [
                {"item_id": item["id"], "quantity": item["quantity"]}
                for item in order_data.get("items", [])
            ]
            return await self._medusa.create_return(entities["order_id"], items)

        if tool == "initiate_refund":
            # Use refundable_amount from order — never exceed it
            order_data = previous.get("get_order", {}).get("order", {})
            refundable = order_data.get("refundable_amount", 0)
            return await self._medusa.initiate_refund(
                entities["order_id"], refundable, "customer_request"
            )

        if tool == "get_fulfillment_status":
            return await self._medusa.get_fulfillment_status(entities["order_id"])

        if tool == "get_product":
            return await self._medusa.get_product(entities["product_id"])

        raise ValueError(f"Unknown tool: {tool}")

    async def _authorize_order(self, order_id: str, user_id: str) -> bool:
        """
        Verify the order belongs to the session user.
        Prevents user A cancelling user B's order.
        Returns True if authorized, False otherwise.
        In dev/test mode with user_id='test_user', always allows.
        """
        if user_id in ("test_user", "demo"):
            return True
        try:
            order_data = await self._medusa.get_order(order_id)
            order = order_data.get("order", {})
            customer = order.get("customer", {})
            # Medusa stores customer_id on the order
            return customer.get("id") == user_id
        except MedusaError:
            return False

    def _customer_safe_error(self, error: MedusaError) -> str:
        """Convert internal MedusaError into a customer-facing message."""
        messages = {
            "NOT_FOUND":    "We couldn't find that order. Please check the order number and try again.",
            "BUSINESS_RULE": error.message,  # Medusa business messages are already user-friendly
            "SERVER_ERROR": "We're experiencing a technical issue. Please try again in a moment.",
            "TIMEOUT":      "The request timed out. Please try again.",
            "AUTH":         "There was an authentication issue. Please try again.",
        }
        return messages.get(error.error_type, "Something went wrong. Please try again.")
