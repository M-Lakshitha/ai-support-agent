# backend/medusa/client.py
# ─────────────────────────────────────────────────────────────────────────────
# Single responsibility: all communication with Medusa v1 REST API.
# No AI logic here. No business decisions here.
# Every other module that needs commerce data calls THIS client.
# ─────────────────────────────────────────────────────────────────────────────

import os
import asyncio
import logging
from typing import Optional
from datetime import datetime, timedelta

import httpx
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

MEDUSA_BASE   = os.getenv("MEDUSA_BASE_URL", "http://localhost:9000")
ADMIN_EMAIL   = os.getenv("MEDUSA_ADMIN_EMAIL", "")
ADMIN_PASS    = os.getenv("MEDUSA_ADMIN_PASSWORD", "")
STATIC_TOKEN  = os.getenv("MEDUSA_API_TOKEN", "")


# ── Token cache ───────────────────────────────────────────────────────────────

class _TokenCache:
    def __init__(self):
        self.token: Optional[str] = STATIC_TOKEN or None
        self.expires_at: datetime = datetime.max  # static token never expires

    def is_valid(self) -> bool:
        return bool(self.token) and datetime.utcnow() < self.expires_at

    def set(self, token: str, ttl_seconds: int = 3600):
        self.token = token
        self.expires_at = datetime.utcnow() + timedelta(seconds=ttl_seconds - 60)


_token_cache = _TokenCache()


# ── Error types ───────────────────────────────────────────────────────────────

class MedusaError(Exception):
    """Base error for all Medusa client failures."""
    def __init__(self, error_type: str, message: str, status_code: int = 0):
        self.error_type   = error_type   # NOT_FOUND | BUSINESS_RULE | SERVER_ERROR | TIMEOUT | AUTH
        self.message      = message      # customer-safe message
        self.status_code  = status_code
        super().__init__(message)


# ── Response normaliser ───────────────────────────────────────────────────────

def _normalise(response: httpx.Response) -> dict:
    """
    Convert any Medusa HTTP response into a consistent dict.
    Medusa returns HTTP 200 even for business logic errors — so we inspect body.
    """
    if response.status_code == 401:
        raise MedusaError("AUTH", "Authentication failed — token may be expired", 401)

    if response.status_code == 404:
        raise MedusaError("NOT_FOUND", "The requested resource was not found", 404)

    if response.status_code == 422:
        body = response.json()
        msg = body.get("message", "Action not allowed due to a business rule")
        raise MedusaError("BUSINESS_RULE", msg, 422)

    if response.status_code >= 500:
        raise MedusaError("SERVER_ERROR", "Medusa service is temporarily unavailable", response.status_code)

    data = response.json()

    # Medusa sometimes embeds errors inside a 200 response
    if isinstance(data, dict) and data.get("errors"):
        raise MedusaError("BUSINESS_RULE", str(data["errors"][0]), 200)

    return data


# ── Retry helper ──────────────────────────────────────────────────────────────

async def _with_retry(fn, max_retries: int = 3):
    """
    Exponential backoff: 1s → 2s → 4s.
    Rationale: linear retry hammers a struggling service.
    Exponential gives it time to recover.
    Only retries on timeout/server errors — not on business logic errors.
    """
    for attempt in range(max_retries):
        try:
            return await fn()
        except MedusaError as e:
            if e.error_type in ("NOT_FOUND", "BUSINESS_RULE", "AUTH"):
                raise  # don't retry deterministic failures
            if attempt == max_retries - 1:
                raise
            wait = 2 ** attempt  # 1, 2, 4
            logger.warning(f"Medusa call failed (attempt {attempt + 1}), retrying in {wait}s: {e}")
            await asyncio.sleep(wait)
        except httpx.TimeoutException:
            if attempt == max_retries - 1:
                raise MedusaError("TIMEOUT", "Medusa service timed out — please try again")
            await asyncio.sleep(2 ** attempt)


# ── Main client ───────────────────────────────────────────────────────────────

class MedusaClient:
    """
    The only interface between the AI agent and Medusa.
    Instantiate once at application startup and inject via dependency injection.
    """

    def __init__(self):
        self._client = httpx.AsyncClient(
            base_url=MEDUSA_BASE,
            timeout=float(os.getenv("MEDUSA_TIMEOUT_SECONDS", "10")),
        )

    async def _headers(self) -> dict:
        if not _token_cache.is_valid():
            await self._refresh_token()
        return {
            "Authorization": f"Bearer {_token_cache.token}",
            "Content-Type":  "application/json",
        }

    async def _refresh_token(self):
        try:
            r = await self._client.post(
                "/admin/auth/token",
                json={"email": ADMIN_EMAIL, "password": ADMIN_PASS},
            )
            data = r.json()
            token = data.get("access_token") or data.get("token")
            if not token:
                raise MedusaError("AUTH", "Could not obtain Medusa auth token")
            _token_cache.set(token)
            logger.info("Medusa token refreshed successfully")
        except httpx.RequestError as e:
            raise MedusaError("AUTH", f"Could not connect to Medusa: {e}")

    # ── Orders ────────────────────────────────────────────────────────────────

    async def get_order(self, order_id: str) -> dict:
        """
        Returns full order object including:
        - status (UNCONFIRMED | UNFULFILLED | FULFILLED | CANCELLED)
        - items, customer, shipping address
        - payment: captured amount, refundable_amount
        - fulfillments with tracking
        """
        async def _call():
            h = await self._headers()
            r = await self._client.get(f"/admin/orders/{order_id}", headers=h)
            return _normalise(r)

        return await _with_retry(_call)

    async def cancel_order(self, order_id: str) -> dict:
        """
        Cancel an order.
        Medusa only allows this for UNFULFILLED or UNCONFIRMED orders.
        If already shipped → raises MedusaError(BUSINESS_RULE).
        Caller must check order status first and handle this case.
        """
        async def _call():
            h = await self._headers()
            r = await self._client.post(f"/admin/orders/{order_id}/cancel", headers=h)
            return _normalise(r)

        return await _with_retry(_call)

    async def create_return(self, order_id: str, items: list, reason: str = "customer_request") -> dict:
        """
        Create a return request.
        items: [{"item_id": "...", "quantity": 1}]
        Returns are two-step in Medusa:
        Step 1 (this call): customer requests return
        Step 2: merchant marks as received — handled by support team, not agent
        """
        async def _call():
            h = await self._headers()
            r = await self._client.post(
                "/admin/returns",
                headers=h,
                json={"order_id": order_id, "items": items, "reason": reason},
            )
            return _normalise(r)

        return await _with_retry(_call)

    async def initiate_refund(self, order_id: str, amount: int, reason: str = "customer_request") -> dict:
        """
        Initiate a refund.
        amount is in smallest currency unit (paise, cents).
        CRITICAL: amount must not exceed order.refundable_amount.
        Caller is responsible for this check before calling.
        """
        async def _call():
            h = await self._headers()
            r = await self._client.post(
                f"/admin/orders/{order_id}/refund",
                headers=h,
                json={"amount": amount, "reason": reason},
            )
            return _normalise(r)

        return await _with_retry(_call)

    async def get_fulfillment_status(self, order_id: str) -> dict:
        """
        Get fulfillment/delivery tracking information for an order.
        Returns fulfillments array with tracking numbers and shipment status.
        """
        async def _call():
            h = await self._headers()
            r = await self._client.get(
                f"/admin/orders/{order_id}?expand=fulfillments",
                headers=h,
            )
            return _normalise(r)

        return await _with_retry(_call)

    async def get_product(self, product_id: str) -> dict:
        """Get product details for PRODUCT_INQUIRY intent."""
        async def _call():
            h = await self._headers()
            r = await self._client.get(f"/admin/products/{product_id}", headers=h)
            return _normalise(r)

        return await _with_retry(_call)

    async def close(self):
        await self._client.aclose()
