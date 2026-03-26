# backend/evaluation/logger.py
# ─────────────────────────────────────────────────────────────────────────────
# Single responsibility: log evaluation data per conversation turn.
# Runs ASYNCHRONOUSLY after the response is sent to the user.
# Never blocks the critical path.
# ─────────────────────────────────────────────────────────────────────────────

import asyncio
import json
import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

LOG_DIR = Path(__file__).parent.parent.parent / "evaluation" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)


class EvalLogger:

    def __init__(self):
        self._buffer: list[dict] = []
        self._flush_threshold = 10  # flush to disk every 10 records

    def log_async(self, record: dict):
        """
        Schedule evaluation logging as a background task.
        Call AFTER sending response to user — never before.
        """
        asyncio.create_task(self._log(record))

    async def _log(self, record: dict):
        try:
            record["logged_at"] = datetime.utcnow().isoformat()
            record["record_id"] = str(uuid.uuid4())
            self._buffer.append(record)
            if len(self._buffer) >= self._flush_threshold:
                await self._flush()
        except Exception as e:
            logger.error(f"Eval logging failed: {e}")

    async def _flush(self):
        if not self._buffer:
            return
        log_file = LOG_DIR / f"eval_{datetime.utcnow().strftime('%Y%m%d')}.jsonl"
        with open(log_file, "a") as f:
            for record in self._buffer:
                f.write(json.dumps(record, default=str) + "\n")
        self._buffer.clear()

    async def flush_now(self):
        """Force flush — call on app shutdown."""
        await self._flush()

    def build_record(
        self,
        session_id:          str,
        user_message:        str,
        predicted_intent:    str,
        confidence:          float,
        predicted_entities:  dict,
        route_taken:         str,
        tool_called:         Optional[str],
        tool_success:        bool,
        plan_completed:      bool,
        rag_hit:             bool,
        rag_source_ids:      list,
        conversation_resolved: bool,
        was_escalated:       bool,
        latency_ms:          float,
        llm_calls:           int,
        response_text:       str,
    ) -> dict:
        """Build a structured evaluation record for logging."""
        return {
            "session_id":             session_id,
            "turn_id":                str(uuid.uuid4()),
            "user_message":           user_message,
            "predicted_intent":       predicted_intent,
            "confidence":             confidence,
            "predicted_entities":     predicted_entities,
            "route_taken":            route_taken,
            "tool_called":            tool_called,
            "tool_success":           tool_success,
            "plan_completed":         plan_completed,
            "rag_hit":                rag_hit,
            "rag_source_ids":         rag_source_ids,
            "conversation_resolved":  conversation_resolved,
            "was_escalated":          was_escalated,
            "latency_ms":             latency_ms,
            "llm_calls":              llm_calls,
            "response_length_chars":  len(response_text),
        }
