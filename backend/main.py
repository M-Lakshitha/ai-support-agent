# backend/main.py
# ─────────────────────────────────────────────────────────────────────────────
# Entry point. Wires all layers together.
# Each layer is injected — no layer imports another directly.
# Request flow:
#   validate → detect → route → [rag | tools | clarify | escalate] → respond → log
# ─────────────────────────────────────────────────────────────────────────────

import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Layer imports ─────────────────────────────────────────────────────────────
from backend.medusa.client        import MedusaClient
from backend.conversation.manager import ConversationManager
from backend.detection.detector   import IntentDetector
from backend.security.validator   import validate_message
from backend.routing.router       import route as router_route, Route, SMALL_TALK_RESPONSES
from backend.rag.pipeline         import RAGPipeline
from backend.tools.executor       import ToolExecutor
from backend.response.generator   import ResponseGenerator
from backend.escalation.manager   import EscalationManager
from backend.evaluation.logger    import EvalLogger
from config.thresholds            import RAG_TOP_K, RAG_MIN_SIMILARITY_THRESHOLD

# ── App-level singletons (created once at startup) ───────────────────────────

medusa      = MedusaClient()
conv_mgr    = ConversationManager()
detector    = IntentDetector()
rag         = RAGPipeline(
    docs_dir=str(os.path.join(os.path.dirname(__file__), "rag", "documents")),
    top_k=RAG_TOP_K,
    min_similarity=RAG_MIN_SIMILARITY_THRESHOLD,
)
responder   = ResponseGenerator()
escalation  = EscalationManager()
eval_logger = EvalLogger()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Support agent starting up...")
    yield
    logger.info("Shutting down — flushing eval logs...")
    await eval_logger.flush_now()
    await medusa.close()


app = FastAPI(
    title="AI Customer Support Agent",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response models ─────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message:    str
    session_id: Optional[str] = None
    user_id:    str = "test_user"
    confirmed:  bool = False              # user confirmed a pending action
    pending_step_index: int = -1          # which step was pending


class ChatResponse(BaseModel):
    response:           str
    session_id:         str
    intent:             str
    route:              str
    needs_confirmation: bool = False
    confirmation_prompt: str = ""
    pending_step_index:  int = -1
    ticket_id:          Optional[str] = None
    resolved:           bool = False


# ── Rate limiting (simple in-memory) ─────────────────────────────────────────

_rate_store: dict[str, list[float]] = {}
RATE_LIMIT = int(os.getenv("RATE_LIMIT_PER_MINUTE", "30"))
SESSION_RATE_LIMIT = 10  # max messages per session per minute


def check_rate_limit(user_id: str, session_id: str) -> tuple[bool, str]:
    """
    Two-level rate limiting:
    1. Per user per minute — prevents one user hammering the API
    2. Per session per minute — prevents conversation flooding
    Returns (is_allowed, reason)
    """
    now = time.time()

    # User-level limit
    user_window = _rate_store.get(user_id, [])
    user_window = [t for t in user_window if now - t < 60]
    if len(user_window) >= RATE_LIMIT:
        return False, "user_rate_limit"
    user_window.append(now)
    _rate_store[user_id] = user_window

    # Session-level limit
    session_key = f"session_{session_id}"
    sess_window = _rate_store.get(session_key, [])
    sess_window = [t for t in sess_window if now - t < 60]
    if len(sess_window) >= SESSION_RATE_LIMIT:
        return False, "session_rate_limit"
    sess_window.append(now)
    _rate_store[session_key] = sess_window

    return True, ""


# ── Main chat endpoint ────────────────────────────────────────────────────────

@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    start_time = time.time()
    llm_calls  = 0

    # ── Rate limit ─────────────────────────────────────────────────────────
    session = conv_mgr.get_or_create(req.session_id, req.user_id)
    allowed, limit_reason = check_rate_limit(req.user_id, session.session_id)
    if not allowed:
        raise HTTPException(429, f"Too many requests ({limit_reason}). Please wait a moment.")

    # ── Security: validate + sanitize input ───────────────────────────────
    validation = validate_message(req.message)
    if not validation.is_valid:
        if validation.rejection_reason == "prompt_injection":
            return ChatResponse(
                response=responder.injection_blocked_message(),
                session_id=session.session_id,
                intent="OUT_OF_SCOPE",
                route="BLOCKED",
            )
        raise HTTPException(400, "Invalid message")

    message = validation.sanitized_message
    conv_mgr.add_user_message(session, message)

    # ── Detection (1 LLM call) ────────────────────────────────────────────
    recent_history = conv_mgr.get_recent_history_for_prompt(session, n_turns=2)
    detection = await detector.detect(
        message=message,
        session_entities=session.entities,
        recent_history=recent_history,
    )
    llm_calls += 1

    # Merge detected entities into session
    conv_mgr.update_entities(session, detection.entities)

    # ── Routing (pure logic) ──────────────────────────────────────────────
    routing = router_route(detection, session)

    # ── Execute route ─────────────────────────────────────────────────────

    response_text   = ""
    ticket_id       = None
    resolved        = False
    tool_called     = None
    tool_success    = False
    plan_completed  = False
    rag_hit         = False
    rag_source_ids  = []
    needs_confirm   = False
    confirm_prompt  = ""
    pending_idx     = -1

    # ── SMALL_TALK ─────────────────────────────────────────────────────────
    if routing.route == Route.SMALL_TALK:
        response_text = routing.small_talk_response
        resolved      = True  # small talk is always "resolved"

    # ── CLARIFY ────────────────────────────────────────────────────────────
    elif routing.route == Route.CLARIFY:
        response_text = responder.clarification(routing.clarification_msg)

    # ── RAG ────────────────────────────────────────────────────────────────
    elif routing.route == Route.RAG:
        rag_result = await rag.answer(
            message,
            conversation_history=conv_mgr.get_recent_history_for_prompt(session, n_turns=2),
        )
        llm_calls += 1
        rag_hit       = rag_result.hit_above_threshold
        rag_source_ids = rag_result.source_ids

        if not rag_result.hit_above_threshold:
            # Similarity too low — escalate instead of hallucinating
            ticket = await escalation.escalate(session, "rag_no_match", detection.intent)
            ticket_id = ticket.ticket_id
            conv_mgr.mark_escalated(session)
            response_text = responder.escalation_message()
        else:
            response_text = rag_result.answer
            resolved = True
            conv_mgr.mark_resolved(session)

    # ── TOOL EXECUTION ─────────────────────────────────────────────────────
    elif routing.route == Route.TOOL_EXECUTION:
        executor = ToolExecutor(medusa)

        # Resuming after user confirmation?
        exec_result = await executor.execute(
            intent=detection.intent,
            entities=session.entities,
            user_id=session.user_id,
            confirmed=req.confirmed,
            pending_step_index=req.pending_step_index,
            previous_results=None,
        )

        if exec_result.needs_confirmation:
            # Pause — ask user to confirm before executing
            needs_confirm  = True
            confirm_prompt = exec_result.confirmation_prompt
            pending_idx    = exec_result.pending_step_index
            response_text  = responder.confirmation_request(confirm_prompt)

        elif exec_result.success:
            tool_called    = detection.intent
            tool_success   = True
            plan_completed = True
            resolved       = True
            conv_mgr.mark_resolved(session)
            conv_mgr.reset_failed_attempts(session)
            response_text  = await responder.generate(
                query=message,
                action=detection.intent,
                result=exec_result.final_data,
                intent=detection.intent,
                use_template=True,
            )
            llm_calls += 1

        else:
            # Tool failed — increment failure count
            conv_mgr.increment_failed_attempts(session)
            response_text = await responder.generate(
                query=message,
                action=f"{detection.intent}_failed",
                result={"error": exec_result.error_message},
            )
            llm_calls += 1

    # ── ESCALATE ───────────────────────────────────────────────────────────
    elif routing.route == Route.ESCALATE:
        ticket = await escalation.escalate(
            session, routing.escalation_trigger, detection.intent
        )
        ticket_id = ticket.ticket_id
        conv_mgr.mark_escalated(session)
        response_text = responder.escalation_message()

    # ── Add response to history ────────────────────────────────────────────
    conv_mgr.add_assistant_message(session, response_text)

    # ── Async evaluation logging (non-blocking) ────────────────────────────
    latency_ms = (time.time() - start_time) * 1000
    eval_record = eval_logger.build_record(
        session_id=session.session_id,
        user_message=message,
        predicted_intent=detection.intent,
        confidence=detection.confidence,
        predicted_entities=detection.entities,
        route_taken=routing.route.value,
        tool_called=tool_called,
        tool_success=tool_success,
        plan_completed=plan_completed,
        rag_hit=rag_hit,
        rag_source_ids=rag_source_ids,
        conversation_resolved=resolved,
        was_escalated=(routing.route == Route.ESCALATE),
        latency_ms=latency_ms,
        llm_calls=llm_calls,
        response_text=response_text,
    )
    eval_logger.log_async(eval_record)

    return ChatResponse(
        response=response_text,
        session_id=session.session_id,
        intent=detection.intent,
        route=routing.route.value,
        needs_confirmation=needs_confirm,
        confirmation_prompt=confirm_prompt,
        pending_step_index=pending_idx,
        ticket_id=ticket_id,
        resolved=resolved,
    )


# ── Evaluation dashboard endpoint ─────────────────────────────────────────────

@app.get("/dashboard")
async def dashboard():
    """Returns aggregated metrics from eval logs. Used by the frontend dashboard."""
    import json
    from pathlib import Path

    log_dir = Path(__file__).parent.parent / "evaluation" / "logs"
    records = []

    for log_file in sorted(log_dir.glob("eval_*.jsonl")):
        with open(log_file) as f:
            for line in f:
                try:
                    records.append(json.loads(line))
                except Exception:
                    pass

    if not records:
        return {"message": "No evaluation data yet. Run some conversations first."}

    total = len(records)
    intent_correct = sum(1 for r in records if r.get("intent_correct", False))
    resolved       = sum(1 for r in records if r.get("conversation_resolved", False))
    escalated      = sum(1 for r in records if r.get("was_escalated", False))
    rag_records    = [r for r in records if r.get("route_taken") == "RAG"]
    rag_hits       = sum(1 for r in rag_records if r.get("rag_hit", False))
    latencies      = [r.get("latency_ms", 0) for r in records]

    return {
        "total_conversations":      total,
        "intent_accuracy":          round(intent_correct / total, 3) if total else 0,
        "task_completion_rate":     round(resolved / total, 3) if total else 0,
        "escalation_rate":          round(escalated / total, 3) if total else 0,
        "rag_hit_rate":             round(rag_hits / len(rag_records), 3) if rag_records else None,
        "avg_latency_ms":           round(sum(latencies) / len(latencies), 1) if latencies else 0,
        "p95_latency_ms":           round(sorted(latencies)[int(len(latencies) * 0.95)], 1) if latencies else 0,
        "avg_llm_calls_per_turn":   round(sum(r.get("llm_calls", 0) for r in records) / total, 2) if total else 0,
    }


# ── Health check ──────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "version": "1.0.0"}


# ── Run ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)