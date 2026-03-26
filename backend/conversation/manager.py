# backend/conversation/manager.py
# ─────────────────────────────────────────────────────────────────────────────
# Single responsibility: manage conversation session state.
# Does NOT make LLM calls. Does NOT call APIs.
# All other modules receive a session object and update it.
# ─────────────────────────────────────────────────────────────────────────────

import uuid
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class Turn:
    role: str           # "user" | "assistant"
    content: str
    timestamp: datetime = field(default_factory=datetime.utcnow)
    # Compressed summary stored alongside raw — used for prompt context
    summary: Optional[str] = None


@dataclass
class ConversationSession:
    session_id:        str
    user_id:           str
    history:           list = field(default_factory=list)     # list of Turn
    entities:          dict = field(default_factory=dict)     # persisted across turns
    turn_count:        int  = 0
    failed_attempts:   int  = 0
    resolution_status: str  = "open"   # open | resolved | escalated
    created_at:        datetime = field(default_factory=datetime.utcnow)
    last_active:       datetime = field(default_factory=datetime.utcnow)


class ConversationManager:
    """
    In-memory session store.
    In production: replace _sessions dict with Redis or a database.
    The interface (get_session, update_session) stays the same.
    """

    def __init__(self):
        self._sessions: dict[str, ConversationSession] = {}

    def create_session(self, user_id: str) -> ConversationSession:
        session_id = str(uuid.uuid4())
        session = ConversationSession(session_id=session_id, user_id=user_id)
        self._sessions[session_id] = session
        logger.info(f"Session created: {session_id} for user {user_id}")
        return session

    def get_session(self, session_id: str) -> Optional[ConversationSession]:
        return self._sessions.get(session_id)

    def get_or_create(self, session_id: Optional[str], user_id: str) -> ConversationSession:
        if session_id and session_id in self._sessions:
            return self._sessions[session_id]
        return self.create_session(user_id)

    def add_user_message(self, session: ConversationSession, content: str):
        session.history.append(Turn(role="user", content=content))
        session.turn_count += 1
        session.last_active = datetime.utcnow()

    def add_assistant_message(self, session: ConversationSession, content: str):
        session.history.append(Turn(role="assistant", content=content))
        session.last_active = datetime.utcnow()

    def update_entities(self, session: ConversationSession, new_entities: dict):
        """
        Merge new entities into session.
        Existing values are NOT overwritten unless new value is non-null.
        Rationale: user said order_id=48291 in turn 1 — keep it in turn 4.
        """
        for key, value in new_entities.items():
            if value is not None:
                session.entities[key] = value

    def increment_failed_attempts(self, session: ConversationSession):
        session.failed_attempts += 1

    def reset_failed_attempts(self, session: ConversationSession):
        session.failed_attempts = 0

    def mark_resolved(self, session: ConversationSession):
        session.resolution_status = "resolved"

    def mark_escalated(self, session: ConversationSession):
        session.resolution_status = "escalated"

    def get_recent_history_for_prompt(self, session: ConversationSession, n_turns: int = 2) -> list:
        """
        Return the last N turns in a format suitable for the detection prompt.
        Uses compressed summaries where available to reduce token usage.
        Rationale: last 2 turns covers immediate context.
        Full history grows unboundedly — sending all of it would be expensive
        and mostly irrelevant after turn 3.
        """
        messages = session.history[-(n_turns * 2):]  # n_turns × (user + assistant)
        return [
            {"role": t.role, "content": t.summary or t.content[:200]}
            for t in messages
        ]
