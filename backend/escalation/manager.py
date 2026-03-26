# backend/escalation/manager.py
# ─────────────────────────────────────────────────────────────────────────────
# Single responsibility: handle escalation to human agents.
# Creates support tickets. Stores conversation history with ticket.
# In production: integrate with Freshdesk, Zendesk, or similar.
# ─────────────────────────────────────────────────────────────────────────────

import uuid
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from backend.conversation.manager import ConversationSession

logger = logging.getLogger(__name__)


@dataclass
class SupportTicket:
    ticket_id:        str
    session_id:       str
    user_id:          str
    trigger:          str           # why escalation happened
    intent:           str           # what user was trying to do
    conversation:     list          # full history
    entities:         dict          # extracted entities
    created_at:       datetime = field(default_factory=datetime.utcnow)
    status:           str = "open"  # open | assigned | resolved


class EscalationManager:
    """
    Manages escalation tickets.
    Currently stores in memory — replace with API call to ticketing system.
    """

    def __init__(self):
        self._tickets: dict[str, SupportTicket] = {}

    async def escalate(
        self,
        session: ConversationSession,
        trigger: str,
        intent: str,
    ) -> SupportTicket:

        ticket_id = f"TKT-{str(uuid.uuid4())[:8].upper()}"

        # Serialize conversation for ticket
        conversation_log = [
            {
                "role":      t.role,
                "content":   t.content,
                "timestamp": t.timestamp.isoformat(),
            }
            for t in session.history
        ]

        ticket = SupportTicket(
            ticket_id=ticket_id,
            session_id=session.session_id,
            user_id=session.user_id,
            trigger=trigger,
            intent=intent,
            conversation=conversation_log,
            entities=session.entities.copy(),
        )

        self._tickets[ticket_id] = ticket
        logger.info(f"Escalation ticket created: {ticket_id} | trigger={trigger}")

        # In production, send to ticketing system here:
        # await self._notify_support_team(ticket)

        return ticket

    def get_ticket(self, ticket_id: str) -> Optional[SupportTicket]:
        return self._tickets.get(ticket_id)

    def list_open_tickets(self) -> list[SupportTicket]:
        return [t for t in self._tickets.values() if t.status == "open"]
