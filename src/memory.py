"""Thread-safe in-memory conversation store for multi-turn follow-up questions."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

DEFAULT_MAX_TURNS = 6
DEFAULT_MAX_SESSIONS = 500
DEFAULT_TTL_SECONDS = 3600.0


@dataclass(frozen=True)
class ConversationTurn:
    """A single user question and assistant answer stored in session history."""

    question: str
    answer: str
    answerable: bool
    doc_ids: list[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        """Serialize turn to a JSON-friendly dictionary."""
        return asdict(self)


def format_history(turns: Sequence[ConversationTurn]) -> str:
    """Render recent conversation turns into a compact prompt block."""
    if not turns:
        return ""
    lines: list[str] = []
    for idx, turn in enumerate(turns, start=1):
        docs_note = f" [cited: {', '.join(turn.doc_ids)}]" if turn.doc_ids else ""
        lines.append(f"Turn {idx} User: {turn.question}")
        lines.append(f"Turn {idx} Assistant{docs_note}: {turn.answer}")
    return "\n".join(lines)


class ConversationMemory:
    """Bounded, TTL-aware, thread-safe per-session conversation memory."""

    def __init__(
        self,
        *,
        max_turns: int = DEFAULT_MAX_TURNS,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
        ttl_seconds: float | None = DEFAULT_TTL_SECONDS,
    ) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be >= 1.")
        if max_sessions < 1:
            raise ValueError("max_sessions must be >= 1.")
        self.max_turns = max_turns
        self.max_sessions = max_sessions
        self.ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, tuple[float, list[ConversationTurn]]] = OrderedDict()

    def _prune_expired_locked(self, now: float) -> None:
        if self.ttl_seconds is None:
            return
        expired = [
            sid
            for sid, (last_access, _) in self._sessions.items()
            if (now - last_access) > self.ttl_seconds
        ]
        for sid in expired:
            del self._sessions[sid]

    def get_history(self, session_id: str) -> list[ConversationTurn]:
        """Return a snapshot list of recent turns for ``session_id``."""
        now = time.time()
        with self._lock:
            self._prune_expired_locked(now)
            entry = self._sessions.get(session_id)
            if entry is None:
                return []
            _, turns = entry
            self._sessions.move_to_end(session_id)
            self._sessions[session_id] = (now, turns)
            return list(turns)

    def add_turn(
        self,
        session_id: str,
        question: str,
        answer: str,
        answerable: bool,
        doc_ids: Sequence[str] | None = None,
    ) -> ConversationTurn:
        """Append a turn to ``session_id``, enforcing ``max_turns`` and LRU ``max_sessions``."""
        now = time.time()
        turn = ConversationTurn(
            question=question,
            answer=answer,
            answerable=answerable,
            doc_ids=list(doc_ids or []),
            timestamp=now,
        )
        with self._lock:
            self._prune_expired_locked(now)
            if session_id in self._sessions:
                _, turns = self._sessions[session_id]
                self._sessions.move_to_end(session_id)
            else:
                if len(self._sessions) >= self.max_sessions:
                    self._sessions.popitem(last=False)
                turns = []

            turns.append(turn)
            if len(turns) > self.max_turns:
                turns = turns[-self.max_turns :]
            self._sessions[session_id] = (now, turns)
        return turn

    def clear_session(self, session_id: str) -> bool:
        """Delete a session's history; returns True if the session existed."""
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def session_count(self) -> int:
        """Return the number of active non-expired sessions."""
        now = time.time()
        with self._lock:
            self._prune_expired_locked(now)
            return len(self._sessions)
