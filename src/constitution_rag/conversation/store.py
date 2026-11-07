"""Chat storage and the conversation service used by the API.

Chats belong to an anonymous id generated in the browser (no accounts). The chat
list lives in a small ``chats`` table; each chat's messages live in LangGraph's
checkpointer, in the same SQLite file. The connection allows cross-thread use
(the web server answers on worker threads) and a lock serialises access.
"""

from __future__ import annotations

import re
import sqlite3
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from constitution_rag.conversation.graph import build_graph

_ID = re.compile(r"^[A-Za-z0-9-]{8,64}$")
TITLE_CHARS = 80


class NotFound(LookupError):
    """The chat does not exist or belongs to someone else."""


@dataclass
class Chat:
    """One chat in a user's list."""

    id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int


def valid_id(value: str) -> bool:
    """Return True for an acceptable user or chat id (uuid-like)."""
    return bool(_ID.match(value or ""))


def _now() -> str:
    """Return the current UTC time as an ISO string."""
    return datetime.now(UTC).isoformat(timespec="seconds")


class ChatStore:
    """Chat metadata plus the LangGraph checkpointer, in one SQLite file."""

    def __init__(self, path: Path) -> None:
        """Open (or create) the database and both sets of tables."""
        path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.RLock()
        with self.lock:
            self.con.execute(
                """CREATE TABLE IF NOT EXISTS chats (
                       id TEXT PRIMARY KEY, user_id TEXT NOT NULL, title TEXT NOT NULL,
                       created_at TEXT NOT NULL, updated_at TEXT NOT NULL, message_count INTEGER NOT NULL)"""
            )
            self.con.execute("CREATE INDEX IF NOT EXISTS chats_user ON chats(user_id, updated_at)")
            self.con.commit()
        self.checkpointer = SqliteSaver(self.con)
        self.checkpointer.setup()

    def create(self, user_id: str, title: str = "New chat") -> Chat:
        """Create an empty chat for a user."""
        now = _now()
        chat = Chat(str(uuid.uuid4()), title, now, now, 0)
        with self.lock:
            self.con.execute(
                "INSERT INTO chats VALUES (?, ?, ?, ?, ?, ?)",
                (chat.id, user_id, chat.title, chat.created_at, chat.updated_at, 0),
            )
            self.con.commit()
        return chat

    def list(self, user_id: str) -> list[Chat]:
        """Return a user's chats, most recently active first."""
        with self.lock:
            rows = self.con.execute(
                "SELECT id, title, created_at, updated_at, message_count FROM chats WHERE user_id = ? "
                "ORDER BY updated_at DESC",
                (user_id,),
            ).fetchall()
        return [Chat(*r) for r in rows]

    def get(self, user_id: str, chat_id: str) -> Chat:
        """Return a chat owned by the user, or raise NotFound."""
        with self.lock:
            row = self.con.execute(
                "SELECT id, title, created_at, updated_at, message_count FROM chats WHERE id = ? AND user_id = ?",
                (chat_id, user_id),
            ).fetchone()
        if row is None:
            raise NotFound(chat_id)
        return Chat(*row)

    def touch(self, chat: Chat, first_question: str | None, added: int) -> Chat:
        """Update a chat after a turn; the first question becomes its title."""
        title = chat.title
        if first_question and chat.message_count == 0:
            title = first_question.strip()
            title = title if len(title) <= TITLE_CHARS else title[: TITLE_CHARS - 1].rstrip() + "…"
        now = _now()
        with self.lock:
            self.con.execute(
                "UPDATE chats SET title = ?, updated_at = ?, message_count = message_count + ? WHERE id = ?",
                (title, now, added, chat.id),
            )
            self.con.commit()
        return Chat(chat.id, title, chat.created_at, now, chat.message_count + added)

    def delete(self, user_id: str, chat_id: str) -> None:
        """Delete a chat and its stored messages."""
        self.get(user_id, chat_id)
        with self.lock:
            self.checkpointer.delete_thread(chat_id)
            self.con.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
            self.con.commit()


class ConversationService:
    """Runs the conversation graph for a user's chat."""

    def __init__(self, store: ChatStore, answerer, rewriter) -> None:
        """Compile the graph against the store's checkpointer."""
        self.store = store
        self.graph = build_graph(answerer, rewriter, store.checkpointer)

    @staticmethod
    def _config(chat_id: str) -> dict:
        """Return the LangGraph config selecting a chat's thread."""
        return {"configurable": {"thread_id": chat_id}}

    def messages(self, user_id: str, chat_id: str) -> list[dict]:
        """Return all messages of a chat the user owns."""
        self.store.get(user_id, chat_id)
        with self.store.lock:
            state = self.graph.get_state(self._config(chat_id))
        return list(state.values.get("messages", []))

    def send(self, user_id: str, chat_id: str, question: str) -> tuple[Chat, dict]:
        """Add a user message to a chat and return the chat and the assistant message."""
        chat = self.store.get(user_id, chat_id)
        with self.store.lock:
            result = self.graph.invoke({"question": question}, self._config(chat_id))
        chat = self.store.touch(chat, question, 2)
        return chat, result["messages"][-1]


def chat_dict(chat: Chat) -> dict:
    """Serialise a chat for the API."""
    return asdict(chat)
