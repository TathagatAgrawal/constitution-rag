"""The conversation graph (LangGraph).

    START ──(no earlier messages)──▶ passthrough ──┐
      └────(follow-up)─────────────▶ rewrite ──────┴──▶ answer ──▶ END

- ``rewrite`` turns a follow-up into a standalone question with the complete chat
  history (one router-model call); a chat's first message skips it.
- ``answer`` runs the existing single-question pipeline (routing, retrieval,
  generation, citation verification) on the standalone question.
- State is checkpointed per chat (``thread_id`` = chat id). Each assistant
  message stores the full structured answer, so later features (e.g. exporting a
  report of the conversation) can be added as another node reading this state.
"""

from __future__ import annotations

import operator
import time
from datetime import UTC, datetime
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph


class ChatState(TypedDict, total=False):
    """State of one chat. ``messages`` only ever grows (append reducer)."""

    messages: Annotated[list[dict], operator.add]
    question: str
    standalone: str
    rewritten: bool
    rewrite_model: str
    rewrite_error: str
    rewrite_ms: int


def _now() -> str:
    """Return the current UTC time as an ISO string."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def build_graph(answerer, rewriter, checkpointer):
    """Compile the conversation graph with the given pipeline, rewriter and checkpointer."""

    def has_history(state: ChatState) -> str:
        """Route follow-ups to the rewriter and first messages straight to answering."""
        return "rewrite" if state.get("messages") else "passthrough"

    def passthrough(state: ChatState) -> dict:
        """Use the first message as typed."""
        return {
            "standalone": state["question"],
            "rewritten": False,
            "rewrite_model": "",
            "rewrite_error": "",
            "rewrite_ms": 0,
        }

    def rewrite(state: ChatState) -> dict:
        """Make a follow-up standalone using the complete history."""
        started = time.perf_counter()
        r = rewriter.rewrite(state["question"], state.get("messages", []))
        return {
            "standalone": r.question,
            "rewritten": r.rewritten,
            "rewrite_model": r.model,
            "rewrite_error": r.error,
            "rewrite_ms": int((time.perf_counter() - started) * 1000),
        }

    def answer(state: ChatState) -> dict:
        """Answer the standalone question and record the turn."""
        response = answerer.ask(state["standalone"])
        at = _now()
        return {
            "messages": [
                {"role": "user", "text": state["question"], "at": at},
                {
                    "role": "assistant",
                    "question": state["question"],
                    "standalone": state["standalone"],
                    "rewritten": state.get("rewritten", False),
                    "rewrite_model": state.get("rewrite_model", ""),
                    "rewrite_error": state.get("rewrite_error", ""),
                    "rewrite_ms": state.get("rewrite_ms", 0),
                    "response": response.model_dump(),
                    "at": at,
                },
            ]
        }

    g = StateGraph(ChatState)
    g.add_node("passthrough", passthrough)
    g.add_node("rewrite", rewrite)
    g.add_node("answer", answer)
    g.add_conditional_edges(START, has_history, ["rewrite", "passthrough"])
    g.add_edge("passthrough", "answer")
    g.add_edge("rewrite", "answer")
    g.add_edge("answer", END)
    return g.compile(checkpointer=checkpointer)
