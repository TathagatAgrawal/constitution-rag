"""Tests for follow-up rewriting, the conversation graph, chat storage and the chat API (no model calls)."""

import json
import uuid

import pytest

from constitution_rag import config
from constitution_rag.answer.schema import AnswerResponse, Source
from constitution_rag.conversation.rewrite import Rewriter, format_history
from constitution_rag.conversation.store import ChatStore, ConversationService, NotFound


class FakeAnswerer:
    """Pipeline stand-in that records the standalone questions it receives."""

    def __init__(self):
        """Start with no questions seen."""
        self.asked = []

    def ask(self, question):
        """Return a small answer citing Article 19(1)(a)."""
        self.asked.append(question)
        src = Source(
            provision_id="art:19:cl:1:sub:a",
            display_ref="Article 19(1)(a)",
            heading="h",
            breadcrumb="b",
            status="in_force",
            has_pending=False,
            verified=True,
            amended=False,
            status_label="In force",
            page=40,
        )
        return AnswerResponse(question=question, answer_type="answer", summary=f"answer to {question}", sources=[src])


class FakeClient:
    """Router-model stand-in: returns a canned rewrite, or fails like an exhausted quota."""

    def __init__(self, standalone=None, uses_context=True, fail=False):
        """Store the canned behaviour and record prompts."""
        self.standalone, self.uses_context, self.fail, self.prompts = standalone, uses_context, fail, []

    def generate_json(self, model, system, prompt, schema, temperature, max_output_tokens, thinking_level=None):
        """Return the canned JSON (or raise)."""
        self.prompts.append(prompt)
        if self.fail:
            raise RuntimeError("quota exhausted")
        return json.dumps({"standalone_question": self.standalone, "uses_context": self.uses_context}), {}


@pytest.fixture
def service(tmp_path):
    """Return a conversation service over a temporary database with fake answerer and rewriter."""
    client = FakeClient("What restrictions can be placed on freedom of speech under Article 19(1)(a)?")
    answerer = FakeAnswerer()
    svc = ConversationService(ChatStore(tmp_path / "c.sqlite"), answerer, Rewriter(config.load(), client))
    return svc, answerer, client


def test_first_message_skips_rewrite(service):
    """A chat's first message goes to the pipeline as typed, with no model call."""
    svc, answerer, client = service
    user = str(uuid.uuid4())
    chat = svc.store.create(user)
    _, msg = svc.send(user, chat.id, "What does Article 19(1)(a) protect?")
    assert msg["rewritten"] is False and answerer.asked == ["What does Article 19(1)(a) protect?"]
    assert client.prompts == []


def test_follow_up_uses_complete_history(service):
    """A follow-up is rewritten using every earlier turn, and the standalone question is answered."""
    svc, answerer, client = service
    user = str(uuid.uuid4())
    chat = svc.store.create(user)
    svc.send(user, chat.id, "What does Article 19(1)(a) protect?")
    svc.send(user, chat.id, "Is it absolute?")
    chat, msg = svc.send(user, chat.id, "What restrictions apply to it?")
    assert msg["rewritten"] is True and answerer.asked[-1].startswith("What restrictions can be placed")
    last_prompt = client.prompts[-1]
    assert "What does Article 19(1)(a) protect?" in last_prompt and "Is it absolute?" in last_prompt
    assert "Article 19(1)(a)" in last_prompt  # provisions discussed are part of the history
    assert chat.message_count == 6 and chat.title == "What does Article 19(1)(a) protect?"
    assert len(svc.messages(user, chat.id)) == 6


def test_rewrite_failure_falls_back_to_message_as_typed(tmp_path):
    """If the router model is unavailable, the follow-up is answered as typed and the error recorded."""
    answerer = FakeAnswerer()
    svc = ConversationService(
        ChatStore(tmp_path / "c.sqlite"), answerer, Rewriter(config.load(), FakeClient(fail=True))
    )
    user = str(uuid.uuid4())
    chat = svc.store.create(user)
    svc.send(user, chat.id, "What does Article 21 say?")
    _, msg = svc.send(user, chat.id, "And Article 22?")
    assert msg["rewritten"] is False and "quota" in msg["rewrite_error"] and answerer.asked[-1] == "And Article 22?"


def test_unchanged_rewrite_is_not_marked_rewritten():
    """A standalone follow-up returned unchanged is not shown as "interpreted as"."""
    r = Rewriter(config.load(), FakeClient("Who appoints the Governor?", uses_context=False))
    out = r.rewrite("Who appoints the Governor?", [{"role": "assistant", "question": "q", "response": {}}])
    assert out.rewritten is False and out.question == "Who appoints the Governor?"


def test_history_cap_drops_oldest_turns_only_when_needed():
    """The complete history is kept unless it exceeds the safety cap."""
    turns = [{"role": "assistant", "question": f"question {i}", "response": {"summary": "x" * 50}} for i in range(10)]
    assert "question 0" in format_history(turns, 200_000)
    capped = format_history(turns, 300)
    assert "question 9" in capped and "question 0" not in capped


def test_chats_are_private_and_deletable(service):
    """Another browser id cannot read or delete a chat; deleting removes its messages."""
    svc, _, _ = service
    owner, other = str(uuid.uuid4()), str(uuid.uuid4())
    chat = svc.store.create(owner)
    svc.send(owner, chat.id, "What does Article 21 say?")
    with pytest.raises(NotFound):
        svc.messages(other, chat.id)
    with pytest.raises(NotFound):
        svc.store.delete(other, chat.id)
    assert [c.id for c in svc.store.list(owner)] == [chat.id] and svc.store.list(other) == []
    svc.store.delete(owner, chat.id)
    assert svc.store.list(owner) == []
    assert svc.graph.get_state({"configurable": {"thread_id": chat.id}}).values == {}


def test_chat_api(service):
    """The chat endpoints create, list, answer, read and delete chats for an anonymous id."""
    from fastapi.testclient import TestClient

    from constitution_rag.api import app as api

    svc, _, _ = service
    api.state.chats = svc
    client = TestClient(api.app)  # no context manager: the model-loading lifespan does not run
    user = str(uuid.uuid4())
    chat = client.post("/api/chats", json={"user_id": user}).json()
    r = client.post(
        f"/api/chats/{chat['id']}/messages", json={"user_id": user, "question": "What does Article 21 say?"}
    )
    assert r.status_code == 200 and r.json()["message"]["response"]["answer_type"] == "answer"
    assert client.get("/api/chats", params={"user_id": user}).json()[0]["message_count"] == 2
    assert len(client.get(f"/api/chats/{chat['id']}", params={"user_id": user}).json()["messages"]) == 2
    assert client.get(f"/api/chats/{chat['id']}", params={"user_id": str(uuid.uuid4())}).status_code == 404
    assert client.get("/api/chats", params={"user_id": "bad id!"}).status_code == 400
    assert client.delete(f"/api/chats/{chat['id']}", params={"user_id": user}).status_code == 200
    assert client.get("/api/chats", params={"user_id": user}).json() == []
