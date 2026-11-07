"""Schemas for the model's structured output and for the API response.

The model returns only statements, provision ids and quotes. Everything the UI
shows about a citation (its label, status, page, amendment history) is filled in
from the corpus database, so a citation can never be formatted wrongly or point
at a provision that does not exist.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ModelCitation(BaseModel):
    """A citation as written by the model."""

    provision_id: str = Field(description="An id from the context blocks, e.g. art:21A or art:19:cl:1:sub:a")
    quote: str = Field(default="", description="Exact words copied from that provision's TEXT, or empty")


class ModelClaim(BaseModel):
    """One statement with its supporting citations."""

    text: str
    citations: list[ModelCitation]


class ModelAnswer(BaseModel):
    """The model's whole structured answer."""

    answer_type: Literal["answer", "not_in_text", "out_of_scope"]
    summary: str = Field(description="One or two sentences that directly answer the question")
    claims: list[ModelClaim]


AnswerType = Literal[
    "answer",  # written answer with verified citations
    "lookup",  # the question was a direct reference; the text is shown verbatim
    "not_in_text",  # the Constitution's text does not address it
    "nonexistent",  # the question names a provision that does not exist
    "clarify",  # ambiguous; options offered
    "decline_advice",  # personal legal advice declined, general provisions explained
    "out_of_scope",  # not about the Constitution's text
    "sources_only",  # nothing could be verified: provisions shown without a summary
    "lookup_only",  # all generators unavailable (quota): provisions shown without a summary
]


class Citation(BaseModel):
    """A verified citation, enriched from the database."""

    provision_id: str
    display_ref: str
    quote: str = ""


class Claim(BaseModel):
    """A verified statement."""

    text: str
    citations: list[Citation]


class Source(BaseModel):
    """A provision cited by (or offered with) the answer."""

    provision_id: str
    display_ref: str
    heading: str
    breadcrumb: str
    status: str
    has_pending: bool
    verified: bool
    amended: bool
    status_label: str
    page: int


class ClarifyOption(BaseModel):
    """One choice offered for an ambiguous question."""

    label: str
    question: str
    display_ref: str


class Verification(BaseModel):
    """What the citation verifier did."""

    total: int = 0
    verified: int = 0
    repaired: int = 0
    dropped: int = 0


class AnswerResponse(BaseModel):
    """Everything the UI needs to render one answer."""

    question: str
    answer_type: AnswerType
    summary: str = ""
    claims: list[Claim] = []
    sources: list[Source] = []
    verification: Verification = Verification()
    clarify_options: list[ClarifyOption] = []
    notice: str = ""
    model: str = ""
    latency_ms: int = 0
    edition: str = ""
    retrieved: list[str] = []
    timings_ms: dict[str, int] = {}
    attempts: int = 0
    # Why earlier models in the fallback chain were skipped (quota, invalid output, provider error).
    fallback_errors: list[str] = []
