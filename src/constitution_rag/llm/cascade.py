"""Generator cascade: try the configured models in order until one answers.

Quota exhaustion, provider errors and unparseable JSON all move on to the next
model. If every model fails, :class:`AllModelsFailed` tells the caller to switch
to lookup-only mode (show the provisions without a written answer).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from pydantic import BaseModel, ValidationError

from constitution_rag.config import ModelRef, Settings
from constitution_rag.llm.quota import LimitsNotConfigured, QuotaExhausted, QuotaLedger

log = logging.getLogger(__name__)


class AllModelsFailed(RuntimeError):
    """No configured generator could produce a valid answer."""


@dataclass
class Generation:
    """A validated model output and where it came from."""

    output: BaseModel
    model: str
    usage: dict
    errors: list[str]


class Cascade:
    """Holds provider clients and walks the generator fallback chain."""

    def __init__(self, cfg: Settings, ledger: QuotaLedger | None = None) -> None:
        """Create clients lazily for the providers used by the chain."""
        self.cfg = cfg
        self.ledger = ledger or QuotaLedger(cfg)
        self._clients: dict[str, object] = {}

    def _client(self, provider: str):
        """Return (creating on first use) the client for a provider."""
        if provider not in self._clients:
            if provider == "gemini":
                from constitution_rag.llm.gemini import GeminiClient

                self._clients[provider] = GeminiClient(self.cfg, self.ledger)
            elif provider == "groq":
                from constitution_rag.llm.groq import GroqClient

                self._clients[provider] = GroqClient(self.cfg, self.ledger)
            else:
                raise ValueError(f"no generation client for provider {provider!r}")
        return self._clients[provider]

    def chain(self) -> list[ModelRef]:
        """Return the generator and its fallbacks in order."""
        g = self.cfg.models.generator
        return [ModelRef(provider=g.provider, model=g.model), *g.fallbacks]

    def generate(self, system: str, prompt: str, schema: type[BaseModel]) -> Generation:
        """Return the first valid structured output from the chain."""
        g = self.cfg.models.generator
        errors: list[str] = []
        for ref in self.chain():
            try:
                text, usage = self._client(ref.provider).generate_json(
                    ref.model, system, prompt, schema, g.temperature, g.max_output_tokens, g.thinking_level
                )
                output = schema.model_validate(json.loads(text))
                return Generation(output, f"{ref.provider}:{ref.model}", usage, errors)
            except (QuotaExhausted, LimitsNotConfigured) as exc:
                errors.append(f"{ref.model}: quota: {exc}")
            except (json.JSONDecodeError, ValidationError) as exc:
                errors.append(f"{ref.model}: invalid output: {str(exc)[:200]}")
            except Exception as exc:  # provider outage, network, missing key
                errors.append(f"{ref.model}: error: {type(exc).__name__}: {str(exc)[:200]}")
            log.warning("generator %s failed: %s", ref.model, errors[-1])
        raise AllModelsFailed("; ".join(errors))
