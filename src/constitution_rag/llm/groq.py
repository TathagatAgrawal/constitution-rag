"""Groq client (OpenAI-compatible chat completions) with quota accounting.

Used as a fallback generator and as the evaluation judge. JSON mode asks for a
JSON object; the caller validates it against its schema.
"""

from __future__ import annotations

import json
import os
import time

import httpx

from constitution_rag.config import Settings
from constitution_rag.llm.quota import QuotaExhausted, QuotaLedger

PROVIDER = "groq"
URL = "https://api.groq.com/openai/v1/chat/completions"


class GroqClient:
    """Minimal Groq chat-completions client."""

    def __init__(self, cfg: Settings, ledger: QuotaLedger) -> None:
        """Read the API key named in the config."""
        key = os.environ.get(cfg.providers["groq"].api_key_env)
        if not key:
            raise RuntimeError(f"{cfg.providers['groq'].api_key_env} is not set (add it to .env)")
        self.ledger = ledger
        self.http = httpx.Client(timeout=60, headers={"Authorization": f"Bearer {key}"})

    def generate_json(
        self,
        model: str,
        system: str,
        prompt: str,
        schema,
        temperature: float,
        max_output_tokens: int,
        thinking_level: str | None = None,
    ) -> tuple[str, dict]:
        """Generate a JSON object; the schema is described in the prompt and validated by the caller."""
        schema_text = json.dumps(schema.model_json_schema())
        body = {
            "model": model,
            "temperature": temperature,
            "max_completion_tokens": max_output_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": f"{system}\n\nReturn only a JSON object matching this JSON Schema:\n{schema_text}",
                },
                {"role": "user", "content": prompt},
            ],
        }
        for attempt in range(3):
            self.ledger.acquire(PROVIDER, model)
            resp = self.http.post(URL, json=body)
            if resp.status_code == 429:
                retry = float(resp.headers.get("retry-after", "20"))
                if retry > 120 or attempt == 2:
                    self.ledger.mark_exhausted(PROVIDER, model)
                    raise QuotaExhausted(f"groq:{model} rate limited: {resp.text[:200]}")
                time.sleep(retry + 1)
                continue
            resp.raise_for_status()
            data = resp.json()
            usage = data.get("usage", {})
            return data["choices"][0]["message"]["content"], {
                "input_tokens": usage.get("prompt_tokens"),
                "output_tokens": usage.get("completion_tokens"),
            }
        raise AssertionError("unreachable")
