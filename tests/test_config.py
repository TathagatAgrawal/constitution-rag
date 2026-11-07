"""Tests for loading and validating config/settings.yaml."""

import copy

import pytest
import yaml
from pydantic import ValidationError

from constitution_rag import config
from constitution_rag.config import DEFAULT_PATH, Settings


@pytest.fixture
def raw():
    """Return the project's settings file as a plain dict."""
    return yaml.safe_load(DEFAULT_PATH.read_text())


def test_project_settings_are_valid():
    """The committed settings file loads and validates."""
    cfg = config.load()
    assert cfg.models.embeddings.provider == "local"
    assert all(r.provider != "local" for r in cfg.api_models())
    assert cfg.models.generator.model == "gemini-3.5-flash-lite"
    assert cfg.reranking.strategy == "cross_encoder"


def test_unknown_key_is_rejected(raw):
    """A misspelt key fails instead of being silently ignored."""
    bad = copy.deepcopy(raw)
    bad["reranking"]["stratgy"] = "none"
    with pytest.raises(ValidationError):
        Settings.model_validate(bad)


def test_every_model_needs_a_rate_limit_entry(raw):
    """Removing a used model's rate-limit entry is an error."""
    bad = copy.deepcopy(raw)
    del bad["rate_limits"]["gemini"]["gemini-3.1-flash-lite"]
    with pytest.raises(ValidationError, match="gemini-3.1-flash-lite"):
        Settings.model_validate(bad)


def test_safety_margin_and_unfilled_limits(raw):
    """Effective limits apply the margin; null limits are reported as unfilled."""
    filled = copy.deepcopy(raw)
    filled["rate_limits"]["gemini"]["gemini-3.8-flash"] = {"rpm": 10, "rpd": 250}
    filled["rate_limits"]["gemini"]["gemini-3.1-flash-lite"] = {"rpm": None, "rpd": None}
    cfg = Settings.model_validate(filled)
    assert cfg.rate_limits.effective("gemini", "gemini-3.8-flash") == (9, 225)
    assert not any(u.startswith("gemini:gemini-3.8-flash") for u in cfg.unfilled_limits())
    assert any(u.startswith("gemini:gemini-3.1-flash-lite") for u in cfg.unfilled_limits())


def test_rerank_counts_must_be_consistent(raw):
    """Keeping more results than candidates is rejected."""
    bad = copy.deepcopy(raw)
    bad["reranking"]["top_n"] = 100
    with pytest.raises(ValidationError):
        Settings.model_validate(bad)


def test_dotenv_does_not_override_existing(tmp_path, monkeypatch):
    """Values already in the environment win over .env."""
    env = tmp_path / ".env"
    env.write_text("SOME_KEY=from-file\nOTHER_KEY='quoted'\n")
    monkeypatch.setenv("SOME_KEY", "from-env")
    monkeypatch.delenv("OTHER_KEY", raising=False)
    config.load_dotenv(env)
    import os

    assert os.environ["SOME_KEY"] == "from-env"
    assert os.environ["OTHER_KEY"] == "quoted"
