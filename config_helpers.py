"""Shared helpers for loading application and LLM configuration."""

from __future__ import annotations

from typing import Any

import yaml

from llm_client import LLMConfig


def load_config(path: str = "config.yaml") -> dict[str, Any]:
    """Load the project's YAML configuration file."""

    with open(path, "r", encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


def build_llm_config(
    section: dict[str, Any], default_provider: str = "openai"
) -> LLMConfig:
    """Translate a YAML LLM section into the provider-neutral configuration."""

    provider = section.get("provider", default_provider).lower()
    # Keep the accepted keys and their precedence compatible with older configs.
    model_name = (
        section.get("openai_model")
        or section.get("model")
        or section.get("llama_model_path")
        or ""
    )
    return LLMConfig(
        provider=provider,
        model=model_name,
        model_path=section.get("llama_model_path"),
        temperature=section.get("temperature", 0.3),
        max_tokens=section.get("max_tokens", 600),
    )
