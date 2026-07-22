"""Provider-neutral text generation for OpenAI and local llama.cpp models."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from openai import OpenAI

try:
    from llama_cpp import Llama
except ImportError:
    Llama = None


@dataclass
class LLMConfig:
    """Settings shared by the supported LLM providers."""

    provider: str
    model: str
    temperature: float = 0.3
    max_tokens: int = 600
    model_path: Optional[str] = None


class LLMClient:
    """Thin wrapper around OpenAI Chat Completions and local llama.cpp."""

    def __init__(self, cfg: LLMConfig) -> None:
        self.cfg = cfg
        provider = cfg.provider.lower()

        if provider == "openai":
            if not os.getenv("OPENAI_API_KEY"):
                raise RuntimeError(
                    "OPENAI_API_KEY environment variable is not set."
                )
            # OpenAI reads the validated key from the environment itself.
            self.client = OpenAI()
            self.llama = None
        elif provider == "llama":
            if Llama is None:
                raise ImportError(
                    "llama-cpp-python is not installed. "
                    "Run `pip install -r requirements-local.txt`."
                )
            model_path = cfg.model_path or cfg.model
            if not model_path:
                raise ValueError(
                    "For provider 'llama', set LLMConfig.model or model_path "
                    "to the GGUF file."
                )
            # Keep the local context modest to limit default memory usage.
            self.llama = Llama(
                model_path=model_path,
                n_ctx=4096,
                n_threads=int(os.environ.get("LLAMA_CPP_THREADS", "0")) or None,
            )
            self.client = None
        else:
            raise ValueError(f"Unknown provider: {cfg.provider!r}")

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Generate text with the configured provider."""

        provider = self.cfg.provider.lower()

        messages: List[Dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        if provider == "openai":
            response = self.client.chat.completions.create(
                model=self.cfg.model,
                messages=messages,
                temperature=self.cfg.temperature,
                max_tokens=self.cfg.max_tokens,
            )
            return response.choices[0].message.content.strip()

        # Initialization has already limited non-OpenAI providers to llama.cpp.
        result = self.llama.create_chat_completion(
            messages=messages,
            temperature=self.cfg.temperature,
            max_tokens=self.cfg.max_tokens,
        )
        try:
            return result["choices"][0]["message"]["content"].strip()
        except Exception:
            # Preserve the raw provider response when its shape is unexpected.
            return str(result)
