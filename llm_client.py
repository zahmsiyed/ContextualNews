from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Optional, List, Dict, Any

from openai import OpenAI
try:
    from llama_cpp import Llama
except ImportError:
    Llama = None


@dataclass
class LLMConfig:
    provider: str
    model: str  # OpenAI model name or llama.cpp model path
    temperature: float = 0.3
    max_tokens: int = 600
    model_path: Optional[str] = None  # Explicit llama.cpp model path


class LLMClient:
    """
    Thin wrapper around OpenAI Chat Completions or local llama.cpp.
    """

    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg
        provider = cfg.provider.lower()

        if provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "OPENAI_API_KEY environment variable is not set."
                )
            # The OpenAI() client will read OPENAI_API_KEY from the environment.
            self.client = OpenAI()
            self.llama = None
        elif provider == "llama":
            if Llama is None:
                raise ImportError(
                    "llama-cpp-python is not installed. Run `pip install llama-cpp-python`."
                )
            model_path = cfg.model_path or cfg.model
            if not model_path:
                raise ValueError("For provider 'llama', set LLMConfig.model or model_path to the GGUF file.")
            # keep context modest to avoid excessive VRAM/CPU usage by default
            self.llama = Llama(
                model_path=model_path,
                n_ctx=4096,
                n_threads=int(os.environ.get("LLAMA_CPP_THREADS", "0")) or None,
            )
            self.client = None
        else:
            raise ValueError(f"Unknown provider: {cfg.provider!r}")

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        provider = self.cfg.provider.lower()

        messages: List[Dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        if provider == "openai":
            resp = self.client.chat.completions.create(
                model=self.cfg.model,
                messages=messages,
                temperature=self.cfg.temperature,
                max_tokens=self.cfg.max_tokens,
            )
            return resp.choices[0].message.content.strip()
        else:  # llama
            result = self.llama.create_chat_completion(
                messages=messages,
                temperature=self.cfg.temperature,
                max_tokens=self.cfg.max_tokens,
            )
            # llama.cpp returns a dict with choices similar to OpenAI
            try:
                return result["choices"][0]["message"]["content"].strip()
            except Exception:
                return str(result)
