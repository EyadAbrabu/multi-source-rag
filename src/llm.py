"""Chat model factory (OpenAI by default, Ollama as a free local alternative).

The API key is never written in code: it is read from the OPENAI_API_KEY
environment variable, which `config.py` loads from your private `.env` file.
"""
from __future__ import annotations

import os

from langchain_core.language_models.chat_models import BaseChatModel

import config


class LLMUnavailableError(RuntimeError):
    """Raised when no LLM can be created (e.g. missing API key)."""


def require_openai_key() -> None:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key or key in {"your_key_here", "sk-..."}:
        raise LLMUnavailableError(
            "OPENAI_API_KEY is not set. Copy .env.example to .env and paste your key there "
            "(or set LLM_PROVIDER=ollama to use a free local model)."
        )


def llm_status(provider: str | None = None) -> tuple[bool, str]:
    """(available, human readable reason) - used by the UI and the eval script."""
    provider = provider or config.LLM_PROVIDER
    if provider == "openai":
        try:
            require_openai_key()
            return True, f"OpenAI · {config.OPENAI_MODEL}"
        except LLMUnavailableError as exc:
            return False, str(exc)
    if provider == "ollama":
        return True, f"Ollama · {config.OLLAMA_MODEL} (make sure `ollama serve` is running)"
    return False, f"Unknown LLM_PROVIDER '{provider}'"


def _is_reasoning_model(model: str) -> bool:
    # o-series and gpt-5 family reject a custom temperature
    return model.startswith(("o1", "o3", "o4", "gpt-5"))


def get_llm(provider: str | None = None, model: str | None = None,
            temperature: float | None = None) -> BaseChatModel:
    provider = provider or config.LLM_PROVIDER
    temperature = config.LLM_TEMPERATURE if temperature is None else temperature
    if provider == "openai":
        require_openai_key()
        from langchain_openai import ChatOpenAI

        model = model or config.OPENAI_MODEL
        kwargs = {"model": model, "timeout": config.LLM_TIMEOUT_S, "max_retries": 2}
        if not _is_reasoning_model(model):
            kwargs["temperature"] = temperature
        return ChatOpenAI(**kwargs)
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=model or config.OLLAMA_MODEL, temperature=temperature)
    raise LLMUnavailableError(f"Unknown LLM_PROVIDER '{provider}' (use 'openai' or 'ollama')")
