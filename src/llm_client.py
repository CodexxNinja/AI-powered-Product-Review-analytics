"""
Unified Generative AI / LLM Client

Supports Google Gemini, Groq, OpenAI-compatible APIs, and local Ollama via
standard HTTP requests, with clean latency tracking and zero hardcoded secrets.
When no external LLM endpoint is configured or reachable, `is_external_available()`
reports False so callers invoke their transparent local NLP fallback.
"""

from __future__ import annotations

import time
from typing import Any

import requests

from utils.config import LLMConfig
from utils.helpers import get_logger

logger = get_logger(__name__)


class LLMClient:
    """Provider-agnostic LLM client with graceful fallback behavior."""

    def __init__(self, config: LLMConfig | None = None):
        self.config = config or LLMConfig.from_env()

    def active_provider(self) -> str:
        return self.config.active_provider()

    def is_external_available(self) -> bool:
        provider = self.active_provider()
        if provider == "fallback":
            return False
        if provider == "ollama":
            return self._check_ollama_alive()
        return True

    def active_model_label(self) -> str:
        provider = self.active_provider()
        if provider == "gemini":
            return f"gemini/{self.config.gemini_model}"
        if provider == "groq":
            return f"groq/{self.config.groq_model}"
        if provider == "openai":
            return f"openai/{self.config.openai_model}"
        if provider == "ollama":
            return f"ollama/{self.config.ollama_model}"
        return "local-extractive-nlp-fallback"

    def _check_ollama_alive(self) -> bool:
        try:
            resp = requests.get(f"{self.config.ollama_base_url}/api/tags", timeout=1.5)
            return resp.status_code == 200
        except Exception:
            return False

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 900,
    ) -> dict[str, Any]:
        """Generate text from the configured LLM provider, measuring latency."""
        provider = self.active_provider()
        if provider == "fallback":
            return {
                "ok": False,
                "text": "",
                "provider": "fallback",
                "model": "local-extractive-nlp-fallback",
                "latency_sec": 0.0,
                "is_fallback": True,
                "error": "No external LLM API key configured.",
            }

        t0 = time.perf_counter()
        try:
            if provider == "gemini":
                text = self._call_gemini(prompt, system_prompt, temperature, max_tokens)
                model = self.config.gemini_model
            elif provider == "groq":
                text = self._call_openai_compat(
                    base_url="https://api.groq.com/openai/v1",
                    api_key=self.config.groq_api_key,
                    model=self.config.groq_model,
                    prompt=prompt,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                model = self.config.groq_model
            elif provider == "openai":
                text = self._call_openai_compat(
                    base_url=self.config.openai_base_url,
                    api_key=self.config.openai_api_key,
                    model=self.config.openai_model,
                    prompt=prompt,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                model = self.config.openai_model
            elif provider == "ollama":
                text = self._call_ollama(prompt, system_prompt, temperature, max_tokens)
                model = self.config.ollama_model
            else:
                raise ValueError(f"Unsupported provider: {provider}")

            return {
                "ok": True,
                "text": text.strip(),
                "provider": provider,
                "model": model,
                "latency_sec": round(time.perf_counter() - t0, 3),
                "is_fallback": False,
                "error": None,
            }
        except Exception as exc:
            logger.warning("LLM call failed (%s): %s", provider, exc)
            return {
                "ok": False,
                "text": "",
                "provider": provider,
                "model": self.active_model_label(),
                "latency_sec": round(time.perf_counter() - t0, 3),
                "is_fallback": True,
                "error": str(exc),
            }

    def _call_gemini(
        self,
        prompt: str,
        system_prompt: str | None,
        temperature: float,
        max_tokens: int,
    ) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.config.gemini_model}:generateContent"
        )
        full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
        payload = {
            "contents": [{"parts": [{"text": full_prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        resp = requests.post(
            url,
            params={"key": self.config.gemini_api_key},
            json=payload,
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        candidates = data.get("candidates", [])
        if not candidates:
            raise ValueError(f"Empty Gemini response: {data}")
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts)

    def _call_openai_compat(
        self,
        base_url: str,
        api_key: str,
        model: str,
        prompt: str,
        system_prompt: str | None,
        temperature: float,
        max_tokens: int,
    ) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        resp = requests.post(
            f"{base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices", [])
        if not choices:
            raise ValueError(f"Empty chat completion response: {data}")
        return choices[0]["message"]["content"]

    def _call_ollama(
        self,
        prompt: str,
        system_prompt: str | None,
        temperature: float,
        max_tokens: int,
    ) -> str:
        full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
        resp = requests.post(
            f"{self.config.ollama_base_url}/api/generate",
            json={
                "model": self.config.ollama_model,
                "prompt": full_prompt,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens,
                },
            },
            timeout=45,
        )
        resp.raise_for_status()
        data = resp.json()
        return data.get("response", "")

