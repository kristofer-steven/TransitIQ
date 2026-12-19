"""Provider-agnostic LLM adapter with structured JSON parsing, token, and cost tracking (§9 PRD)."""

from __future__ import annotations

import json
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import httpx

from text_to_sql.config import TextToSQLSettings, t2s_settings
from text_to_sql.generation.schemas import (
    GeneratedSQLPayload,
    LLMCallMetadata,
    LLMGenerationResult,
)

JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
USER_QUESTION_TAG_RE = re.compile(
    r"<user_question>\s*(.*?)\s*</user_question>",
    re.DOTALL | re.IGNORECASE,
)


def parse_json_payload(raw_text: str) -> GeneratedSQLPayload:
    """Extract and validate a GeneratedSQLPayload from raw LLM text or fenced JSON."""
    cleaned = raw_text.strip()
    fence_match = JSON_FENCE_RE.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    elif not cleaned.startswith("{"):
        start_idx = cleaned.find("{")
        end_idx = cleaned.rfind("}")
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            cleaned = cleaned[start_idx : end_idx + 1]

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM output is not valid JSON: {exc}\nRaw output: {raw_text}") from exc

    return GeneratedSQLPayload.model_validate(data)


def extract_user_question_from_prompt(prompt: str) -> str:
    """Extract the inner text of <user_question>...</user_question> from a rendered prompt."""
    match = USER_QUESTION_TAG_RE.search(prompt)
    return match.group(1).strip() if match else prompt.strip()


class BaseLLMAdapter(ABC):
    """Abstract base class for swappable Text-to-SQL LLM providers."""

    def __init__(self, cfg: TextToSQLSettings = t2s_settings) -> None:
        self.cfg = cfg

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Return the canonical provider identifier ('gemini', 'openai', 'mock')."""

    @abstractmethod
    def _invoke_raw(self, prompt: str) -> tuple[str, int, int]:
        """Execute the provider request and return (raw_text, prompt_tokens, completion_tokens)."""

    def generate(
        self,
        prompt: str,
        prompt_version: str | None = None,
    ) -> LLMGenerationResult:
        """Generate a validated GeneratedSQLPayload with full token, latency, and cost metadata."""
        version = prompt_version or self.cfg.prompt_version
        start_ns = time.perf_counter_ns()
        raw_text, prompt_tokens, completion_tokens = self._invoke_raw(prompt)
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0

        payload = parse_json_payload(raw_text)
        total_tokens = prompt_tokens + completion_tokens
        cost_usd = self.cfg.estimate_cost_usd(prompt_tokens, completion_tokens)

        metadata = LLMCallMetadata(
            provider=self.provider_name,
            model=self.cfg.llm_model,
            temperature=self.cfg.llm_temperature,
            prompt_version=version,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=round(elapsed_ms, 2),
            estimated_cost_usd=cost_usd,
        )
        return LLMGenerationResult(
            payload=payload,
            metadata=metadata,
            raw_response=raw_text,
        )


class GeminiLLMAdapter(BaseLLMAdapter):
    """Google Gemini REST API adapter supporting JSON mode."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    @property
    def provider_name(self) -> str:
        return "gemini"

    def _invoke_raw(self, prompt: str) -> tuple[str, int, int]:
        if not self.cfg.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured in environment or .env.")

        url = f"{self.BASE_URL}/{self.cfg.llm_model}:generateContent"
        headers = {
            "x-goog-api-key": self.cfg.gemini_api_key,
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": self.cfg.llm_temperature,
                "responseMimeType": "application/json",
            },
        }

        timeout = httpx.Timeout(connect=10.0, read=60.0, write=15.0, pool=10.0)
        with httpx.Client(timeout=timeout, headers=headers) as client:
            response = client.post(url, json=body)
            if response.is_error:
                try:
                    err_detail = response.json().get("error", {}).get("message", response.text)
                except Exception:
                    err_detail = response.text
                raise RuntimeError(
                    f"Gemini API HTTP {response.status_code} for model '{self.cfg.llm_model}': "
                    f"{err_detail}"
                )
            data = response.json()

        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError(f"Gemini returned no candidates: {data}")

        parts = candidates[0].get("content", {}).get("parts") or []
        raw_text = "".join(str(p.get("text", "")) for p in parts)

        usage = data.get("usageMetadata") or {}
        prompt_tokens = int(usage.get("promptTokenCount", 0))
        completion_tokens = int(usage.get("candidatesTokenCount", 0))
        return raw_text, prompt_tokens, completion_tokens


class OpenAILLMAdapter(BaseLLMAdapter):
    """OpenAI Chat Completions REST API adapter supporting JSON mode."""

    API_URL = "https://api.openai.com/v1/chat/completions"

    @property
    def provider_name(self) -> str:
        return "openai"

    def _invoke_raw(self, prompt: str) -> tuple[str, int, int]:
        if not self.cfg.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not configured in environment or .env.")

        headers = {
            "Authorization": f"Bearer {self.cfg.openai_api_key}",
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {
            "model": self.cfg.llm_model,
            "temperature": self.cfg.llm_temperature,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": prompt}],
        }

        timeout = httpx.Timeout(connect=10.0, read=60.0, write=15.0, pool=10.0)
        with httpx.Client(timeout=timeout, headers=headers) as client:
            response = client.post(self.API_URL, json=body)
            response.raise_for_status()
            data = response.json()

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"OpenAI returned no choices: {data}")

        raw_text = str(choices[0].get("message", {}).get("content", ""))
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
        return raw_text, prompt_tokens, completion_tokens


class OllamaLLMAdapter(BaseLLMAdapter):
    """Local open-weights LLM adapter via Ollama REST API (/api/chat, JSON mode, $0 API cost)."""

    @property
    def provider_name(self) -> str:
        return "ollama"

    def _invoke_raw(self, prompt: str) -> tuple[str, int, int]:
        url = f"{self.cfg.ollama_base_url.rstrip('/')}/api/chat"
        body: dict[str, Any] = {
            "model": self.cfg.llm_model,
            "stream": False,
            "format": "json",
            "options": {"temperature": self.cfg.llm_temperature},
            "messages": [{"role": "user", "content": prompt}],
        }

        timeout = httpx.Timeout(connect=10.0, read=120.0, write=15.0, pool=10.0)
        with httpx.Client(timeout=timeout) as client:
            response = client.post(url, json=body)
            if response.is_error:
                raise RuntimeError(
                    f"Ollama API HTTP {response.status_code} for model '{self.cfg.llm_model}': "
                    f"{response.text}"
                )
            data = response.json()

        message = data.get("message") or {}
        raw_text = str(message.get("content", ""))
        if not raw_text:
            raise RuntimeError(f"Ollama returned empty message content: {data}")

        prompt_tokens = int(data.get("prompt_eval_count") or max(len(prompt) // 4, 1))
        completion_tokens = int(data.get("eval_count") or max(len(raw_text) // 4, 1))
        return raw_text, prompt_tokens, completion_tokens


class MockLLMAdapter(BaseLLMAdapter):
    """Deterministic in-memory LLM adapter for unit tests, CI, and offline verification."""

    def __init__(
        self,
        responses: dict[str, GeneratedSQLPayload | dict[str, Any]] | None = None,
        handler: Callable[[str], GeneratedSQLPayload | dict[str, Any] | str] | None = None,
        default_payload: GeneratedSQLPayload | None = None,
        cfg: TextToSQLSettings = t2s_settings,
    ) -> None:
        super().__init__(cfg=cfg)
        self.responses = responses or {}
        self.handler = handler
        self.default_payload = default_payload or GeneratedSQLPayload(
            status="ok",
            sql="SELECT service_type, COUNT(*) AS trip_count FROM fact_trips GROUP BY service_type",
            referenced_tables=["fact_trips"],
            referenced_columns=["fact_trips.service_type"],
            assumptions=["taxi = yellow and green combined"],
        )

    @property
    def provider_name(self) -> str:
        return "mock"

    def _invoke_raw(self, prompt: str) -> tuple[str, int, int]:
        question = extract_user_question_from_prompt(prompt)

        if self.handler is not None:
            out = self.handler(question)
            if isinstance(out, str):
                raw_json = out
            elif isinstance(out, GeneratedSQLPayload):
                raw_json = out.model_dump_json()
            else:
                raw_json = json.dumps(out)
        else:
            matched: GeneratedSQLPayload | dict[str, Any] | None = None
            if question in self.responses:
                matched = self.responses[question]
            else:
                lower_q = question.lower()
                for key, val in self.responses.items():
                    if key.lower() in lower_q:
                        matched = val
                        break

            target = matched if matched is not None else self.default_payload
            if isinstance(target, GeneratedSQLPayload):
                raw_json = target.model_dump_json()
            else:
                raw_json = json.dumps(target)

        est_prompt_tokens = max(len(prompt) // 4, 1)
        est_completion_tokens = max(len(raw_json) // 4, 1)
        return raw_json, est_prompt_tokens, est_completion_tokens


def create_llm_adapter(cfg: TextToSQLSettings = t2s_settings) -> BaseLLMAdapter:
    """Instantiate the configured LLM adapter ('gemini', 'openai', 'ollama', or 'mock')."""
    if cfg.llm_provider == "gemini":
        return GeminiLLMAdapter(cfg=cfg)
    if cfg.llm_provider == "openai":
        return OpenAILLMAdapter(cfg=cfg)
    if cfg.llm_provider == "ollama":
        return OllamaLLMAdapter(cfg=cfg)
    if cfg.llm_provider == "mock":
        return MockLLMAdapter(cfg=cfg)
    raise ValueError(f"Unsupported LLM provider: {cfg.llm_provider}")
