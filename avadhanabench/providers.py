"""LLM provider backends for AvadhānaBench.

Three providers, each wrapping a different SDK but exposing the same interface:
  - AzureOpenAIProvider  (openai SDK → GPT-5)
  - BedrockProvider      (boto3 SDK → Claude via AWS Bedrock)
  - GoogleGenAIProvider  (google-genai SDK → Gemini)

Every provider implements:
  .complete(messages, max_tokens) -> CompletionResult
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from rich.console import Console

console = Console()

MAX_RETRIES = 5
BASE_DELAY = 2.0


# ---------------------------------------------------------------------------
# Shared result dataclass
# ---------------------------------------------------------------------------

@dataclass
class CompletionResult:
    """Unified response from any provider."""

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    raw: Any = field(default=None, repr=False)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class ContentFilterError(Exception):
    """Raised when a provider's content filter blocks a request (non-retryable)."""


# ---------------------------------------------------------------------------
# Azure OpenAI Provider (GPT-5)
# ---------------------------------------------------------------------------

class AzureOpenAIProvider:
    """Wraps the openai SDK for Azure-hosted models (e.g. GPT-5)."""

    def __init__(
        self,
        model: str,
        azure_endpoint: str,
        api_version: str,
        api_key_env: str = "AZURE_OPENAI_API_KEY",
        temperature: Optional[float] = None,
    ):
        import openai

        key = os.environ.get(api_key_env)
        if not key:
            raise ValueError(f"Set {api_key_env} env var.")
        self.model = model
        self.temperature = temperature
        self._client = openai.AzureOpenAI(
            api_key=key,
            azure_endpoint=azure_endpoint,
            api_version=api_version,
        )
        self._openai = openai

    @property
    def display_name(self) -> str:
        return self.model

    def complete(self, messages: list[dict], max_tokens: int) -> CompletionResult:
        """Call Azure OpenAI with retries. Uses max_completion_tokens for reasoning models."""
        openai = self._openai
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                kwargs: dict[str, Any] = dict(
                    model=self.model,
                    messages=messages,
                    max_completion_tokens=max_tokens,
                )
                if self.temperature is not None:
                    kwargs["temperature"] = self.temperature
                resp = self._client.chat.completions.create(**kwargs)
                usage = resp.usage
                return CompletionResult(
                    text=resp.choices[0].message.content or "",
                    prompt_tokens=usage.prompt_tokens if usage else 0,
                    completion_tokens=usage.completion_tokens if usage else 0,
                    raw=resp,
                )
            except openai.RateLimitError:
                if attempt == MAX_RETRIES:
                    raise
                self._backoff(attempt, "Rate limited")
            except openai.BadRequestError as exc:
                if "content_filter" in str(exc) or "jailbreak" in str(exc):
                    raise ContentFilterError(
                        f"Azure content filter blocked this request: {exc}"
                    ) from exc
                if attempt == MAX_RETRIES:
                    raise
                self._backoff(attempt, f"Bad request: {exc}")
            except openai.APIError as exc:
                if attempt == MAX_RETRIES:
                    raise
                self._backoff(attempt, f"API error: {exc}")
        raise RuntimeError("Unreachable")

    @staticmethod
    def _backoff(attempt: int, reason: str):
        delay = BASE_DELAY * (2 ** (attempt - 1))
        console.print(
            f"[yellow]{reason} (attempt {attempt}/{MAX_RETRIES}). "
            f"Retrying in {delay:.1f}s…[/yellow]"
        )
        time.sleep(delay)


# ---------------------------------------------------------------------------
# AWS Bedrock Provider (Claude)
# ---------------------------------------------------------------------------

class BedrockProvider:
    """Wraps boto3 bedrock-runtime for Claude models."""

    def __init__(
        self,
        model: str,
        endpoint_url: str = "https://your-bedrock-endpoint.amazonaws.com",
        api_key_env: str = "NEXUS_API_KEY",
        temperature: Optional[float] = None,
        max_retries_cfg: int = MAX_RETRIES,
    ):
        import boto3

        key = os.environ.get(api_key_env)
        if not key:
            raise ValueError(f"Set {api_key_env} env var.")
        os.environ["AWS_BEARER_TOKEN_BEDROCK"] = key
        self.model = model
        self.temperature = temperature
        self._max_retries = max_retries_cfg
        self._client = boto3.client(
            service_name="bedrock-runtime",
            endpoint_url=endpoint_url,
            region_name="nexus",
        )

    @property
    def display_name(self) -> str:
        return self.model

    def complete(self, messages: list[dict], max_tokens: int) -> CompletionResult:
        """Call Bedrock converse API with retries."""
        system_parts, bedrock_messages = self._convert_messages(messages)

        for attempt in range(1, self._max_retries + 1):
            try:
                kwargs: dict[str, Any] = dict(
                    modelId=self.model,
                    messages=bedrock_messages,
                    inferenceConfig={"maxTokens": max_tokens},
                )
                if system_parts:
                    kwargs["system"] = system_parts
                if self.temperature is not None:
                    kwargs["inferenceConfig"]["temperature"] = self.temperature

                resp = self._client.converse(**kwargs)
                text = resp["output"]["message"]["content"][0]["text"]
                usage = resp.get("usage", {})
                return CompletionResult(
                    text=text,
                    prompt_tokens=usage.get("inputTokens", 0),
                    completion_tokens=usage.get("outputTokens", 0),
                    raw=resp,
                )
            except self._client.exceptions.ThrottlingException:
                if attempt == self._max_retries:
                    raise
                self._backoff(attempt, "Throttled")
            except Exception as exc:
                err = str(exc)
                if "content_filter" in err.lower() or "blocked" in err.lower():
                    raise ContentFilterError(
                        f"Bedrock content filter blocked request: {exc}"
                    ) from exc
                if attempt == self._max_retries:
                    raise
                self._backoff(attempt, f"Bedrock error: {err[:120]}")
        raise RuntimeError("Unreachable")

    @staticmethod
    def _convert_messages(messages: list[dict]) -> tuple[list[dict], list[dict]]:
        """Convert OpenAI-style messages to Bedrock converse format.

        Returns (system_parts, conversation_messages).
        Bedrock converse expects:
          system=[{"text": "..."}]
          messages=[{"role": "user"|"assistant", "content": [{"text": "..."}]}]
        """
        system_parts = []
        converted = []
        for msg in messages:
            role = msg["role"]
            if role == "system":
                system_parts.append({"text": msg["content"]})
                continue
            converted.append({
                "role": role,
                "content": [{"text": msg["content"]}],
            })
        return system_parts, converted

    @staticmethod
    def _backoff(attempt: int, reason: str):
        delay = BASE_DELAY * (2 ** (attempt - 1))
        console.print(
            f"[yellow]{reason} (attempt {attempt}/{MAX_RETRIES}). "
            f"Retrying in {delay:.1f}s…[/yellow]"
        )
        time.sleep(delay)


# ---------------------------------------------------------------------------
# Google GenAI Provider (Gemini)
# ---------------------------------------------------------------------------

class GoogleGenAIProvider:
    """Wraps google-genai SDK for Gemini models."""

    def __init__(
        self,
        model: str,
        base_url: str = "https://generativelanguage.googleapis.com",
        api_key_env: str = "NEXUS_API_KEY",
        temperature: Optional[float] = None,
    ):
        from google import genai
        from google.genai.types import HttpOptions

        key = os.environ.get(api_key_env)
        if not key:
            raise ValueError(f"Set {api_key_env} env var.")
        self.model = model
        self.temperature = temperature
        self._client = genai.Client(
            http_options=HttpOptions(base_url=base_url),
            api_key=key,
        )
        self._genai = genai

    @property
    def display_name(self) -> str:
        return self.model

    def complete(self, messages: list[dict], max_tokens: int) -> CompletionResult:
        """Call Google GenAI with retries."""
        from google.genai.types import GenerateContentConfig

        contents = self._convert_messages(messages)
        config = GenerateContentConfig(
            max_output_tokens=max_tokens,
        )
        if self.temperature is not None:
            config.temperature = self.temperature

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                resp = self._client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
                text = resp.text or ""
                usage = resp.usage_metadata
                return CompletionResult(
                    text=text,
                    prompt_tokens=usage.prompt_token_count if usage else 0,
                    completion_tokens=usage.candidates_token_count if usage else 0,
                    raw=resp,
                )
            except Exception as exc:
                err = str(exc)
                if "429" in err or "quota" in err.lower():
                    if attempt == MAX_RETRIES:
                        raise
                    self._backoff(attempt, "Rate limited")
                    continue
                if "content_filter" in err.lower() or "blocked" in err.lower() or "safety" in err.lower():
                    raise ContentFilterError(
                        f"Gemini content filter blocked request: {exc}"
                    ) from exc
                if attempt == MAX_RETRIES:
                    raise
                self._backoff(attempt, f"GenAI error: {err[:120]}")
        raise RuntimeError("Unreachable")

    @staticmethod
    def _convert_messages(messages: list[dict]) -> list:
        """Convert OpenAI-style messages to Gemini contents format.

        Gemini uses: [{"role": "user"|"model", "parts": [{"text": "..."}]}]
        System messages are prepended to the first user message.
        """
        system_text = ""
        contents = []
        for msg in messages:
            role = msg["role"]
            text = msg["content"]
            if role == "system":
                system_text = text
                continue
            # Gemini uses "model" instead of "assistant"
            gemini_role = "model" if role == "assistant" else "user"
            # Prepend system prompt to first user message
            if gemini_role == "user" and system_text:
                text = system_text + "\n\n" + text
                system_text = ""
            contents.append({
                "role": gemini_role,
                "parts": [{"text": text}],
            })
        return contents

    @staticmethod
    def _backoff(attempt: int, reason: str):
        delay = BASE_DELAY * (2 ** (attempt - 1))
        console.print(
            f"[yellow]{reason} (attempt {attempt}/{MAX_RETRIES}). "
            f"Retrying in {delay:.1f}s…[/yellow]"
        )
        time.sleep(delay)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

PROVIDER_MAP = {
    "azure_openai": AzureOpenAIProvider,
    "bedrock": BedrockProvider,
    "google_genai": GoogleGenAIProvider,
}


def create_provider(model_cfg: dict):
    """Create a provider instance from a model config dict.

    Expected keys in model_cfg:
      - provider: "azure_openai" | "bedrock" | "google_genai"
      - model: deployment/model name
      - Plus provider-specific keys (azure_endpoint, api_version, endpoint_url, base_url, etc.)
    """
    provider_type = model_cfg["provider"]
    cls = PROVIDER_MAP.get(provider_type)
    if cls is None:
        raise ValueError(
            f"Unknown provider '{provider_type}'. "
            f"Choose from: {', '.join(PROVIDER_MAP.keys())}"
        )

    model = model_cfg["model"]
    api_key_env = model_cfg.get("api_key_env", "NEXUS_API_KEY")
    temperature = model_cfg.get("temperature")
    max_tokens = model_cfg.get("max_tokens", 4096)

    if provider_type == "azure_openai":
        return cls(
            model=model,
            azure_endpoint=model_cfg.get("azure_endpoint", "https://your-azure-endpoint.openai.azure.com/"),
            api_version=model_cfg.get("api_version", "2024-10-21"),
            api_key_env=api_key_env,
            temperature=temperature,
        )
    elif provider_type == "bedrock":
        return cls(
            model=model,
            endpoint_url=model_cfg.get("endpoint_url", "https://your-bedrock-endpoint.amazonaws.com"),
            api_key_env=api_key_env,
            temperature=temperature,
        )
    elif provider_type == "google_genai":
        return cls(
            model=model,
            base_url=model_cfg.get("base_url", "https://generativelanguage.googleapis.com"),
            api_key_env=api_key_env,
            temperature=temperature,
        )
    raise ValueError(f"Unhandled provider: {provider_type}")
