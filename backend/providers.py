"""
Provider Abstraction Layer — Multi-LLM support for Aura.
Supports: Gemini (default), OpenRouter (200+ models), OpenAI, Anthropic, NVIDIA NIM.

Inspired by Hermes Agent's provider-agnostic architecture.
Configure via .env:
  AI_PROVIDER=gemini           # default
  AI_PROVIDER=openrouter       # requires OPENROUTER_API_KEY
  AI_PROVIDER=openai           # requires OPENAI_API_KEY
  AI_PROVIDER=anthropic        # requires ANTHROPIC_API_KEY
  AI_PROVIDER=nvidia           # requires NVIDIA_API_KEY (NIM endpoint, supports reasoning)
  AI_MODEL=gemini-3-flash-preview  # override model per provider
"""

import asyncio
import base64
import json
import logging
import os
from typing import AsyncGenerator, Optional

log = logging.getLogger("aura.providers")

# ── Provider constants ─────────────────────────────────────────────────────────

PROVIDER_DEFAULTS = {
    "gemini":     {"model": "gemini-3-flash-preview",          "base_url": None},
    "openrouter": {"model": "google/gemini-flash-1.5",         "base_url": "https://openrouter.ai/api/v1"},
    "openai":     {"model": "gpt-4o",                          "base_url": "https://api.openai.com/v1"},
    "anthropic":  {"model": "claude-sonnet-4-6",               "base_url": "https://api.anthropic.com"},
    "nvidia":     {"model": "deepseek-ai/deepseek-v3.2",       "base_url": "https://integrate.api.nvidia.com/v1"},
}

# Models available for runtime switching in the UI
NVIDIA_MODELS = [
    {"id": "deepseek-ai/deepseek-v3.2",                    "label": "DeepSeek V3.2",     "thinking_key": "thinking"},
    {"id": "z-ai/glm4.7",                                  "label": "GLM 4.7",            "thinking_key": "enable_thinking"},
    {"id": "mistralai/mistral-large-3-675b-instruct-2512", "label": "Mistral Large 3",    "thinking_key": None},
    {"id": "minimaxai/minimax-m2.7",                       "label": "MiniMax M2.7",       "thinking_key": None},
]

# Models that use the plain OpenAI-compatible SSE path (no chat_template_kwargs)
NVIDIA_REQUESTS_MODELS = {
    "mistralai/mistral-large-3-675b-instruct-2512",
    "minimaxai/minimax-m2.7",
}


def get_provider_config() -> dict:
    """Read provider config from environment."""
    provider = os.getenv("AI_PROVIDER", "gemini").lower()
    if provider not in PROVIDER_DEFAULTS:
        log.warning("Unknown AI_PROVIDER '%s', falling back to gemini", provider)
        provider = "gemini"

    defaults = PROVIDER_DEFAULTS[provider]
    model = os.getenv("AI_MODEL", defaults["model"])

    api_key_map = {
        "gemini":     os.getenv("GEMINI_API_KEY", ""),
        "openrouter": os.getenv("OPENROUTER_API_KEY", ""),
        "openai":     os.getenv("OPENAI_API_KEY", ""),
        "anthropic":  os.getenv("ANTHROPIC_API_KEY", ""),
        "nvidia":     os.getenv("NVIDIA_API_KEY", ""),
    }

    return {
        "provider": provider,
        "model": model,
        "api_key": api_key_map[provider],
        "base_url": defaults["base_url"],
    }


class OpenAICompatProvider:
    """
    Adapter for OpenAI-compatible APIs: OpenRouter, OpenAI.
    Uses the openai SDK which works against any compatible endpoint.
    """

    def __init__(self, api_key: str, model: str, base_url: str = None):
        try:
            from openai import AsyncOpenAI
            self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)
            self.model = model
            self.available = True
        except ImportError:
            log.warning("openai package not installed — OpenAI/OpenRouter provider unavailable")
            self.available = False

    async def chat(
        self,
        messages: list[dict],
        system: str = "",
        tools: list = None,
        temperature: float = 1.0,
    ) -> dict:
        """Single-shot chat (non-streaming) returning {text, tool_calls}."""
        if not self.available:
            return {"text": "OpenAI provider unavailable — install 'openai' package.", "tool_calls": []}

        full_messages = []
        if system:
            full_messages.append({"role": "system", "content": system})
        full_messages.extend(messages)

        kwargs = {
            "model": self.model,
            "messages": full_messages,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        try:
            response = await self.client.chat.completions.create(**kwargs)
            choice = response.choices[0]
            text = choice.message.content or ""
            tool_calls = []
            if choice.message.tool_calls:
                for tc in choice.message.tool_calls:
                    tool_calls.append({
                        "id": tc.id,
                        "name": tc.function.name,
                        "args": json.loads(tc.function.arguments or "{}"),
                    })
            return {"text": text, "tool_calls": tool_calls}
        except Exception as e:
            log.error("OpenAI-compat chat error: %s", e)
            return {"text": f"Provider error: {e}", "tool_calls": []}


class AnthropicProvider:
    """Adapter for Anthropic Claude models."""

    def __init__(self, api_key: str, model: str):
        try:
            import anthropic
            self.client = anthropic.AsyncAnthropic(api_key=api_key)
            self.model = model
            self.available = True
        except ImportError:
            log.warning("anthropic package not installed — Anthropic provider unavailable")
            self.available = False

    async def chat(
        self,
        messages: list[dict],
        system: str = "",
        tools: list = None,
        temperature: float = 1.0,
    ) -> dict:
        if not self.available:
            return {"text": "Anthropic provider unavailable — install 'anthropic' package.", "tool_calls": []}

        anthropic_tools = []
        if tools:
            for t in tools:
                anthropic_tools.append({
                    "name": t["function"]["name"],
                    "description": t["function"].get("description", ""),
                    "input_schema": t["function"].get("parameters", {"type": "object", "properties": {}}),
                })

        try:
            kwargs = {
                "model": self.model,
                "max_tokens": 16384,
                "messages": messages,
                "temperature": temperature,
            }
            if system:
                kwargs["system"] = system
            if anthropic_tools:
                kwargs["tools"] = anthropic_tools

            response = await self.client.messages.create(**kwargs)
            text = ""
            tool_calls = []
            for block in response.content:
                if hasattr(block, "text"):
                    text += block.text
                elif block.type == "tool_use":
                    tool_calls.append({
                        "id": block.id,
                        "name": block.name,
                        "args": block.input or {},
                    })
            return {"text": text, "tool_calls": tool_calls}
        except Exception as e:
            log.error("Anthropic chat error: %s", e)
            return {"text": f"Provider error: {e}", "tool_calls": []}


class NvidiaProvider:
    """
    NVIDIA NIM endpoint — OpenAI-compatible with streaming and chain-of-thought reasoning.
    Supports deepseek-ai/deepseek-v3.2, z-ai/glm4.7, and any NIM model.
    Reasoning tokens (thinking traces) are captured separately from the final answer.
    """

    def __init__(self, api_key: str, model: str):
        try:
            from openai import AsyncOpenAI
            self.client = AsyncOpenAI(
                api_key=api_key,
                base_url="https://integrate.api.nvidia.com/v1",
            )
            self.model = model
            self.available = bool(api_key)
            if self.available:
                log.info("NVIDIA NIM provider ready (model=%s)", model)
            else:
                log.warning("NVIDIA NIM: no API key — provider disabled")
        except ImportError:
            log.warning("openai package not installed — NVIDIA NIM provider unavailable")
            self.available = False

    def set_model(self, model_id: str):
        """Switch to a different NVIDIA NIM model at runtime."""
        self.model = model_id
        log.info("NVIDIA NIM model switched to: %s", model_id)

    def _thinking_kwargs(self) -> dict:
        """Return the correct chat_template_kwargs for the active model."""
        # DeepSeek uses "thinking": True; GLM uses "enable_thinking": True
        if "deepseek" in self.model.lower():
            return {"thinking": True}
        return {"enable_thinking": True, "clear_thinking": False}

    async def chat(
        self,
        messages: list[dict],
        system: str = "",
        tools: list = None,
        temperature: float = 1.0,
    ) -> dict:
        """Streaming chat with reasoning support. Returns {text, thinking, tool_calls}."""
        if not self.available:
            return {"text": "NVIDIA NIM provider unavailable.", "thinking": "", "tool_calls": []}

        full_messages = []
        if system:
            full_messages.append({"role": "system", "content": system})
        full_messages.extend(messages)

        try:
            stream = await self.client.chat.completions.create(
                model=self.model,
                messages=full_messages,
                temperature=temperature,
                top_p=0.95,
                max_tokens=16384,
                extra_body={"chat_template_kwargs": self._thinking_kwargs()},
                stream=True,
            )

            thinking_buf = []
            content_buf = []

            async for chunk in stream:
                if not getattr(chunk, "choices", None) or not chunk.choices:
                    continue
                delta = getattr(chunk.choices[0], "delta", None)
                if delta is None:
                    continue
                reasoning = getattr(delta, "reasoning_content", None)
                if reasoning:
                    thinking_buf.append(reasoning)
                if getattr(delta, "content", None):
                    content_buf.append(delta.content)

            text = "".join(content_buf)
            thinking = "".join(thinking_buf)
            if thinking:
                log.debug("NVIDIA reasoning trace: %d chars", len(thinking))
            return {"text": text, "thinking": thinking, "tool_calls": []}

        except Exception as e:
            log.error("NVIDIA NIM chat error: %s", e)
            return {"text": f"Provider error: {e}", "thinking": "", "tool_calls": []}


class MistralNvidiaProvider:
    """
    NVIDIA NIM endpoint for models that don't support thinking kwargs (e.g. Mistral Large).
    Uses raw requests + SSE streaming, parsing data: lines from the event stream.
    """

    INVOKE_URL = "https://integrate.api.nvidia.com/v1/chat/completions"

    def __init__(self, api_key: str, model: str):
        self.api_key = api_key
        self.model = model
        self.available = bool(api_key)
        if self.available:
            log.info("Mistral/NVIDIA provider ready (model=%s)", model)
        else:
            log.warning("Mistral/NVIDIA: no API key — provider disabled")

    def set_model(self, model_id: str):
        self.model = model_id
        log.info("Mistral/NVIDIA model switched to: %s", model_id)

    async def chat(
        self,
        messages: list[dict],
        system: str = "",
        tools: list = None,
        temperature: float = 0.15,
    ) -> dict:
        if not self.available:
            return {"text": "Mistral/NVIDIA provider unavailable.", "thinking": "", "tool_calls": []}

        full_messages = []
        if system:
            full_messages.append({"role": "system", "content": system})
        full_messages.extend(messages)

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "text/event-stream",
        }
        payload = {
            "model": self.model,
            "messages": full_messages,
            "max_tokens": 16384,
            "temperature": temperature,
            "top_p": 0.95,
            "stream": True,
        }

        try:
            import json as _json
            loop = asyncio.get_event_loop()

            def _blocking_stream() -> str:
                import requests as _req
                buf = []
                resp = _req.post(self.INVOKE_URL, headers=headers, json=payload, timeout=60)
                for line in resp.iter_lines():
                    if not line:
                        continue
                    decoded = line.decode("utf-8")
                    if decoded.startswith("data:"):
                        chunk = decoded[5:].strip()
                        if chunk == "[DONE]":
                            break
                        try:
                            obj = _json.loads(chunk)
                            delta = obj.get("choices", [{}])[0].get("delta", {})
                            content = delta.get("content") or ""
                            if content:
                                buf.append(content)
                        except Exception:
                            pass
                return "".join(buf)

            text = await loop.run_in_executor(None, _blocking_stream)
            return {"text": text, "thinking": "", "tool_calls": []}

        except Exception as e:
            log.error("Mistral/NVIDIA chat error: %s", e)
            return {"text": f"Provider error: {e}", "thinking": "", "tool_calls": []}


def build_provider(config: dict):
    """Factory — build the right provider from config."""
    provider = config["provider"]
    api_key = config["api_key"]
    model = config["model"]

    if provider == "gemini":
        return None  # Gemini uses GeminiService directly (existing code path)

    if provider in ("openai", "openrouter"):
        return OpenAICompatProvider(
            api_key=api_key,
            model=model,
            base_url=config.get("base_url"),
        )

    if provider == "anthropic":
        return AnthropicProvider(api_key=api_key, model=model)

    if provider == "nvidia":
        return NvidiaProvider(api_key=api_key, model=model)

    return None
