"""
Ollama Local Vision Service — Uses ministral-3 for on-device image analysis.

Runs entirely on the local machine via Ollama. No images leave the device.
Used for: background screen analysis, camera snap analysis, proactive context.
Explicit tool-call vision (take_screenshot, capture_camera) still goes through Gemini.
"""

import asyncio
import json
import logging
from typing import Any

import httpx

log = logging.getLogger("aura.ollama_vision")

OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "ministral-3:3b"
OLLAMA_TIMEOUT = 60.0  # seconds — generous for CPU inference


class OllamaVision:
    """Local vision analysis using Ollama + ministral-3."""

    def __init__(self, model: str = OLLAMA_MODEL, base_url: str = OLLAMA_BASE_URL):
        self.model = model
        self.base_url = base_url
        self._client: httpx.AsyncClient | None = None
        self._available: bool | None = None  # None = not checked yet

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(OLLAMA_TIMEOUT, connect=10.0),
            )
        return self._client

    async def check_available(self) -> bool:
        """Check if Ollama is running and the model is available."""
        try:
            client = await self._get_client()
            resp = await client.get("/api/tags")
            if resp.status_code != 200:
                self._available = False
                return False
            data = resp.json()
            model_names = [m.get("name", "") for m in data.get("models", [])]
            # Check if our model (or its base) is available
            self._available = any(
                self.model in name or name.startswith(self.model.split(":")[0])
                for name in model_names
            )
            if self._available:
                log.info("Ollama vision ready: model=%s", self.model)
            else:
                log.warning("Ollama running but model '%s' not found. Available: %s",
                            self.model, model_names)
            return self._available
        except Exception as e:
            log.warning("Ollama not available: %s", e)
            self._available = False
            return False

    async def analyze_image(self, image_b64: str, prompt: str) -> str | None:
        """
        Analyze an image using the local VLM.

        Args:
            image_b64: Base64-encoded JPEG image
            prompt: What to analyze / describe

        Returns:
            Text analysis or None on failure
        """
        if self._available is None:
            await self.check_available()
        if not self._available:
            return None

        try:
            client = await self._get_client()
            payload = {
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt,
                        "images": [image_b64],
                    }
                ],
                "stream": False,
                "options": {
                    "temperature": 0.3,
                    "num_predict": 512,
                },
            }
            resp = await client.post("/api/chat", json=payload)
            if resp.status_code != 200:
                log.warning("Ollama vision request failed: %d %s", resp.status_code, resp.text[:200])
                return None

            data = resp.json()
            result = data.get("message", {}).get("content", "")
            log.info("Ollama vision analysis: %s", result[:120])
            return result if result else None

        except httpx.TimeoutException:
            log.warning("Ollama vision timed out after %.0fs", OLLAMA_TIMEOUT)
            return None
        except Exception as e:
            log.warning("Ollama vision error: %s", e)
            return None

    async def analyze_screen_context(self, image_b64: str) -> dict | None:
        """
        Analyze a screenshot and return structured context about user activity.
        Returns JSON with: activity, summary, mood_hint, suggestion, error_detected
        """
        prompt = """Analyze this screenshot and respond in JSON with these fields:
{
  "activity": "coding|browsing|writing|designing|watching|idle|reading|other",
  "summary": "Brief 1-sentence description of what the user is doing",
  "mood_hint": "focused|frustrated|relaxed|confused|productive|bored",
  "suggestion": "A brief, helpful suggestion or null if nothing notable",
  "error_detected": true/false (is there a visible error message or issue?)
}
Only respond with valid JSON, no markdown, no code fences."""

        result = await self.analyze_image(image_b64, prompt)
        if not result:
            return None

        # Try to parse JSON from the response
        try:
            # Strip markdown code fences if present
            cleaned = result.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned[3:]
                if cleaned.endswith("```"):
                    cleaned = cleaned[:-3]
                cleaned = cleaned.strip()
            if cleaned.startswith("json"):
                cleaned = cleaned[4:].strip()
            return json.loads(cleaned)
        except json.JSONDecodeError:
            log.warning("Ollama vision returned non-JSON for screen context: %s", result[:200])
            # Return a basic dict from the text
            return {
                "activity": "other",
                "summary": result[:200],
                "mood_hint": "focused",
                "suggestion": None,
                "error_detected": False,
            }

    async def close(self):
        """Clean up the HTTP client."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()
            self._client = None
