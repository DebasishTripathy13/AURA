"""
Hermes Brain — use the Hermes Agent CLI as Aura's agentic "head".

Instead of Aura running its own tool loop (as with the Gemini brain in
gemini_service.py), this brain delegates the entire agent turn to the mature
Hermes Agent harness (`hermes chat`). Hermes brings its own tool loop, skills,
toolsets, memory-graph, MCP servers, and provider routing — Aura keeps the
face, voice, mood, LCE, and memory layers on top of whatever Hermes returns.

Integration surface (validated against Hermes Agent v0.18.x):

    hermes chat -q "<prompt>" -Q --yolo \
        [--continue <session>] [--no-restore-cwd] \
        [-m <model>] [--provider <provider>] [-t <toolsets>] \
        [--image <path>]

  -q/--query   single non-interactive query
  -Q/--quiet   suppress banner/spinner/tool previews — emit only the final
               response plus a trailing `session_id: ...` line
  --yolo       don't pause for tool-approval prompts (we run headless)
  --continue   resume a named session so memory/context persist across turns
  --image      attach one local image to the query

The public API mirrors GeminiService.chat_stream(): an async generator that
yields {"kind": "text", "data": <full_text_so_far>} chunks and a final
{"kind": "done"}, so main.handle_chat_pipeline() can consume either brain
without special-casing the downstream mood/TTS/LCE/memory work.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import re
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import AsyncGenerator

log = logging.getLogger("aura")

_SESSION_RE = re.compile(r"^session_id:\s*(\S+)\s*$")
# Lines Hermes prints to stdout that are status noise, not part of the reply.
_NOISE_PREFIXES = (
    "session_id:",
    "⚠ tirith",
    "⚠ ",
    "┊",       # tool-preview gutter ("┊ review diff", etc.)
)
# Tool-preview / diff artifacts that occasionally leak past -Q and must not be
# spoken by TTS. Best-effort: drop unified-diff scaffolding lines.
_DIFF_LINE_RE = re.compile(
    r"^\s*(@@ .* @@|[ab]/.*(?:→|->).*|diff --git |index [0-9a-f]+\.\.|[+-]{3} [ab]/)"
)
# Substrings that indicate Hermes failed to produce a real answer (usually a
# provider/credential problem) rather than a genuine assistant response.
_ERROR_MARKERS = (
    "No usable credentials",
    "API call failed after",
    "HTTP 401",
    "HTTP 403",
    "HTTP 404",
    "PERMISSION_DENIED",
    "does not exist or your team",
)


class HermesBrain:
    """Drive the Hermes Agent CLI as a pluggable brain for Aura."""

    def __init__(
        self,
        companion_name: str = "Aura",
        binary: str | None = None,
        model: str | None = None,
        provider: str | None = None,
        toolsets: str | None = None,
        session_name: str | None = None,
        timeout: int = 300,
        cwd: str | None = None,
    ):
        self.companion_name = companion_name
        self.binary = binary or os.getenv("HERMES_BIN", "hermes")
        # Empty string means "let Hermes use its configured default".
        self.model = model if model is not None else os.getenv("HERMES_MODEL", "").strip()
        self.provider = provider if provider is not None else os.getenv("HERMES_PROVIDER", "").strip()
        self.toolsets = toolsets if toolsets is not None else os.getenv("HERMES_TOOLSETS", "").strip()
        self.session_name = session_name or os.getenv("HERMES_SESSION", "aura")
        self.timeout = int(os.getenv("HERMES_TIMEOUT", str(timeout)))
        self.cwd = cwd or os.getcwd()
        self._lock = asyncio.Lock()  # serialize turns — a session is single-writer
        # Captured from the first turn's `session_id:` line; used to resume
        # subsequent turns so Hermes retains conversation context/memory.
        self._session_id: str | None = None

    # ── availability ─────────────────────────────────────────────────────────
    @property
    def is_available(self) -> bool:
        return shutil.which(self.binary) is not None

    def get_status(self) -> dict:
        return {
            "available": self.is_available,
            "binary": self.binary,
            "model": self.model or "(hermes default)",
            "provider": self.provider or "(hermes default)",
            "toolsets": self.toolsets or "(hermes default)",
            "session": self._session_id or "(new)",
        }

    # ── helpers ──────────────────────────────────────────────────────────────
    def _build_argv(self, text: str, image_path: str | None) -> list[str]:
        argv = [self.binary, "chat", "-q", text, "-Q", "--yolo"]
        # Resume the same session across turns so Hermes retains context/memory.
        # The first turn has no id yet — Hermes creates one and reports it via
        # the `session_id:` line, which we capture and reuse from then on.
        # Stay in Aura's cwd rather than the session's recorded directory.
        if self._session_id:
            argv += ["--resume", self._session_id, "--no-restore-cwd"]
        if self.model:
            argv += ["-m", self.model]
        if self.provider:
            argv += ["--provider", self.provider]
        if self.toolsets:
            argv += ["-t", self.toolsets]
        if image_path:
            argv += ["--image", image_path]
        return argv

    @staticmethod
    def _decode_image_to_tempfile(images: list[str] | None) -> str | None:
        """Hermes takes a local image path; persist the first frame to a temp file."""
        if not images:
            return None
        raw = images[0]
        if "," in raw and raw.strip().startswith("data:"):
            raw = raw.split(",", 1)[1]
        try:
            data = base64.b64decode(raw)
        except Exception as e:
            log.warning("HermesBrain: could not decode image: %s", e)
            return None
        tmp_dir = Path(tempfile.gettempdir()) / "aura_hermes"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        path = tmp_dir / f"frame_{uuid.uuid4().hex}.jpg"
        path.write_bytes(data)
        return str(path)

    @classmethod
    def _clean_reply(cls, stdout: str) -> str:
        """Strip any stray status/noise lines from the reply on stdout."""
        kept = [
            line for line in stdout.splitlines()
            if not line.strip().startswith(_NOISE_PREFIXES)
            and not _DIFF_LINE_RE.match(line)
        ]
        return "\n".join(kept).strip()

    @classmethod
    def _extract_session_id(cls, *streams: str) -> str | None:
        """Hermes prints `session_id: <id>` to stderr; scan the given streams."""
        for stream in streams:
            for line in stream.splitlines():
                m = _SESSION_RE.match(line.strip())
                if m:
                    return m.group(1)
        return None

    # ── main entry ───────────────────────────────────────────────────────────
    async def chat_stream(
        self,
        text: str,
        images: list[str] | None = None,
        tool_executor=None,  # accepted for API parity; Hermes runs its own tools
        **_ignored,
    ) -> AsyncGenerator[dict, None]:
        """Run one Hermes agent turn and yield gemini-compatible chunks."""
        if not self.is_available:
            yield {
                "kind": "text",
                "data": (
                    f"The Hermes brain isn't available — `{self.binary}` was not found on PATH. "
                    "Install Hermes Agent or switch back to the Gemini brain."
                ),
            }
            yield {"kind": "done"}
            return

        image_path = self._decode_image_to_tempfile(images)
        argv = self._build_argv(text, image_path)

        async with self._lock:
            log.info("🜁 Hermes brain: %s", " ".join(a if a != text else "<prompt>" for a in argv))
            try:
                proc = await asyncio.create_subprocess_exec(
                    *argv,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=self.cwd,
                )
            except Exception as e:
                yield {"kind": "text", "data": f"Failed to launch Hermes: {e}"}
                yield {"kind": "done"}
                return

            try:
                stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=self.timeout)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                yield {
                    "kind": "text",
                    "data": f"Hermes took longer than {self.timeout}s and was stopped.",
                }
                yield {"kind": "done"}
                return
            finally:
                if image_path:
                    try:
                        os.remove(image_path)
                    except OSError:
                        pass

        stdout = stdout_b.decode("utf-8", "replace")
        stderr = stderr_b.decode("utf-8", "replace")
        reply = self._clean_reply(stdout)
        session_id = self._extract_session_id(stderr, stdout)
        if session_id:
            self._session_id = session_id  # reuse to resume context next turn
            log.info("🜁 Hermes session: %s", session_id)

        # Detect provider/credential failures surfaced in-band and make them actionable.
        blob = f"{reply}\n{stderr}"
        if (not reply) or any(marker in blob for marker in _ERROR_MARKERS):
            detail = reply or stderr.strip() or "no output"
            hint = ""
            if any(m in blob for m in ("HTTP 40", "credentials", "PERMISSION_DENIED", "does not exist")):
                hint = (
                    " (Hermes model/provider issue — run `hermes model` to pick a working model, "
                    "or set HERMES_MODEL / HERMES_PROVIDER in .env.)"
                )
            yield {"kind": "text", "data": f"Hermes couldn't complete that: {detail[:400]}{hint}"}
            yield {"kind": "done"}
            return

        yield {"kind": "text", "data": reply}
        yield {"kind": "done"}
