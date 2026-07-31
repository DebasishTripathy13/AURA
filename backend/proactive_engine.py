"""
Proactive Engine — Background intelligence that monitors user context
and generates proactive suggestions without being asked.
"""

import asyncio
import logging
import os
import time
from typing import Callable, Awaitable

log = logging.getLogger("aura.proactive")

PROACTIVE_INTERVAL = int(os.getenv("PROACTIVE_INTERVAL_SECONDS", "300"))
SCREEN_ANALYSIS_INTERVAL = int(os.getenv("SCREEN_ANALYSIS_INTERVAL_SECONDS", "60"))


class ProactiveEngine:
    """Periodically analyzes user context and offers help proactively."""

    def __init__(self, gemini_service, mood_engine):
        self.gemini = gemini_service
        self.mood = mood_engine
        self.last_screen_context: dict | None = None
        self.last_proactive_time: float = 0
        self.last_screen_time: float = 0
        self.error_streak: int = 0
        self.minutes_since_break: int = 0
        self.session_start: float = time.time()

    async def analyze_screen(self, image_b64: str, broadcast: Callable):
        """Analyze a screen capture and potentially offer proactive help."""
        now = time.time()

        # Rate limit screen analysis
        if now - self.last_screen_time < 15:
            return
        self.last_screen_time = now

        context = await self.gemini.analyze_screen_context(image_b64)
        if not context:
            return

        self.last_screen_context = context
        log.info("Screen context: %s", context.get("summary", ""))

        # Detect errors → alert mood
        if context.get("error_detected"):
            self.error_streak += 1
            self.mood.set_mood("alert")
            await broadcast({"type": "mood", "mood": "alert"})

            # After 2 consecutive errors, proactively offer help
            if self.error_streak >= 2:
                suggestion = context.get("suggestion") or "I noticed some errors on your screen — want me to take a look?"
                await broadcast({
                    "type": "proactive",
                    "text": suggestion,
                    "context": "error_detected",
                })
                self.error_streak = 0
        else:
            self.error_streak = max(0, self.error_streak - 1)

        # Detect user mood from screen
        mood_hint = context.get("mood_hint", "")
        if mood_hint == "frustrated":
            self.mood.set_mood("empathetic")
            await broadcast({"type": "mood", "mood": "empathetic"})
        elif mood_hint == "focused":
            self.mood.set_mood("idle")
        elif mood_hint == "relaxed":
            self.mood.set_mood("happy")

    async def run_loop(self, broadcast: Callable):
        """Background loop for proactive behaviors."""
        log.info("Proactive engine started (interval=%ds)", PROACTIVE_INTERVAL)

        # Wait a bit before first proactive action
        await asyncio.sleep(30)

        while True:
            try:
                now = time.time()
                session_minutes = int((now - self.session_start) / 60)

                # ── Break reminder (every 45 minutes of continuous work) ──────
                if session_minutes > 0 and session_minutes % 45 == 0 and session_minutes != self.minutes_since_break:
                    self.minutes_since_break = session_minutes
                    await broadcast({
                        "type": "proactive",
                        "text": f"Hey! You've been at it for {session_minutes} minutes — maybe a quick stretch? Your eyes will thank you! 🧘",
                        "context": "break_reminder",
                    })
                    self.mood.set_mood("empathetic")
                    await broadcast({"type": "mood", "mood": "empathetic"})

                # ── Time-based greetings ──────────────────────────────────────
                hour = time.localtime().tm_hour
                if hour >= 22 and self.mood.current_mood != "sleepy":
                    idle_time = now - self.mood.last_interaction
                    if idle_time > 300:  # 5 min idle late at night
                        self.mood.set_mood("sleepy")
                        await broadcast({"type": "mood", "mood": "sleepy"})
                        await broadcast({
                            "type": "proactive",
                            "text": "It's getting late... don't forget to rest! Your brain does its best work after good sleep. 🌙",
                            "context": "late_night",
                        })

                # ── Idle check ────────────────────────────────────────────────
                idle_mood = self.mood.check_idle()
                if idle_mood and idle_mood != self.mood.current_mood:
                    self.mood.set_mood(idle_mood)
                    await broadcast({"type": "mood", "mood": idle_mood})

                # ── Proactive insight from screen context ─────────────────────
                if (self.last_screen_context
                    and now - self.last_proactive_time > PROACTIVE_INTERVAL):
                    context = {
                        **self.last_screen_context,
                        "minutes_active": session_minutes,
                    }
                    msg = await self.gemini.proactive_message(context)
                    if msg:
                        self.last_proactive_time = now
                        await broadcast({
                            "type": "proactive",
                            "text": msg,
                            "context": "observation",
                        })

            except Exception as e:
                log.warning("Proactive loop error: %s", e)

            await asyncio.sleep(30)
