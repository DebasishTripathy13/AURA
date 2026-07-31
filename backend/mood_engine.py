"""
Mood Engine — Tracks and infers emotional state from conversation.
Maps moods to companion animation states.
"""

import logging
import time
from typing import Literal

log = logging.getLogger("aura.mood")

MoodType = Literal[
    "idle", "listening", "thinking", "happy", "excited",
    "empathetic", "alert", "sleepy"
]

# Keywords that hint at moods in user messages
MOOD_KEYWORDS: dict[MoodType, list[str]] = {
    "happy": ["thanks", "thank you", "great", "awesome", "love", "perfect", "nice", "good job", "amazing", "wonderful", "yay", "cool", "haha", "lol", "😄", "😊", "🎉"],
    "excited": ["wow", "incredible", "unbelievable", "omg", "!!!", "insane", "mind-blown", "breakthrough", "eureka", "🤯", "🔥", "🚀"],
    "empathetic": ["sad", "frustrated", "annoyed", "angry", "hate", "ugh", "sigh", "tired", "exhausted", "stuck", "confused", "struggling", "help me", "don't understand", "😢", "😠", "😤"],
    "alert": ["urgent", "emergency", "critical", "error", "broken", "crash", "bug", "deadline", "asap", "immediately", "⚠️", "🚨"],
    "sleepy": ["goodnight", "going to bed", "tired", "sleepy", "yawn", "rest", "nap", "late night", "💤", "😴"],
}

# Mood → 3D companion visual config
MOOD_VISUAL_CONFIG: dict[MoodType, dict] = {
    "idle":       {"color": "#4a9eff", "intensity": 0.5, "speed": 0.3, "particles": False},
    "listening":  {"color": "#00e5ff", "intensity": 0.7, "speed": 0.6, "particles": False},
    "thinking":   {"color": "#b388ff", "intensity": 0.8, "speed": 1.2, "particles": True},
    "happy":      {"color": "#69f0ae", "intensity": 0.9, "speed": 0.8, "particles": True},
    "excited":    {"color": "#ffd740", "intensity": 1.0, "speed": 1.5, "particles": True},
    "empathetic": {"color": "#ff80ab", "intensity": 0.6, "speed": 0.2, "particles": False},
    "alert":      {"color": "#ff6e40", "intensity": 1.0, "speed": 2.0, "particles": True},
    "sleepy":     {"color": "#3d5afe", "intensity": 0.3, "speed": 0.1, "particles": False},
}


# Minimum seconds to hold a mood before allowing change back to idle
MOOD_HOLD_SECONDS = 15


class MoodEngine:
    """Manages companion mood state with smooth transitions."""

    def __init__(self):
        self.current_mood: MoodType = "idle"
        self.mood_confidence: float = 0.0
        self.last_interaction: float = time.time()
        self.last_mood_change: float = 0.0
        self.session_start: float = time.time()
        self.interaction_count: int = 0

    def update_from_text(self, text: str):
        """Infer mood from incoming user text."""
        text_lower = text.lower()
        self.last_interaction = time.time()
        self.interaction_count += 1

        best_mood: MoodType = "idle"
        best_score = 0

        for mood, keywords in MOOD_KEYWORDS.items():
            score = sum(1 for kw in keywords if kw in text_lower)
            if score > best_score:
                best_score = score
                best_mood = mood

        if best_score > 0:
            self.set_mood(best_mood)
        # Questions default to listening
        elif text.strip().endswith("?"):
            self.set_mood("listening")

    def detect_mood(self, response_text: str) -> MoodType:
        """Detect the appropriate mood for a response.
        Returns current mood if nothing strong is detected (avoids flickering)."""
        text_lower = response_text.lower()

        # Check for mood indicators in response
        for mood, keywords in MOOD_KEYWORDS.items():
            score = sum(1 for kw in keywords if kw in text_lower)
            if score >= 2:
                return mood

        # Check for soft indicators
        if any(w in text_lower for w in ["sorry", "understand", "difficult", "tough"]):
            return "empathetic"
        if any(w in text_lower for w in ["here you go", "sure thing", "done", "let me help", "absolutely", "of course"]):
            return "happy"

        # Preserve current mood instead of snapping back to idle
        # This prevents video/visual flickering
        return self.current_mood

    def set_mood(self, mood: MoodType):
        """Set the current mood, respecting minimum hold time for non-idle moods."""
        now = time.time()
        # If switching TO idle and current mood was recently set, hold it
        if mood == "idle" and self.current_mood != "idle":
            elapsed = now - self.last_mood_change
            if elapsed < MOOD_HOLD_SECONDS:
                log.debug("Mood hold: keeping %s (%.0fs < %ds)",
                          self.current_mood, elapsed, MOOD_HOLD_SECONDS)
                return
        if mood != self.current_mood:
            log.info("Mood: %s → %s", self.current_mood, mood)
            self.last_mood_change = now
        self.current_mood = mood
        self.last_interaction = time.time()

    def get_visual_config(self) -> dict:
        """Get the visual config for the current mood."""
        return MOOD_VISUAL_CONFIG.get(self.current_mood, MOOD_VISUAL_CONFIG["idle"])

    def check_idle(self) -> MoodType | None:
        """Check if user has been idle and suggest a mood transition."""
        elapsed = time.time() - self.last_interaction
        hour = time.localtime().tm_hour

        if elapsed > 600:  # 10+ minutes idle
            if hour >= 22 or hour < 6:
                return "sleepy"
            return "idle"
        return None

    def get_session_minutes(self) -> int:
        """How many minutes since session started."""
        return int((time.time() - self.session_start) / 60)
