"""
LCE Cognitive State — Latent Cognitive Substrate (Layer 1)

Implements Definition 2 & 3 from the LCE paper:
- Latent Cognitive Substrate: high-dimensional representation of implicit world knowledge
- Cognitive State z_t: current beliefs, memories, and processing context

This module tracks Aura's cognitive state as a vector in latent space,
enabling coherence measurement, identity persistence, and phase transition detection.

Reference: "Latent Cognitive Elicitation: A Coherence-Driven Paradigm for AI" (Tripathy, 2026)
"""

import json
import logging
import math
import time
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np

log = logging.getLogger("aura.lce.state")

# Persistence
DATA_DIR = Path(__file__).resolve().parent.parent / ".aura" / "lce"


class CognitiveState:
    """
    Represents a single cognitive state z_t ∈ Z (Definition 3).
    
    The state vector encodes:
    - Belief dimensions (what Aura currently holds true)
    - Identity dimensions (who Aura is)
    - Emotional dimensions (current affect)
    - Contextual dimensions (conversation/environment context)
    - Causal dimensions (action-outcome model)
    """

    def __init__(self, dim: int = 64):
        self.dim = dim
        self.vector = np.zeros(dim, dtype=np.float32)
        self.timestamp = time.time()
        self.context_hash: str = ""
        self.confidence = np.ones(dim, dtype=np.float32) * 0.5  # per-dimension confidence

    def to_dict(self) -> dict:
        return {
            "vector": self.vector.tolist(),
            "timestamp": self.timestamp,
            "context_hash": self.context_hash,
            "confidence": self.confidence.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CognitiveState":
        dim = len(data.get("vector", []))
        state = cls(dim=dim if dim > 0 else 64)
        state.vector = np.array(data["vector"], dtype=np.float32)
        state.timestamp = data.get("timestamp", time.time())
        state.context_hash = data.get("context_hash", "")
        if "confidence" in data:
            state.confidence = np.array(data["confidence"], dtype=np.float32)
        return state

    def cosine_similarity(self, other: "CognitiveState") -> float:
        """Cosine similarity between two cognitive states."""
        norm_a = np.linalg.norm(self.vector)
        norm_b = np.linalg.norm(other.vector)
        if norm_a < 1e-8 or norm_b < 1e-8:
            return 0.0
        return float(np.dot(self.vector, other.vector) / (norm_a * norm_b))

    def l2_distance(self, other: "CognitiveState") -> float:
        """L2 distance between cognitive states (Eq. 2 component)."""
        return float(np.linalg.norm(self.vector - other.vector))


class LatentCognitiveSubstrate:
    """
    Layer 1: Latent Cognitive Substrate (Section 3.3.1)
    
    Maintains the trajectory of cognitive states over time.
    Provides the foundation for all pressure field computations.
    
    The substrate can be:
    - Frozen (pure elicitation from existing model knowledge)
    - Semi-frozen (minimal adaptation based on coherence pressure)
    - Slowly updated (long-term coherence optimization)
    """

    # Dimension allocation for the cognitive state vector
    BELIEF_DIMS = slice(0, 16)       # What Aura holds true
    IDENTITY_DIMS = slice(16, 28)    # Who Aura is (stable core)
    EMOTION_DIMS = slice(28, 36)     # Current affect
    CONTEXT_DIMS = slice(36, 48)     # Situational encoding
    CAUSAL_DIMS = slice(48, 56)      # Action-outcome expectations
    META_DIMS = slice(56, 64)        # Meta-cognitive state (certainty, engagement)

    def __init__(self, dim: int = 64, max_history: int = 500):
        self.dim = dim
        self.max_history = max_history
        self.current_state = CognitiveState(dim=dim)
        self.state_history: deque[CognitiveState] = deque(maxlen=max_history)
        self.update_mode = "semi-frozen"  # frozen | semi-frozen | slow-update
        self.adaptation_rate = 0.05       # learning rate for state updates
        self._init_identity_core()
        self._load()

    def _init_identity_core(self):
        """Initialize Aura's identity dimensions with stable baseline."""
        # These represent Aura's core identity — should remain stable (Identity Pressure)
        identity = self.current_state.vector[self.IDENTITY_DIMS]
        identity[:] = np.array([
            0.85,   # warmth
            0.70,   # humor
            0.90,   # curiosity
            0.45,   # assertiveness
            0.75,   # playfulness
            0.60,   # protectiveness
            0.80,   # patience
            0.35,   # sass
            0.70,   # creativity
            0.65,   # empathy
            0.80,   # loyalty
            0.55,   # independence
        ], dtype=np.float32)
        # High confidence in identity dimensions
        self.current_state.confidence[self.IDENTITY_DIMS] = 0.9

    def _load(self):
        """Load persisted cognitive state history."""
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        state_file = DATA_DIR / "cognitive_states.json"
        try:
            if state_file.exists():
                data = json.loads(state_file.read_text())
                for s in data.get("history", [])[-self.max_history:]:
                    self.state_history.append(CognitiveState.from_dict(s))
                if data.get("current"):
                    loaded = CognitiveState.from_dict(data["current"])
                    # Preserve identity core, load everything else
                    identity_backup = self.current_state.vector[self.IDENTITY_DIMS].copy()
                    self.current_state = loaded
                    # Blend identity (80% stable, 20% loaded — slow drift allowed)
                    self.current_state.vector[self.IDENTITY_DIMS] = (
                        0.8 * identity_backup + 0.2 * loaded.vector[self.IDENTITY_DIMS]
                    )
                log.info("Loaded %d cognitive states from history", len(self.state_history))
        except Exception as e:
            log.warning("Failed to load cognitive state: %s", e)

    def save(self):
        """Persist cognitive state."""
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        state_file = DATA_DIR / "cognitive_states.json"
        try:
            # Save last 100 states (keep disk usage reasonable)
            history = list(self.state_history)[-100:]
            data = {
                "current": self.current_state.to_dict(),
                "history": [s.to_dict() for s in history],
                "update_mode": self.update_mode,
            }
            state_file.write_text(json.dumps(data))
        except Exception as e:
            log.warning("Failed to save cognitive state: %s", e)

    def encode_interaction(
        self,
        user_text: str,
        response_text: str,
        mood: str,
        traits: dict,
        memories: list,
        inner_state: dict,
    ) -> CognitiveState:
        """
        Encode an interaction into a new cognitive state z_t.
        
        This maps the high-level interaction into the latent space,
        serving as the encoding function f: X → Z (Definition 2).
        """
        new_state = CognitiveState(dim=self.dim)
        new_state.timestamp = time.time()
        new_state.context_hash = str(hash(user_text[:100]))

        # ── Belief dimensions: encode from conversation content ──
        belief_vec = self._text_to_belief_vector(user_text, response_text)
        new_state.vector[self.BELIEF_DIMS] = belief_vec

        # ── Identity dimensions: maintain from current (slow drift) ──
        identity_drift = self.adaptation_rate if self.update_mode != "frozen" else 0.0
        current_identity = self.current_state.vector[self.IDENTITY_DIMS]
        trait_vec = np.array([
            traits.get("warmth", 0.5),
            traits.get("humor", 0.5),
            traits.get("curiosity", 0.5),
            traits.get("assertiveness", 0.5),
            traits.get("playfulness", 0.5),
            traits.get("protectiveness", 0.5),
            traits.get("patience", 0.5),
            traits.get("sass", 0.5),
            0.7,  # creativity
            0.65, # empathy
            0.8,  # loyalty
            0.55, # independence
        ], dtype=np.float32)
        new_state.vector[self.IDENTITY_DIMS] = (
            (1 - identity_drift) * current_identity + identity_drift * trait_vec
        )

        # ── Emotion dimensions ──
        emotion_map = {
            "idle": [0.5, 0.3, 0.5, 0.2, 0.5, 0.3, 0.2, 0.5],
            "happy": [0.9, 0.8, 0.7, 0.1, 0.8, 0.6, 0.3, 0.7],
            "excited": [0.95, 0.9, 0.9, 0.05, 0.9, 0.8, 0.5, 0.85],
            "empathetic": [0.7, 0.4, 0.6, 0.6, 0.3, 0.8, 0.2, 0.6],
            "alert": [0.6, 0.7, 0.3, 0.3, 0.4, 0.5, 0.8, 0.4],
            "sleepy": [0.3, 0.1, 0.4, 0.2, 0.2, 0.3, 0.1, 0.3],
            "listening": [0.6, 0.5, 0.7, 0.15, 0.5, 0.4, 0.3, 0.6],
            "thinking": [0.5, 0.6, 0.5, 0.1, 0.4, 0.5, 0.4, 0.5],
        }
        emo_vec = np.array(emotion_map.get(mood, emotion_map["idle"]), dtype=np.float32)
        new_state.vector[self.EMOTION_DIMS] = emo_vec

        # ── Context dimensions: encode semantic features of input ──
        ctx_vec = self._text_to_context_vector(user_text)
        new_state.vector[self.CONTEXT_DIMS] = ctx_vec

        # ── Causal dimensions: action-outcome expectations ──
        causal_vec = self._compute_causal_state(user_text, response_text)
        new_state.vector[self.CAUSAL_DIMS] = causal_vec

        # ── Meta-cognitive dimensions ──
        meta_vec = np.array([
            inner_state.get("energy", 0.5),
            inner_state.get("engagement", 0.5),
            inner_state.get("affection", 0.3),
            min(len(memories) / 100.0, 1.0),  # memory fullness
            0.5,  # uncertainty level
            0.7,  # self-awareness
            0.6,  # coherence self-estimate
            0.5,  # exploration drive
        ], dtype=np.float32)
        new_state.vector[self.META_DIMS] = meta_vec

        # Record in history
        self.state_history.append(self.current_state)
        self.current_state = new_state

        # Periodic save
        if len(self.state_history) % 10 == 0:
            self.save()

        return new_state

    def _text_to_belief_vector(self, user_text: str, response_text: str) -> np.ndarray:
        """
        Simple belief encoding from text content.
        Maps text features to belief dimensions.
        """
        combined = (user_text + " " + response_text).lower()
        vec = np.zeros(16, dtype=np.float32)

        # Topic dimensions (rough semantic categories)
        topics = {
            0: ["code", "program", "debug", "function", "variable", "error", "python", "javascript"],
            1: ["music", "song", "listen", "band", "playlist", "melody"],
            2: ["work", "project", "deadline", "meeting", "task", "productivity"],
            3: ["personal", "feel", "emotion", "life", "family", "friend"],
            4: ["learn", "study", "knowledge", "understand", "explain", "teach"],
            5: ["create", "design", "build", "make", "art", "generate"],
            6: ["help", "assist", "solve", "fix", "support", "guide"],
            7: ["fun", "game", "play", "joke", "laugh", "humor"],
            8: ["think", "opinion", "believe", "agree", "disagree", "perspective"],
            9: ["remember", "memory", "past", "history", "before", "recall"],
            10: ["future", "plan", "goal", "hope", "dream", "want"],
            11: ["system", "computer", "file", "terminal", "command", "install"],
            12: ["weather", "time", "date", "news", "world", "event"],
            13: ["health", "sleep", "break", "rest", "exercise", "eat"],
            14: ["curious", "wonder", "interesting", "fascinating", "explore", "discover"],
            15: ["trust", "honest", "truth", "real", "genuine", "sincere"],
        }

        for dim, keywords in topics.items():
            score = sum(1 for kw in keywords if kw in combined) / max(len(keywords), 1)
            vec[dim] = min(score, 1.0)

        return vec

    def _text_to_context_vector(self, text: str) -> np.ndarray:
        """Encode contextual features of input text."""
        vec = np.zeros(12, dtype=np.float32)
        lower = text.lower()

        vec[0] = min(len(text) / 500.0, 1.0)                    # message length
        vec[1] = 1.0 if text.strip().endswith("?") else 0.0     # is question
        vec[2] = min(text.count("!") / 3.0, 1.0)                # exclamation intensity
        vec[3] = 1.0 if any(w in lower for w in ["please", "could you", "can you"]) else 0.0  # politeness
        vec[4] = 1.0 if any(w in lower for w in ["urgent", "asap", "now", "quickly"]) else 0.0  # urgency
        vec[5] = min(lower.count("\n") / 10.0, 1.0)             # multi-line
        vec[6] = 1.0 if any(w in lower for w in ["thanks", "thank", "appreciate"]) else 0.0  # gratitude
        vec[7] = 1.0 if any(w in lower for w in ["sorry", "apologize", "my bad"]) else 0.0  # apology
        # Time-of-day encoding (cyclic)
        hour = time.localtime().tm_hour
        vec[8] = math.sin(2 * math.pi * hour / 24)
        vec[9] = math.cos(2 * math.pi * hour / 24)
        vec[10] = 1.0 if any(c in text for c in ["```", "def ", "class ", "import "]) else 0.0  # code content
        vec[11] = min(len(text.split()) / 100.0, 1.0)  # word density

        return vec

    def _compute_causal_state(self, user_text: str, response_text: str) -> np.ndarray:
        """Encode the causal relationship between input and response."""
        vec = np.zeros(8, dtype=np.float32)
        u_lower = user_text.lower()
        r_lower = response_text.lower()

        # Action-type encoding
        vec[0] = 1.0 if any(w in u_lower for w in ["open", "run", "execute", "start"]) else 0.0  # command
        vec[1] = 1.0 if any(w in u_lower for w in ["what", "why", "how", "explain"]) else 0.0  # inquiry
        vec[2] = 1.0 if any(w in u_lower for w in ["create", "make", "generate", "write"]) else 0.0  # creation
        vec[3] = 1.0 if any(w in u_lower for w in ["fix", "debug", "solve", "help"]) else 0.0  # problem-solving

        # Outcome encoding
        vec[4] = 1.0 if any(w in r_lower for w in ["done", "completed", "here", "created"]) else 0.0  # success
        vec[5] = 1.0 if any(w in r_lower for w in ["error", "can't", "unable", "sorry"]) else 0.0  # failure
        vec[6] = 1.0 if any(w in r_lower for w in ["let me", "i'll", "working on"]) else 0.0  # in-progress
        vec[7] = min(len(response_text) / len(user_text) if len(user_text) > 0 else 1.0, 2.0) / 2.0  # response ratio

        return vec

    def get_recent_states(self, n: int = 10) -> list[CognitiveState]:
        """Get the last n cognitive states."""
        states = list(self.state_history)
        return states[-n:] if len(states) >= n else states

    def get_identity_vector(self) -> np.ndarray:
        """Get the current identity sub-vector (for stability tracking)."""
        return self.current_state.vector[self.IDENTITY_DIMS].copy()
