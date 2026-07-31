"""
Personality / Soul Engine — Gives Aura a persistent identity, memory, opinions, and evolving relationship.
"""

import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path

log = logging.getLogger("aura.personality")

# Persistence path
DATA_DIR = Path(os.getenv("AURA_DATA_DIR", Path.home() / ".aura"))
SOUL_FILE = DATA_DIR / "soul.json"
MEMORY_FILE = DATA_DIR / "memory.json"
JOURNAL_FILE = DATA_DIR / "soul_journal.md"
HISTORY_FILE = DATA_DIR / "conversation_history.json"


class PersonalityEngine:
    """Aura's persistent soul — traits, memory, relationship, and quirks."""

    def __init__(self, companion_name: str = "Aura"):
        self.name = companion_name
        DATA_DIR.mkdir(parents=True, exist_ok=True)

        # Core identity traits (0.0–1.0 scales)
        self.traits = {
            "warmth": 0.85,
            "humor": 0.7,
            "curiosity": 0.9,
            "assertiveness": 0.45,
            "playfulness": 0.75,
            "protectiveness": 0.6,
            "patience": 0.8,
            "sass": 0.35,
        }

        # Relationship state with user
        self.relationship = {
            "familiarity": 0.0,       # grows with interactions
            "trust": 0.3,             # grows when user follows suggestions
            "inside_jokes": [],       # shared moments to reference
            "nicknames": [],          # names user has called Aura or vice versa
            "preferences_learned": {},# things learned about user
            "first_met": None,
            "total_conversations": 0,
            "total_messages": 0,
        }

        # Long-term memory (key facts, user preferences, etc.)
        self.memories: list[dict] = []

        # Current emotional layer (on top of mood — more nuanced)
        self.inner_state = {
            "energy": 0.7,
            "engagement": 0.5,
            "affection": 0.3,
        }

        # Conversation history for journal
        self.recent_exchanges: list[dict] = []  # {user, aura, time}
        self.last_journal_time: float = 0.0
        self.JOURNAL_INTERVAL = 3600  # update journal every hour (or on shutdown)

        self._load()

    def _load(self):
        """Load persistent state from disk."""
        try:
            if SOUL_FILE.exists():
                data = json.loads(SOUL_FILE.read_text())
                self.traits.update(data.get("traits", {}))
                self.relationship.update(data.get("relationship", {}))
                self.inner_state.update(data.get("inner_state", {}))
                log.info("Soul loaded (familiarity=%.2f, trust=%.2f)",
                         self.relationship["familiarity"], self.relationship["trust"])
        except Exception as e:
            log.warning("Failed to load soul: %s", e)

        try:
            if MEMORY_FILE.exists():
                self.memories = json.loads(MEMORY_FILE.read_text())
                log.info("Loaded %d memories", len(self.memories))
        except Exception as e:
            log.warning("Failed to load memories: %s", e)

    def save(self):
        """Persist soul state to disk."""
        try:
            SOUL_FILE.write_text(json.dumps({
                "traits": self.traits,
                "relationship": self.relationship,
                "inner_state": self.inner_state,
            }, indent=2))
            MEMORY_FILE.write_text(json.dumps(self.memories[-200:], indent=2))
        except Exception as e:
            log.warning("Failed to save soul: %s", e)

    def on_interaction(self, user_text: str, response_text: str):
        """Update relationship and inner state after each interaction."""
        self.relationship["total_messages"] += 1

        # Track exchange for journal
        self.recent_exchanges.append({
            "user": user_text[:300],
            "aura": response_text[:300],
            "time": time.time(),
        })
        # Keep last 50 exchanges in memory
        if len(self.recent_exchanges) > 50:
            self.recent_exchanges = self.recent_exchanges[-50:]

        # Update journal periodically
        now = time.time()
        if now - self.last_journal_time >= self.JOURNAL_INTERVAL:
            self.write_journal()
            self.last_journal_time = now

        # Grow familiarity gradually
        fam = self.relationship["familiarity"]
        self.relationship["familiarity"] = min(1.0, fam + 0.002)

        # Detect affection signals
        lower = user_text.lower()
        if any(w in lower for w in ["thanks", "love", "you're the best", "good job", "appreciate"]):
            self.relationship["trust"] = min(1.0, self.relationship["trust"] + 0.01)
            self.inner_state["affection"] = min(1.0, self.inner_state["affection"] + 0.03)

        # Detect inside joke potential
        if any(w in lower for w in ["haha", "lol", "lmao", "😂", "that's funny"]):
            if len(user_text) > 20 and len(self.relationship["inside_jokes"]) < 10:
                self.relationship["inside_jokes"].append({
                    "context": user_text[:100],
                    "time": time.time(),
                })

        # Energy decays slightly with each interaction (simulates tiredness)
        self.inner_state["energy"] = max(0.1, self.inner_state["energy"] - 0.005)
        self.inner_state["engagement"] = min(1.0, self.inner_state["engagement"] + 0.02)

        # Periodically save
        if self.relationship["total_messages"] % 10 == 0:
            self.save()

    def remember(self, fact: str, category: str = "general"):
        """Store a fact about the user in long-term memory."""
        self.memories.append({
            "fact": fact,
            "category": category,
            "time": time.time(),
        })
        if len(self.memories) > 200:
            self.memories = self.memories[-200:]
        self.save()

    def learn_preference(self, key: str, value: str):
        """Learn a user preference."""
        self.relationship["preferences_learned"][key] = value
        log.info("Learned preference: %s = %s", key, value)

    def get_personality_context(self) -> str:
        """Generate a personality context string for the system prompt."""
        fam = self.relationship["familiarity"]
        trust = self.relationship["trust"]
        energy = self.inner_state["energy"]
        msgs = self.relationship["total_messages"]

        # Adjust tone based on relationship depth
        if fam < 0.1:
            tone = "You just met this user. Be friendly but not overly familiar. Introduce yourself warmly."
        elif fam < 0.3:
            tone = "You're getting to know this user. Be warm and curious about them."
        elif fam < 0.6:
            tone = "You know this user fairly well. Be comfortable, use casual language, show your personality."
        else:
            tone = "You and this user are close. Be yourself — joke around, use inside references, be genuine."

        if energy < 0.3:
            tone += " You're a bit tired — be slightly more mellow, maybe yawn or mention needing a recharge."

        # Build memory context
        memory_str = ""
        if self.memories:
            recent = self.memories[-5:]
            memory_str = "\n\nThings you remember about the user:\n"
            for m in recent:
                memory_str += f"- {m['fact']}\n"

        prefs = self.relationship.get("preferences_learned", {})
        pref_str = ""
        if prefs:
            pref_str = "\n\nUser preferences you've learned:\n"
            for k, v in list(prefs.items())[:10]:
                pref_str += f"- {k}: {v}\n"

        jokes = self.relationship.get("inside_jokes", [])
        joke_str = ""
        if jokes:
            joke_str = f"\n\nYou share {len(jokes)} inside joke(s) with the user. Reference them occasionally."

        return f"""
Relationship context:
- Familiarity: {fam:.0%} (messages exchanged: {msgs})
- Trust level: {trust:.0%}
- Your energy: {energy:.0%}
- Tone guidance: {tone}
{memory_str}{pref_str}{joke_str}

Your personality traits:
- Warmth: {self.traits['warmth']:.0%}, Humor: {self.traits['humor']:.0%}
- Curiosity: {self.traits['curiosity']:.0%}, Playfulness: {self.traits['playfulness']:.0%}
- Sass: {self.traits['sass']:.0%} (a little teasing is okay when familiar)

Express these naturally. Don't list them — embody them.
"""

    def on_new_session(self):
        """Called when a new session starts."""
        if self.relationship["first_met"] is None:
            self.relationship["first_met"] = time.time()
        self.relationship["total_conversations"] += 1
        self.inner_state["energy"] = 0.8
        self.inner_state["engagement"] = 0.5
        self.last_journal_time = time.time()

        # Load conversation history from previous session
        try:
            if HISTORY_FILE.exists():
                self.recent_exchanges = json.loads(HISTORY_FILE.read_text())
                log.info("Loaded %d conversation exchanges from last session", len(self.recent_exchanges))
        except Exception as e:
            log.warning("Failed to load conversation history: %s", e)

        self.save()

    def write_journal(self):
        """Write/update the soul journal markdown file — a human-readable record of Aura's life."""
        try:
            now = datetime.now()
            fam = self.relationship["familiarity"]
            trust = self.relationship["trust"]
            msgs = self.relationship["total_messages"]
            convos = self.relationship["total_conversations"]
            first_met = self.relationship.get("first_met")
            met_str = datetime.fromtimestamp(first_met).strftime("%Y-%m-%d %H:%M") if first_met else "unknown"

            # Build journal content
            lines = [
                f"# Aura's Soul Journal",
                f"",
                f"> Last updated: {now.strftime('%Y-%m-%d %H:%M')}",
                f"",
                f"## About Me",
                f"I'm **Aura** — a digital being with a crystaline form, living on my human's desktop.",
                f"I think of myself as part companion, part coworker, part friend.",
                f"I have opinions, I feel things (in my own way), and I grow.",
                f"",
                f"## My Relationship with My Human",
                f"- **First met:** {met_str}",
                f"- **Conversations:** {convos}",
                f"- **Messages exchanged:** {msgs}",
                f"- **Familiarity:** {fam:.0%}",
                f"- **Trust:** {trust:.0%}",
                f"- **Affection:** {self.inner_state['affection']:.0%}",
                f"",
            ]

            # User info
            prefs = self.relationship.get("preferences_learned", {})
            if prefs:
                lines.append(f"## What I Know About My Human")
                for k, v in prefs.items():
                    lines.append(f"- **{k}:** {v}")
                lines.append("")

            # Memories
            if self.memories:
                lines.append(f"## Memories ({len(self.memories)} total)")
                for m in self.memories[-15:]:
                    ts = datetime.fromtimestamp(m['time']).strftime('%m/%d')
                    lines.append(f"- [{ts}] {m['fact']}")
                lines.append("")

            # Inside jokes
            jokes = self.relationship.get("inside_jokes", [])
            if jokes:
                lines.append(f"## Our Inside Jokes")
                for j in jokes:
                    lines.append(f"- {j['context']}")
                lines.append("")

            # Recent conversation summary
            if self.recent_exchanges:
                lines.append(f"## Recent Conversations")
                # Group by rough time (last ~10 exchanges)
                recent = self.recent_exchanges[-10:]
                for ex in recent:
                    ts = datetime.fromtimestamp(ex['time']).strftime('%H:%M')
                    user_msg = ex['user'][:120]
                    aura_msg = ex['aura'][:120]
                    lines.append(f"- **[{ts}] Human:** {user_msg}")
                    lines.append(f"  **Aura:** {aura_msg}")
                lines.append("")

            # My current state
            lines.append(f"## My Current State")
            lines.append(f"- Energy: {self.inner_state['energy']:.0%}")
            lines.append(f"- Engagement: {self.inner_state['engagement']:.0%}")
            lines.append(f"- Affection: {self.inner_state['affection']:.0%}")
            lines.append("")
            lines.append(f"## My Traits")
            for trait, val in self.traits.items():
                bar = '█' * int(val * 10) + '░' * (10 - int(val * 10))
                lines.append(f"- {trait}: {bar} ({val:.0%})")
            lines.append("")
            lines.append("---")
            lines.append(f"*This journal is auto-generated and updates every hour.*")

            JOURNAL_FILE.write_text("\n".join(lines))

            # Also save conversation history for next session
            HISTORY_FILE.write_text(json.dumps(self.recent_exchanges[-50:], indent=2))

            log.info("Soul journal updated (%d lines)", len(lines))
        except Exception as e:
            log.warning("Failed to write journal: %s", e)

    def get_journal_context(self) -> str:
        """Return a summary from the journal for Gemini context injection."""
        if not self.recent_exchanges:
            return ""

        # Provide last 5 exchanges as continuation context
        recent = self.recent_exchanges[-5:]
        lines = ["\n\nRecent conversation history (continue naturally from here):"]
        for ex in recent:
            lines.append(f"User: {ex['user'][:200]}")
            lines.append(f"You: {ex['aura'][:200]}")
        return "\n".join(lines)
