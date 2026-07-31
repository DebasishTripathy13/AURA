"""
Memory Database — SQLite + FTS5 for persistent, searchable conversation history.
Replaces conversation_history.json with a proper indexed store.

Inspired by Hermes Agent's cross-session search capability.
"""

import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import Optional

log = logging.getLogger("aura.memory_db")

DATA_DIR = Path(__file__).resolve().parent.parent / ".aura"


def _get_conn(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


class MemoryDB:
    """
    SQLite-backed store for conversation history and facts with FTS5 full-text search.
    Drop-in enhancement over the old JSON file approach.
    """

    def __init__(self, data_dir: Path = DATA_DIR):
        data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = data_dir / "memory.db"
        self.conn = _get_conn(self.db_path)
        self._init_schema()
        log.info("MemoryDB initialized at %s", self.db_path)

    def _init_schema(self):
        """Create tables and FTS5 index if not present."""
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS conversations (
                id       INTEGER PRIMARY KEY AUTOINCREMENT,
                ts       REAL NOT NULL,
                role     TEXT NOT NULL,   -- 'user' | 'aura'
                text     TEXT NOT NULL,
                mood     TEXT,
                session  TEXT             -- session identifier (ISO date)
            );

            CREATE TABLE IF NOT EXISTS facts (
                id       INTEGER PRIMARY KEY AUTOINCREMENT,
                ts       REAL NOT NULL,
                fact     TEXT NOT NULL,
                category TEXT DEFAULT 'general',
                source   TEXT DEFAULT 'auto'   -- 'auto' | 'user'
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS conv_fts USING fts5(
                text,
                role,
                mood,
                content='conversations',
                content_rowid='id',
                tokenize='porter ascii'
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS fact_fts USING fts5(
                fact,
                category,
                content='facts',
                content_rowid='id',
                tokenize='porter ascii'
            );

            CREATE TRIGGER IF NOT EXISTS conv_ai AFTER INSERT ON conversations BEGIN
                INSERT INTO conv_fts(rowid, text, role, mood)
                VALUES (new.id, new.text, new.role, new.mood);
            END;

            CREATE TRIGGER IF NOT EXISTS conv_ad AFTER DELETE ON conversations BEGIN
                INSERT INTO conv_fts(conv_fts, rowid, text, role, mood)
                VALUES ('delete', old.id, old.text, old.role, old.mood);
            END;

            CREATE TRIGGER IF NOT EXISTS fact_ai AFTER INSERT ON facts BEGIN
                INSERT INTO fact_fts(rowid, fact, category)
                VALUES (new.id, new.fact, new.category);
            END;

            CREATE TRIGGER IF NOT EXISTS fact_ad AFTER DELETE ON facts BEGIN
                INSERT INTO fact_fts(fact_fts, rowid, fact, category)
                VALUES ('delete', old.id, old.fact, old.category);
            END;
        """)
        self.conn.commit()

    # ── Conversations ──────────────────────────────────────────────────────────

    def add_exchange(self, user_text: str, aura_text: str, mood: str = "idle", session: str = None):
        """Store a user↔aura exchange."""
        ts = time.time()
        if session is None:
            from datetime import date
            session = date.today().isoformat()
        cur = self.conn.cursor()
        cur.execute(
            "INSERT INTO conversations (ts, role, text, mood, session) VALUES (?, 'user', ?, ?, ?)",
            (ts, user_text[:2000], mood, session),
        )
        cur.execute(
            "INSERT INTO conversations (ts, role, text, mood, session) VALUES (?, 'aura', ?, ?, ?)",
            (ts + 0.001, aura_text[:2000], mood, session),
        )
        self.conn.commit()

    def get_recent(self, n: int = 10) -> list[dict]:
        """Return the last N exchanges (pairs) as list of {user, aura, ts, mood}."""
        # Order by id (AUTOINCREMENT) not ts — ts+0.001 offsets can interleave
        # with next exchange's ts when calls happen within the same millisecond.
        rows = self.conn.execute(
            "SELECT id, ts, role, text, mood FROM conversations ORDER BY id DESC LIMIT ?",
            (n * 2,),
        ).fetchall()
        rows = list(reversed(rows))  # back to chronological order

        exchanges = []
        i = 0
        while i < len(rows):
            u = rows[i]
            # Find the immediately following aura reply
            a = rows[i + 1] if i + 1 < len(rows) else None
            if u["role"] == "user" and a and a["role"] == "aura":
                exchanges.append({
                    "user": u["text"],
                    "aura": a["text"],
                    "ts": u["ts"],
                    "mood": u["mood"] or "idle",
                })
                i += 2
            else:
                # Orphaned row (partial exchange) — skip it
                i += 1
        return exchanges[-n:]

    def search_conversations(self, query: str, limit: int = 10) -> list[dict]:
        """Full-text search across all conversation history."""
        try:
            rows = self.conn.execute(
                """SELECT c.id, c.ts, c.role, c.text, c.mood, c.session,
                          highlight(conv_fts, 0, '[', ']') as snippet,
                          rank
                   FROM conv_fts
                   JOIN conversations c ON c.id = conv_fts.rowid
                   WHERE conv_fts MATCH ?
                   ORDER BY rank
                   LIMIT ?""",
                (query, limit),
            ).fetchall()
            return [dict(r) for r in rows]
        except Exception as e:
            log.warning("Conversation search error: %s", e)
            return []

    def get_session_summary(self, session: str) -> list[dict]:
        """Get all exchanges from a specific session date."""
        rows = self.conn.execute(
            "SELECT ts, role, text, mood FROM conversations WHERE session = ? ORDER BY ts",
            (session,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_recent_as_legacy_format(self, n: int = 50) -> list[dict]:
        """Return recent exchanges in the old JSON format for backward compatibility."""
        exchanges = self.get_recent(n)
        return [{"user": e["user"], "aura": e["aura"], "time": e["ts"]} for e in exchanges]

    # ── Facts / Memories ───────────────────────────────────────────────────────

    def add_fact(self, fact: str, category: str = "general", source: str = "auto"):
        """Store a fact about the user."""
        self.conn.execute(
            "INSERT INTO facts (ts, fact, category, source) VALUES (?, ?, ?, ?)",
            (time.time(), fact[:500], category, source),
        )
        self.conn.commit()

    def search_facts(self, query: str, limit: int = 10) -> list[dict]:
        """Full-text search across stored facts."""
        try:
            rows = self.conn.execute(
                """SELECT f.id, f.ts, f.fact, f.category, f.source,
                          highlight(fact_fts, 0, '[', ']') as snippet,
                          rank
                   FROM fact_fts
                   JOIN facts f ON f.id = fact_fts.rowid
                   WHERE fact_fts MATCH ?
                   ORDER BY rank
                   LIMIT ?""",
                (query, limit),
            ).fetchall()
            return [dict(r) for r in rows]
        except Exception as e:
            log.warning("Fact search error: %s", e)
            return []

    def get_recent_facts(self, n: int = 20) -> list[dict]:
        """Return the N most recently added facts."""
        rows = self.conn.execute(
            "SELECT ts, fact, category FROM facts ORDER BY ts DESC LIMIT ?", (n,)
        ).fetchall()
        return [dict(r) for r in rows]

    def import_from_json(self, history_path: Path, facts_path: Path):
        """One-time migration from legacy JSON files."""
        # Import conversation history
        if history_path.exists():
            try:
                exchanges = json.loads(history_path.read_text())
                for ex in exchanges:
                    self.conn.execute(
                        "INSERT OR IGNORE INTO conversations (ts, role, text, mood) VALUES (?, 'user', ?, 'idle')",
                        (ex.get("time", time.time()), ex.get("user", "")[:2000]),
                    )
                    self.conn.execute(
                        "INSERT OR IGNORE INTO conversations (ts, role, text, mood) VALUES (?, 'aura', ?, 'idle')",
                        (ex.get("time", time.time()) + 0.001, ex.get("aura", "")[:2000]),
                    )
                self.conn.commit()
                log.info("Migrated %d exchanges from %s", len(exchanges), history_path)
            except Exception as e:
                log.warning("History migration failed: %s", e)

        # Import facts (memory.json is list of {fact, category, time})
        if facts_path.exists():
            try:
                facts = json.loads(facts_path.read_text())
                for f in facts:
                    self.conn.execute(
                        "INSERT OR IGNORE INTO facts (ts, fact, category) VALUES (?, ?, ?)",
                        (f.get("time", time.time()), f.get("fact", "")[:500], f.get("category", "general")),
                    )
                self.conn.commit()
                log.info("Migrated %d facts from %s", len(facts), facts_path)
            except Exception as e:
                log.warning("Facts migration failed: %s", e)

    def close(self):
        self.conn.close()
