"""
Skill Resolver — SYNAPSE-backed scale-invariant tool activation for Aura.

Problem: Aura declares *every* tool to the model on every turn (see
gemini_service.TOOL_DECLARATIONS + custom skills). Per-turn context therefore
grows linearly with the number of skills — exactly the flaw SYNAPSE fixes.

This bridge builds a SYNAPSE Capability Knowledge Graph (CKG) from Aura's tool
catalog and, for each user message, resolves a small, bounded activation set of
the most relevant tools. The model sees ~k tools instead of all T, so adding
skills (including user-created custom skills) no longer bloats the prompt.

A minimal "always-on" set (persona/memory tools) is always unioned in so Aura
can still set its mood or remember a fact regardless of the query. If the
resolver finds nothing relevant (a grounded miss — e.g. plain chit-chat), only
the always-on set is exposed.

Uses the vendored numpy-only SYNAPSE core in backend/synapse/.
"""

from __future__ import annotations

import logging
import os

log = logging.getLogger("aura.synapse")

# Tools always exposed regardless of the query — Aura's embodiment/memory verbs
# that fire opportunistically rather than in response to an explicit request.
DEFAULT_ALWAYS_ON = ("change_mood", "remember_fact", "learn_preference")

# Lightweight ontology tags to enrich the CKG beyond raw description text.
# Keyword → concept tag; a tool gets every tag whose keyword appears in its
# name or description. Purely additive signal for the resolver's tag seeding.
_TAG_KEYWORDS = {
    "file": ("filesystem",), "read": ("filesystem",), "write": ("filesystem",),
    "edit": ("filesystem",), "directory": ("filesystem",), "glob": ("filesystem",),
    "grep": ("search", "filesystem"), "search": ("search",), "find": ("search",),
    "command": ("shell", "system"), "shell": ("shell", "system"), "run": ("shell", "system"),
    "application": ("system",), "open": ("system",), "timer": ("system",),
    "web": ("web",), "url": ("web",), "fetch": ("web",), "browse": ("web",),
    "screenshot": ("vision", "screen"), "screen": ("vision", "screen"),
    "camera": ("vision", "camera"), "image": ("vision", "image"),
    "music": ("media", "audio"), "youtube": ("media", "audio"), "play": ("media",),
    "mood": ("persona",), "remember": ("memory",), "fact": ("memory",),
    "preference": ("memory", "persona"), "memory": ("memory",),
    "skill": ("meta",), "agent": ("meta", "agentic"), "spawn": ("meta", "agentic"),
    "generate": ("creative",), "create": ("creative", "meta"),
}


class SkillResolver:
    def __init__(self, k: int | None = None, always_on=DEFAULT_ALWAYS_ON):
        self.enabled = os.getenv("SYNAPSE_SKILL_RESOLUTION", "1") == "1"
        self.k = int(os.getenv("SYNAPSE_ACTIVATION_K", str(k if k is not None else 8)))
        self.always_on = set(always_on)
        self._ckg = None
        self._resolver = None
        self._decl_by_name: dict = {}
        self._catalog_sig: tuple | None = None
        self._load_failed = False
        self.last_diag: dict = {}
        # Optional callable(name)->float from the self-improvement engine; lets
        # proven skills rank higher and flaky ones sink in the CKG scoring.
        self.success_rate_fn = None

    # ── catalog helpers ──────────────────────────────────────────────────────
    @staticmethod
    def _decl_name(d) -> str:
        return getattr(d, "name", "") or ""

    @staticmethod
    def _decl_desc(d) -> str:
        return getattr(d, "description", "") or ""

    def _catalog_signature(self, declarations) -> tuple:
        return tuple(sorted(self._decl_name(d) for d in declarations))

    @classmethod
    def _tags_for(cls, name: str, desc: str) -> list[str]:
        blob = f"{name} {desc}".lower()
        tags: set[str] = set()
        for kw, concepts in _TAG_KEYWORDS.items():
            if kw in blob:
                tags.update(concepts)
        return sorted(tags)

    # ── CKG build ────────────────────────────────────────────────────────────
    def _build(self, declarations) -> bool:
        try:
            from synapse import CKG, Resolver, ResolverConfig, HashingEmbedder, CapabilityNode
        except Exception as e:
            log.warning("SYNAPSE core unavailable — skill resolution disabled: %s", e)
            self._load_failed = True
            return False

        embedder = HashingEmbedder(dim=256)
        corpus, specs = [], []
        for d in declarations:
            name = self._decl_name(d)
            if not name:
                continue
            desc = self._decl_desc(d)
            tags = self._tags_for(name, desc)
            # Text the embedder/lexical index sees for this capability.
            corpus.append(f"{name} {desc} {' '.join(tags)}")
            specs.append((name, desc, tags, d))

        if not specs:
            return False

        embedder.fit(corpus)  # IDF over the tool catalog → rarer terms discriminate
        ckg = CKG(embedder=embedder)
        self._decl_by_name = {}
        for name, desc, tags, d in specs:
            self._decl_by_name[name] = d
            sr = 0.9
            if self.success_rate_fn is not None:
                try:
                    sr = float(self.success_rate_fn(name))
                except Exception:
                    sr = 0.9
            ckg.add_capability(CapabilityNode(id=name, summary=desc or name, tags=tags, success_rate=sr))
        ckg.index()

        cfg = ResolverConfig(
            k=self.k,
            seed_n=max(40, self.k * 4),
            # We do our own always-on union + fallback, so keep the abstention
            # floor low: let ranking + top-k do the bounding, not hard cutoffs.
            relevance_floor=float(os.getenv("SYNAPSE_RELEVANCE_FLOOR", "0.18")),
        )
        self._ckg = ckg
        self._resolver = Resolver(ckg, cfg)
        self._catalog_sig = self._catalog_signature(declarations)
        log.info("SYNAPSE CKG built: %d skills indexed, k=%d", len(specs), self.k)
        return True

    def _ensure_built(self, declarations) -> bool:
        if self._load_failed:
            return False
        sig = self._catalog_signature(declarations)
        if self._resolver is None or sig != self._catalog_sig:
            return self._build(declarations)
        return True

    def set_success_rate_fn(self, fn) -> None:
        """Wire in the self-improvement engine's success-rate signal and force a
        one-time CKG rebuild so learned reliability affects skill ranking."""
        self.success_rate_fn = fn
        self._catalog_sig = None  # invalidate → rebuild on next resolve

    # ── public API ───────────────────────────────────────────────────────────
    def resolve(self, query: str, declarations: list) -> list:
        """Return the bounded, relevant subset of `declarations` for `query`.

        Falls back to the full list if resolution is disabled/unavailable, so
        behavior degrades safely to the original all-tools path.
        """
        total = len(declarations)
        if not self.enabled or not query or not self._ensure_built(declarations):
            self.last_diag = {"enabled": self.enabled, "resolved": total, "total": total,
                              "grounded_miss": False, "names": None}
            return declarations

        try:
            aset = self._resolver.resolve(query)
        except Exception as e:
            log.warning("SYNAPSE resolve failed (%s) — exposing all tools", e)
            self.last_diag = {"enabled": True, "resolved": total, "total": total,
                              "grounded_miss": False, "error": str(e)}
            return declarations

        resolved = [item.id for item in aset.nodes]
        always = [n for n in self.always_on if n in self._decl_by_name]
        # always-on first, then resolved (dedup, preserve order)
        names = list(dict.fromkeys(always + resolved))
        subset = [self._decl_by_name[n] for n in names if n in self._decl_by_name]

        self.last_diag = {
            "enabled": True,
            "total": total,
            "resolved": len(subset),
            "grounded_miss": aset.grounded_miss,
            "candidate_count": aset.candidate_count,
            "names": names,
            "top": [(item.id, round(item.score, 3)) for item in aset.nodes[:5]],
        }
        log.info("SYNAPSE: %d/%d skills activated for query (miss=%s): %s",
                 len(subset), total, aset.grounded_miss, ", ".join(names))
        return subset

    def get_status(self) -> dict:
        return {
            "enabled": self.enabled and not self._load_failed,
            "k": self.k,
            "indexed_skills": len(self._decl_by_name),
            "always_on": sorted(self.always_on),
            "last": self.last_diag,
        }
