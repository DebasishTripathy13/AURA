"""
Self-Improvement Engine — Aura's autonomous self-healing / self-learning loop.

SYNAPSE (Phase 2) decides *which* skills to expose; this engine watches how
they actually perform and closes the loop:

  • SELF-HEAL     A custom skill that fails repeatedly is auto-diagnosed and
                  rewritten (via an injected LLM repair fn) and re-registered,
                  so broken skills fix themselves instead of staying broken.

  • SELF-LEARN    A shell one-liner the model keeps re-issuing is a missing
                  capability. When a command shape recurs, the engine proposes
                  (or, if enabled, auto-creates) a named custom skill for it.

  • PROMOTE       Per-skill success rates are fed back into the SYNAPSE CKG so
                  proven skills rank higher and flaky ones sink — the Phase-2
                  resolver and this Phase-3 loop reinforce each other.

The engine only observes and never blocks a turn. Healing/promotion are gated
by thresholds, cooldowns, safety checks, and config flags. Built-in skills are
never rewritten (only their stats are tracked); only user/auto custom skills
are eligible for self-healing.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path

log = logging.getLogger("aura.selfimprove")

_BLOCKED = ("rm -rf /", "mkfs", "dd if=", ":(){", "sudo rm", "os.system(", "shutil.rmtree")


def _normalize_command(cmd: str) -> str:
    """Collapse a shell command into a coarse 'shape' so re-issues cluster.

    Numbers, quoted strings and absolute paths are masked so that e.g.
    `du -sh /home/a` and `du -sh /home/b` map to the same shape.
    """
    c = cmd.strip()
    c = re.sub(r"'[^']*'|\"[^\"]*\"", "S", c)      # quoted strings
    c = re.sub(r"/[\w./~-]+", "P", c)               # paths
    c = re.sub(r"\b\d+\b", "N", c)                   # numbers
    c = re.sub(r"\s+", " ", c)
    return c[:120]


class SelfImprovementEngine:
    def __init__(
        self,
        data_dir: Path,
        skills_engine,
        repair_fn=None,          # async (skill: dict, error: str) -> str | None
        broadcast=None,          # async (dict) -> None  — optional UI push
        memory_db=None,          # optional: record learnings to FTS memory
    ):
        self.data_dir = Path(data_dir)
        self.skills = skills_engine
        self.repair_fn = repair_fn
        self.broadcast = broadcast
        self.memory_db = memory_db

        self.heal_threshold = int(os.getenv("SELFHEAL_FAIL_THRESHOLD", "2"))
        self.heal_cooldown = float(os.getenv("SELFHEAL_COOLDOWN_S", "60"))
        self.max_heals = int(os.getenv("SELFHEAL_MAX_ATTEMPTS", "3"))
        self.promote_threshold = int(os.getenv("SELFLEARN_PROMOTE_THRESHOLD", "3"))
        self.auto_promote = os.getenv("SELFLEARN_AUTO_PROMOTE", "0") == "1"
        self.enabled = os.getenv("SELF_IMPROVE", "1") == "1"

        self.stats: dict[str, dict] = {}          # tool -> counters
        self.cmd_shapes: dict[str, dict] = {}     # command shape -> {count, example}
        self._last_heal: dict[str, float] = {}
        self._promoted_shapes: set[str] = set()
        self._path = self.data_dir / "self_improve.json"
        self._load()

    # ── persistence ──────────────────────────────────────────────────────────
    def _load(self):
        try:
            if self._path.exists():
                d = json.loads(self._path.read_text())
                self.stats = d.get("stats", {})
                self.cmd_shapes = d.get("cmd_shapes", {})
                self._promoted_shapes = set(d.get("promoted_shapes", []))
        except Exception as e:
            log.warning("self-improve state load failed: %s", e)

    def _save(self):
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            self._path.write_text(json.dumps({
                "stats": self.stats,
                "cmd_shapes": self.cmd_shapes,
                "promoted_shapes": sorted(self._promoted_shapes),
                "updated": time.time(),
            }, indent=2))
        except Exception as e:
            log.warning("self-improve state save failed: %s", e)

    # ── observation ──────────────────────────────────────────────────────────
    def _stat(self, name: str) -> dict:
        return self.stats.setdefault(name, {
            "attempts": 0, "successes": 0, "failures": 0,
            "consec_failures": 0, "last_error": "", "last_ts": 0.0,
        })

    def record(self, name: str, args: dict, result: dict) -> dict | None:
        """Record one skill outcome. Returns an 'action' dict when the loop
        wants the caller to trigger something (heal / promote), else None."""
        if not self.enabled:
            return None
        ok = (result or {}).get("status") == "ok"
        s = self._stat(name)
        s["attempts"] += 1
        s["last_ts"] = time.time()
        if ok:
            s["successes"] += 1
            s["consec_failures"] = 0
        else:
            s["failures"] += 1
            s["consec_failures"] += 1
            s["last_error"] = str((result or {}).get("error", ""))[:300]

        action = None

        # SELF-HEAL: custom skill failing repeatedly → schedule a repair.
        if (not ok
                and name in getattr(self.skills, "custom_skills", {})
                and s["consec_failures"] >= self.heal_threshold
                and (time.time() - self._last_heal.get(name, 0)) > self.heal_cooldown
                and self.stats[name].get("heal_count", 0) < self.max_heals):
            action = {"type": "heal", "skill": name, "error": s["last_error"]}

        # SELF-LEARN: track recurring shell command shapes → capability gap.
        if ok and name == "run_command":
            cmd = (args or {}).get("command", "")
            if cmd:
                shape = _normalize_command(cmd)
                rec = self.cmd_shapes.setdefault(shape, {"count": 0, "example": cmd})
                rec["count"] += 1
                rec["example"] = cmd
                if (rec["count"] >= self.promote_threshold
                        and shape not in self._promoted_shapes):
                    action = {"type": "promote", "shape": shape,
                              "example": cmd, "count": rec["count"]}

        self._save()
        return action

    # ── self-heal ────────────────────────────────────────────────────────────
    async def heal(self, skill_name: str, error: str) -> dict:
        """Diagnose + rewrite a failing custom skill via the injected LLM."""
        skill = self.skills.custom_skills.get(skill_name)
        if not skill:
            return {"status": "error", "error": "unknown skill"}
        self._last_heal[skill_name] = time.time()
        if self.repair_fn is None:
            return {"status": "skipped", "reason": "no repair function configured"}

        try:
            new_impl = await self.repair_fn(skill, error)
        except Exception as e:
            log.warning("repair_fn failed for %s: %s", skill_name, e)
            new_impl = None

        if not new_impl or any(b in new_impl for b in _BLOCKED):
            await self._push({"type": "self_heal", "skill": skill_name,
                              "status": "failed", "error": error})
            return {"status": "error", "error": "no safe repair produced"}

        # Apply via the existing improve_skill path (persists + re-registers).
        res = await self.skills.execute("improve_skill", {
            "skill_name": skill_name,
            "feedback": f"[auto-heal] previous error: {error}",
            "new_implementation": new_impl,
        })
        st = self._stat(skill_name)
        st["heal_count"] = st.get("heal_count", 0) + 1
        st["consec_failures"] = 0  # give the repair a clean slate
        self._save()
        log.info("🩹 self-healed custom skill '%s' (heal #%d)", skill_name, st["heal_count"])
        if self.memory_db:
            try:
                self.memory_db.add_fact(
                    f"Auto-repaired skill '{skill_name}' after error: {error[:120]}",
                    category="self_improvement", source="auto")
            except Exception:
                pass
        await self._push({"type": "self_heal", "skill": skill_name,
                          "status": "healed", "heal_count": st["heal_count"]})
        return {"status": "ok", "skill": skill_name, "result": res}

    # ── self-learn: promote a recurring command into a named skill ────────────
    async def promote(self, shape: str, example: str, count: int) -> dict:
        """Turn a repeatedly-issued shell command into a persistent skill."""
        self._promoted_shapes.add(shape)
        self._save()
        suggestion = {
            "type": "self_learn",
            "shape": shape,
            "example": example,
            "count": count,
            "auto": self.auto_promote,
        }
        if self.memory_db:
            try:
                self.memory_db.add_fact(
                    f"Recurring command (x{count}): {example[:160]}",
                    category="capability_gap", source="auto")
            except Exception:
                pass

        if self.auto_promote:
            name = "auto_" + re.sub(r"[^a-z0-9]+", "_", example.strip().split()[0].lower())[:24]
            res = await self.skills.execute("create_skill", {
                "skill_name": name,
                "description": f"Auto-learned from {count} repeats of: {example[:120]}",
                "skill_type": "shell",
                "implementation": example,
            })
            suggestion["created"] = res.get("skill_name") if res.get("status") == "ok" else None
            log.info("🌱 self-learned skill '%s' from recurring command", suggestion.get("created"))
        else:
            log.info("🌱 capability gap: command repeated x%d — %s", count, example[:80])

        await self._push(suggestion)
        return suggestion

    # ── SYNAPSE tie-in ───────────────────────────────────────────────────────
    def success_rate(self, name: str, default: float = 0.9) -> float:
        s = self.stats.get(name)
        if not s or s["attempts"] == 0:
            return default
        # Laplace-smoothed success rate so a single failure isn't catastrophic.
        return (s["successes"] + 1.0) / (s["attempts"] + 2.0)

    async def _push(self, msg: dict):
        if self.broadcast:
            try:
                await self.broadcast(msg)
            except Exception:
                pass

    def get_status(self) -> dict:
        healed = sum(v.get("heal_count", 0) for v in self.stats.values())
        return {
            "enabled": self.enabled,
            "tracked_skills": len(self.stats),
            "total_heals": healed,
            "auto_promote": self.auto_promote,
            "recurring_shapes": len(self.cmd_shapes),
            "promoted": len(self._promoted_shapes),
            "flakiest": sorted(
                ({"skill": k, "success_rate": round(self.success_rate(k), 2),
                  "attempts": v["attempts"]} for k, v in self.stats.items() if v["attempts"] >= 2),
                key=lambda x: x["success_rate"])[:5],
        }
