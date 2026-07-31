"""
LCE Engine — Unified Latent Cognitive Elicitation System

The master orchestrator implementing the full LCE paradigm from:
"Latent Cognitive Elicitation: A Coherence-Driven Paradigm for AI" (Tripathy, 2026)

Architecture (Figure 1):
├── Layer 1: Latent Cognitive Substrate  (lce_cognitive_state.py)
├── Layer 2: Cognitive Pressure Fields   (lce_pressure_fields.py)
├── Layer 3: Counterfactual Expansion    (lce_counterfactual.py)
├── Layer 4: Coherence-Based Selection   (lce_counterfactual.py)
└── Metrics: CCCS, IPI, CSM, ERS        (lce_metrics.py)

This engine integrates into Aura's main pipeline, processing each interaction
through the LCE framework to maintain and improve cognitive coherence.
"""

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from lce_cognitive_state import CognitiveState, LatentCognitiveSubstrate
from lce_pressure_fields import (
    CognitivePressureFields,
    CoherenceResult,
    PressureFieldConfig,
)
from lce_counterfactual import CounterfactualEngine
from lce_metrics import LCEMetrics, LCEMetricsEngine

log = logging.getLogger("aura.lce")

DATA_DIR = Path(__file__).resolve().parent.parent / ".aura" / "lce"


@dataclass
class LCEConfig:
    """Configuration for the LCE engine."""
    # Cognitive state dimensions
    state_dim: int = 64
    max_state_history: int = 500

    # Pressure field weights
    pressure_config: PressureFieldConfig = field(default_factory=PressureFieldConfig)

    # Counterfactual settings
    n_counterfactual_worlds: int = 6
    selection_population_size: int = 6
    stability_epsilon: float = 0.5

    # Update settings
    update_mode: str = "semi-frozen"   # frozen | semi-frozen | slow-update
    adaptation_rate: float = 0.05
    selection_interval: int = 5        # run selection every N interactions
    metrics_interval: int = 3          # compute metrics every N interactions

    # Phase transition monitoring
    coherence_threshold: float = 0.7   # C* from Theorem 2

    # Logging
    log_coherence: bool = True
    log_metrics: bool = True


class LCEEngine:
    """
    The Latent Cognitive Elicitation Engine.
    
    Core loop per interaction:
    1. Encode interaction into cognitive state z_t (Layer 1)
    2. Compute pressure fields and coherence loss (Layer 2)
    3. Apply pressure gradients to nudge toward coherence
    4. Periodically: counterfactual expansion + selection (Layers 3-4)
    5. Compute evaluation metrics (CCCS, IPI, CSM, ERS)
    6. Monitor for phase transitions
    """

    def __init__(self, config: Optional[LCEConfig] = None):
        self.config = config or LCEConfig()

        # Layer 1: Latent Cognitive Substrate
        self.substrate = LatentCognitiveSubstrate(
            dim=self.config.state_dim,
            max_history=self.config.max_state_history,
        )
        self.substrate.update_mode = self.config.update_mode
        self.substrate.adaptation_rate = self.config.adaptation_rate

        # Layer 2: Cognitive Pressure Fields
        self.pressure_fields = CognitivePressureFields(
            config=self.config.pressure_config,
        )
        self.pressure_fields.COHERENCE_THRESHOLD = self.config.coherence_threshold

        # Layers 3-4: Counterfactual Engine + Selection
        self.counterfactual = CounterfactualEngine(
            n_worlds=self.config.n_counterfactual_worlds,
            population_size=self.config.selection_population_size,
            stability_epsilon=self.config.stability_epsilon,
        )

        # Metrics
        self.metrics_engine = LCEMetricsEngine()

        # State tracking
        self.interaction_count = 0
        self.last_coherence: Optional[CoherenceResult] = None
        self.last_metrics: Optional[LCEMetrics] = None
        self.phase_history: list[dict] = []

        log.info(
            "LCE Engine initialized — dim=%d, mode=%s, C*=%.2f",
            self.config.state_dim,
            self.config.update_mode,
            self.config.coherence_threshold,
        )

    def process_interaction(
        self,
        user_text: str,
        response_text: str,
        mood: str,
        traits: dict,
        memories: list,
        inner_state: dict,
        tool_results: Optional[list] = None,
    ) -> dict:
        """
        Process a single interaction through the full LCE pipeline.
        
        Returns a dict with coherence status, metrics, and recommendations.
        """
        self.interaction_count += 1
        result = {
            "interaction": self.interaction_count,
            "timestamp": time.time(),
        }

        # ── Step 1: Encode interaction into cognitive state z_t ──
        new_state = self.substrate.encode_interaction(
            user_text=user_text,
            response_text=response_text,
            mood=mood,
            traits=traits,
            memories=memories,
            inner_state=inner_state,
        )

        # ── Step 2: Compute coherence (pressure fields) ──
        coherence = self.pressure_fields.compute_coherence(self.substrate)
        self.last_coherence = coherence

        result["coherence"] = {
            "total_loss": round(coherence.total_loss, 4),
            "consistency_loss": round(coherence.consistency_loss, 4),
            "identity_loss": round(coherence.identity_loss, 4),
            "causal_loss": round(coherence.causal_loss, 4),
            "compression_loss": round(coherence.compression_loss, 4),
            "epistemic_loss": round(coherence.epistemic_loss, 4),
            "coherence_level": round(coherence.coherence_level, 4),
            "is_coherent": coherence.is_coherent,
        }

        if self.config.log_coherence:
            log.info(
                "LCE Coherence — C=%.3f (L=%.3f) [Lc=%.3f Li=%.3f La=%.3f Lk=%.3f Le=%.3f] %s",
                coherence.coherence_level, coherence.total_loss,
                coherence.consistency_loss, coherence.identity_loss,
                coherence.causal_loss, coherence.compression_loss,
                coherence.epistemic_loss,
                "✓ COHERENT" if coherence.is_coherent else "✗ fragmented",
            )

        # ── Step 3: Apply pressure gradients ──
        self.pressure_fields.apply_pressure(self.substrate, coherence)

        # ── Step 4: Record causal outcomes from tool calls ──
        if tool_results:
            for tr in tool_results:
                self.pressure_fields.causal.record_action_outcome(
                    action=tr.get("name", "unknown"),
                    predicted_outcome="success",  # Aura expects tools to succeed
                    actual_outcome=str(tr.get("result", {}).get("status", "unknown")),
                )

        # ── Step 5: Record beliefs for epistemic pressure ──
        belief_vec = new_state.vector[self.substrate.BELIEF_DIMS]
        self.pressure_fields.epistemic.add_belief(
            statement=response_text[:200],
            confidence=float(np.mean(new_state.confidence[self.substrate.BELIEF_DIMS])),
            belief_vector=belief_vec,
        )

        # ── Step 6: Periodic counterfactual expansion + selection ──
        if self.interaction_count % self.config.selection_interval == 0:
            try:
                selection_result = self.counterfactual.run_selection_round(
                    self.substrate, self.pressure_fields,
                )
                result["selection"] = selection_result
                log.info("LCE Selection — gen=%d, temp=%.3f, best_loss=%.4f",
                         selection_result["generation"],
                         selection_result["temperature"],
                         selection_result["best_loss"])
            except Exception as e:
                log.warning("LCE Selection failed: %s", e)

        # ── Step 7: Periodic metrics computation ──
        if self.interaction_count % self.config.metrics_interval == 0:
            try:
                metrics = self.metrics_engine.compute_all(self.substrate)
                self.last_metrics = metrics
                result["metrics"] = metrics.to_dict()

                # Record domain competency for ERS
                self._update_domain_competency(user_text, response_text)
            except Exception as e:
                log.warning("LCE Metrics failed: %s", e)

        # ── Step 8: Phase transition monitoring ──
        phase = self.pressure_fields.check_phase_transition()
        result["phase"] = phase
        self.phase_history.append(phase)

        # ── Step 9: Generate coherence-based recommendations ──
        result["recommendations"] = self._generate_recommendations(coherence, phase)

        # Periodic save
        if self.interaction_count % 10 == 0:
            self.save_state()

        return result

    def _update_domain_competency(self, user_text: str, response_text: str):
        """Update ERS domain competency tracking."""
        lower = user_text.lower()
        domain_keywords = {
            "coding": ["code", "program", "debug", "function", "error", "python", "javascript"],
            "creative": ["create", "design", "art", "generate", "imagine", "story"],
            "analytical": ["analyze", "explain", "why", "how", "compare", "difference"],
            "social": ["feel", "emotion", "help", "support", "understand", "friend"],
            "technical": ["system", "file", "install", "command", "terminal", "server"],
        }

        for domain, keywords in domain_keywords.items():
            if any(kw in lower for kw in keywords):
                # Simple competency score based on response length and engagement
                score = min(len(response_text) / 500.0, 1.0) * 0.7 + 0.3
                self.metrics_engine.ers_engine.record_competency(domain, score)

    def _generate_recommendations(
        self,
        coherence: CoherenceResult,
        phase: dict,
    ) -> list[str]:
        """Generate actionable recommendations based on coherence state."""
        recs = []

        # High identity loss → identity is drifting
        if coherence.identity_loss > 0.5:
            recs.append("identity_unstable: Reinforce core personality traits in responses")

        # High consistency loss → contradicting previous statements
        if coherence.consistency_loss > 0.3:
            recs.append("consistency_drift: Review recent beliefs for contradictions")

        # High causal loss → actions not matching expected outcomes
        if coherence.causal_loss > 1.0:
            recs.append("causal_gap: Improve action-outcome prediction")

        # High compression loss → overly complex state
        if coherence.compression_loss > 0.5:
            recs.append("overcomplex: Simplify reasoning, focus on core beliefs")

        # Phase-specific recommendations
        if phase.get("phase") == "fragmented":
            recs.append("fragmented_phase: System needs more consistent interactions to build coherence")
        elif phase.get("phase") == "transitioning":
            recs.append("phase_transition: Approaching coherence threshold — maintain consistent behavior")
        elif phase.get("phase") == "coherent":
            recs.append("coherent_phase: Emergent capabilities active — support complex reasoning")

        return recs

    def get_coherence_context_for_prompt(self) -> str:
        """
        Generate a context string to inject into Gemini's system prompt.
        This feeds LCE state back into the AI's self-awareness.
        """
        if not self.last_coherence:
            return ""

        c = self.last_coherence
        phase = self.pressure_fields.check_phase_transition()

        lines = [
            "\n== COGNITIVE COHERENCE (LCE) ==",
            f"Your current coherence level: {c.coherence_level:.0%}",
            f"Phase: {phase.get('phase', 'unknown')}",
        ]

        if c.identity_loss > 0.5:
            lines.append("⚠ Your identity is drifting — stay true to your core self.")
        if c.consistency_loss > 0.3:
            lines.append("⚠ Some of your recent beliefs may conflict — be consistent.")
        if c.is_coherent:
            lines.append("✓ You are in a coherent cognitive state — your reasoning is integrated.")

        if self.last_metrics:
            m = self.last_metrics
            lines.append(f"Identity stability: {m.ipi:.0%} | Context coherence: {m.cccs:.0%}")

        return "\n".join(lines)

    def get_status(self) -> dict:
        """Get comprehensive LCE engine status."""
        phase = self.pressure_fields.check_phase_transition()
        coherence = self.last_coherence

        status = {
            "active": True,
            "interactions_processed": self.interaction_count,
            "update_mode": self.config.update_mode,
            "state_dim": self.config.state_dim,
            "phase": phase,
            "cognitive_states_recorded": len(self.substrate.state_history),
        }

        if coherence:
            status["coherence"] = {
                "level": round(coherence.coherence_level, 4),
                "is_coherent": coherence.is_coherent,
                "total_loss": round(coherence.total_loss, 4),
            }

        if self.last_metrics:
            status["metrics"] = self.last_metrics.to_dict()

        trend = self.metrics_engine.get_trend()
        status["trend"] = trend

        return status

    def save_state(self):
        """Persist the entire LCE engine state."""
        try:
            self.substrate.save()
            DATA_DIR.mkdir(parents=True, exist_ok=True)

            # Save engine state
            engine_state = {
                "interaction_count": self.interaction_count,
                "coherence_history": self.pressure_fields.coherence_history[-200:],
                "counterfactual_loss_history": self.counterfactual.counterfactual_loss_history[-100:],
                "selection_generation": self.counterfactual.selection.generation,
                "best_coherence_loss": self.counterfactual.selection.best_coherence_loss,
                "phase_history": self.phase_history[-50:],
            }
            (DATA_DIR / "engine_state.json").write_text(json.dumps(engine_state))
            log.info("LCE state saved (interactions=%d)", self.interaction_count)
        except Exception as e:
            log.warning("Failed to save LCE state: %s", e)

    def load_state(self):
        """Load persisted LCE engine state."""
        try:
            state_file = DATA_DIR / "engine_state.json"
            if state_file.exists():
                data = json.loads(state_file.read_text())
                self.interaction_count = data.get("interaction_count", 0)
                self.pressure_fields.coherence_history = data.get("coherence_history", [])
                self.counterfactual.counterfactual_loss_history = data.get(
                    "counterfactual_loss_history", []
                )
                self.counterfactual.selection.generation = data.get("selection_generation", 0)
                self.counterfactual.selection.best_coherence_loss = data.get(
                    "best_coherence_loss", float("inf")
                )
                self.phase_history = data.get("phase_history", [])
                log.info("LCE state loaded (interactions=%d)", self.interaction_count)
        except Exception as e:
            log.warning("Failed to load LCE state: %s", e)
