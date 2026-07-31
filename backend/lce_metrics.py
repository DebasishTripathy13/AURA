"""
LCE Evaluation Metrics — Novel Coherence Metrics (Section 5)

Implements the four novel evaluation metrics from the LCE paper:
1. Cross-Context Coherence Score (CCCS) — Eq. 16
2. Identity Persistence Index (IPI) — Eq. 17
3. Counterfactual Stability Measure (CSM) — Eq. 18
4. Emergent Reasoning Score (ERS) — Section 5.4

These metrics replace traditional benchmarks for coherence-driven systems,
measuring properties that matter for integrated cognition.

Reference: "Latent Cognitive Elicitation: A Coherence-Driven Paradigm for AI" (Tripathy, 2026)
"""

import logging
import math
import time
from dataclasses import dataclass, field

import numpy as np

from lce_cognitive_state import CognitiveState, LatentCognitiveSubstrate

log = logging.getLogger("aura.lce.metrics")


@dataclass
class LCEMetrics:
    """Container for all LCE evaluation metrics."""
    cccs: float = 0.0          # Cross-Context Coherence Score
    ipi: float = 0.0           # Identity Persistence Index
    csm: float = 0.0           # Counterfactual Stability Measure
    ers: float = 0.0           # Emergent Reasoning Score
    timestamp: float = 0.0
    details: dict = field(default_factory=dict)

    @property
    def composite_score(self) -> float:
        """Weighted composite of all metrics."""
        return 0.3 * self.cccs + 0.3 * self.ipi + 0.2 * self.csm + 0.2 * self.ers

    def to_dict(self) -> dict:
        return {
            "cccs": round(self.cccs, 4),
            "ipi": round(self.ipi, 4),
            "csm": round(self.csm, 4),
            "ers": round(self.ers, 4),
            "composite": round(self.composite_score, 4),
            "timestamp": self.timestamp,
            "details": self.details,
        }


class CrossContextCoherenceScore:
    """
    CCCS — Cross-Context Coherence Score (Section 5.1, Eq. 16)
    
    Measures representational stability across contexts:
    CCCS = 1 - Var(f(x)|context) / Var(f(x))
    
    Values: 0 (fully context-dependent) to 1 (fully context-independent)
    """

    def compute(self, substrate: LatentCognitiveSubstrate) -> float:
        states = substrate.get_recent_states(n=30)
        if len(states) < 5:
            return 0.5  # insufficient data

        # Collect all belief vectors
        vectors = np.array([s.vector[substrate.BELIEF_DIMS] for s in states])

        # Total variance: Var(f(x))
        total_var = np.var(vectors, axis=0).mean()
        if total_var < 1e-8:
            return 1.0  # no variance = perfectly consistent

        # Context-conditioned variance: group by context hash and compute within-group variance
        context_groups: dict[str, list] = {}
        for s in states:
            key = s.context_hash[:4] if s.context_hash else "unknown"
            context_groups.setdefault(key, []).append(s.vector[substrate.BELIEF_DIMS])

        # Compute within-context variance
        within_vars = []
        for group_vectors in context_groups.values():
            if len(group_vectors) >= 2:
                gv = np.array(group_vectors)
                within_vars.append(np.var(gv, axis=0).mean())

        if not within_vars:
            return 0.5

        conditional_var = np.mean(within_vars)

        # CCCS = 1 - Var(f(x)|context) / Var(f(x))
        cccs = 1.0 - (conditional_var / total_var)
        return float(np.clip(cccs, 0.0, 1.0))


class IdentityPersistenceIndex:
    """
    IPI — Identity Persistence Index (Section 5.2, Eq. 17)
    
    Measures temporal self-consistency using cosine similarity:
    IPI = (1/(T-1)) Σ_{t=1}^{T-1} (z_t^T · z_{t+1}) / (||z_t|| · ||z_{t+1}||)
    """

    def compute(self, substrate: LatentCognitiveSubstrate) -> float:
        states = substrate.get_recent_states(n=30)
        if len(states) < 2:
            return 1.0  # only one state = perfect persistence by default

        # Compute cosine similarities between consecutive identity vectors (Eq. 17)
        similarities = []
        for i in range(len(states) - 1):
            z_t = states[i].vector[substrate.IDENTITY_DIMS]
            z_t1 = states[i + 1].vector[substrate.IDENTITY_DIMS]

            norm_t = np.linalg.norm(z_t)
            norm_t1 = np.linalg.norm(z_t1)

            if norm_t < 1e-8 or norm_t1 < 1e-8:
                continue

            cos_sim = float(np.dot(z_t, z_t1) / (norm_t * norm_t1))
            similarities.append(cos_sim)

        if not similarities:
            return 0.5

        # IPI = average cosine similarity
        ipi = float(np.mean(similarities))
        return max(0.0, min(1.0, ipi))


class CounterfactualStabilityMeasure:
    """
    CSM — Counterfactual Stability Measure (Section 5.3, Eq. 18)
    
    Measures robustness to perturbations:
    CSM = E_{δ~D}[𝟙[||f(x+δ) - f(x)|| < ε]]
    
    Where D is a perturbation distribution.
    """

    def __init__(self, epsilon: float = 0.3, n_perturbations: int = 20):
        self.epsilon = epsilon
        self.n_perturbations = n_perturbations

    def compute(self, substrate: LatentCognitiveSubstrate) -> float:
        current = substrate.current_state
        if np.linalg.norm(current.vector) < 1e-8:
            return 0.5  # no meaningful state yet

        stable_count = 0

        for _ in range(self.n_perturbations):
            # Sample perturbation δ ~ D (Gaussian perturbation)
            delta = np.random.normal(0, 0.1, size=current.vector.shape).astype(np.float32)

            # Perturbed state
            perturbed_vector = current.vector + delta

            # Check stability: ||f(x+δ) - f(x)|| < ε
            # Focus on belief and identity dimensions (core cognitive content)
            core_dims = list(range(substrate.BELIEF_DIMS.start, substrate.BELIEF_DIMS.stop)) + \
                        list(range(substrate.IDENTITY_DIMS.start, substrate.IDENTITY_DIMS.stop))

            diff = np.linalg.norm(perturbed_vector[core_dims] - current.vector[core_dims])

            if diff < self.epsilon:
                stable_count += 1

        # CSM = fraction of perturbations that maintain stability
        csm = stable_count / self.n_perturbations
        return float(csm)


class EmergentReasoningScore:
    """
    ERS — Emergent Reasoning Score (Section 5.4)
    
    Measures novel reasoning capabilities not explicitly present in
    individual components. Detected through:
    - Cross-domain transfer (using knowledge from one domain in another)
    - Novel pattern combination (combining separate beliefs into new insights)
    - Coherence under novel contexts (maintaining consistency in unseen situations)
    """

    def __init__(self):
        self.domain_competencies: dict[str, float] = {}  # domain → competency score
        self.transfer_events: list[dict] = []  # cross-domain reasoning events

    def record_competency(self, domain: str, score: float):
        """Record competency in a specific domain."""
        current = self.domain_competencies.get(domain, 0.0)
        self.domain_competencies[domain] = 0.7 * current + 0.3 * score

    def record_transfer(self, source_domain: str, target_domain: str, success: float):
        """Record a cross-domain reasoning transfer event."""
        self.transfer_events.append({
            "source": source_domain,
            "target": target_domain,
            "success": success,
            "time": time.time(),
        })
        if len(self.transfer_events) > 100:
            self.transfer_events = self.transfer_events[-100:]

    def compute(self, substrate: LatentCognitiveSubstrate) -> float:
        states = substrate.get_recent_states(n=30)
        if len(states) < 5:
            return 0.0

        scores = []

        # 1. Cross-domain transfer score
        if self.transfer_events:
            recent_transfers = self.transfer_events[-20:]
            transfer_score = np.mean([t["success"] for t in recent_transfers])
            scores.append(float(transfer_score))

        # 2. Novel pattern combination — detect belief dimensions that are
        #    simultaneously active across different topic areas
        belief_vectors = np.array([s.vector[substrate.BELIEF_DIMS] for s in states])
        # Count dimensions that are active (>0.3) simultaneously
        active_mask = belief_vectors > 0.3
        # Co-activation matrix
        if len(belief_vectors) >= 3:
            co_activation = np.dot(active_mask.T.astype(float), active_mask.astype(float))
            n_dims = co_activation.shape[0]
            # Fraction of dimension pairs that co-activate (off-diagonal)
            if n_dims > 1:
                off_diag = co_activation[np.triu_indices(n_dims, k=1)]
                max_coactivation = len(states)
                combination_score = float(np.mean(off_diag / max(max_coactivation, 1)))
                scores.append(min(combination_score * 2, 1.0))

        # 3. Coherence under novelty — variance of coherence in most recent states
        #    vs older states (lower variance = more robust emergence)
        if len(states) >= 10:
            recent_identity = [s.vector[substrate.IDENTITY_DIMS] for s in states[-5:]]
            older_identity = [s.vector[substrate.IDENTITY_DIMS] for s in states[:5]]
            recent_var = np.var(recent_identity, axis=0).mean()
            older_var = np.var(older_identity, axis=0).mean()
            # Lower recent variance relative to older = emergent stability
            if older_var > 1e-8:
                stability_ratio = 1.0 - min(recent_var / older_var, 1.0)
                scores.append(float(stability_ratio))

        if not scores:
            return 0.0

        return float(np.mean(scores))


class LCEMetricsEngine:
    """
    Unified metrics computation engine.
    Computes all four LCE metrics on demand or periodically.
    """

    def __init__(self):
        self.cccs_engine = CrossContextCoherenceScore()
        self.ipi_engine = IdentityPersistenceIndex()
        self.csm_engine = CounterfactualStabilityMeasure()
        self.ers_engine = EmergentReasoningScore()
        self.metrics_history: list[LCEMetrics] = []
        self.max_history = 200

    def compute_all(self, substrate: LatentCognitiveSubstrate) -> LCEMetrics:
        """Compute all four LCE evaluation metrics."""
        metrics = LCEMetrics(
            cccs=self.cccs_engine.compute(substrate),
            ipi=self.ipi_engine.compute(substrate),
            csm=self.csm_engine.compute(substrate),
            ers=self.ers_engine.compute(substrate),
            timestamp=time.time(),
        )

        self.metrics_history.append(metrics)
        if len(self.metrics_history) > self.max_history:
            self.metrics_history = self.metrics_history[-self.max_history:]

        log.info(
            "LCE Metrics — CCCS: %.3f | IPI: %.3f | CSM: %.3f | ERS: %.3f | Composite: %.3f",
            metrics.cccs, metrics.ipi, metrics.csm, metrics.ers, metrics.composite_score,
        )

        return metrics

    def get_trend(self, window: int = 20) -> dict:
        """Get metric trends over recent window."""
        if len(self.metrics_history) < 2:
            return {"trend": "insufficient_data"}

        recent = self.metrics_history[-window:]
        first_half = recent[:len(recent)//2]
        second_half = recent[len(recent)//2:]

        def avg_composite(ms):
            return np.mean([m.composite_score for m in ms])

        improvement = avg_composite(second_half) - avg_composite(first_half)

        return {
            "trend": "improving" if improvement > 0.01 else "declining" if improvement < -0.01 else "stable",
            "improvement": float(improvement),
            "current_composite": float(recent[-1].composite_score),
            "measurements": len(self.metrics_history),
        }
