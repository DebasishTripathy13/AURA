"""
LCE Pressure Fields — Cognitive Pressure Fields (Layer 2)

Implements Section 3.3.2 and Section 4.1 from the LCE paper:
- Five cognitive pressure fields: Consistency, Identity, Causal, Epistemic, Compression
- Coherence objective function L_coherence (Eq. 1)
- Individual loss components (Eqs. 2-8)
- Gradient computations for each pressure field

These pressure fields act on Aura's cognitive state to drive it toward coherence,
replacing pure reward optimization with internal consistency enforcement.

Reference: "Latent Cognitive Elicitation: A Coherence-Driven Paradigm for AI" (Tripathy, 2026)
"""

import logging
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from lce_cognitive_state import CognitiveState, LatentCognitiveSubstrate

log = logging.getLogger("aura.lce.pressure")


@dataclass
class PressureFieldConfig:
    """Hyperparameters for cognitive pressure fields (λ weights from Eq. 1)."""
    lambda_consistency: float = 1.0    # λ_C — cross-context consistency weight
    lambda_identity: float = 2.0       # λ_I — identity persistence weight (highest — core to LCE)
    lambda_causal: float = 0.8         # λ_A — causal closure weight
    lambda_compression: float = 0.5    # λ_K — compression/simplicity weight
    lambda_epistemic: float = 0.7      # λ_E — epistemic coherence weight


@dataclass
class PressureFieldResult:
    """Result of computing a single pressure field."""
    name: str
    loss: float
    gradient: Optional[np.ndarray] = None
    details: dict = field(default_factory=dict)


@dataclass
class CoherenceResult:
    """Full coherence computation result (Eq. 1)."""
    total_loss: float
    consistency_loss: float
    identity_loss: float
    causal_loss: float
    compression_loss: float
    epistemic_loss: float
    gradients: dict = field(default_factory=dict)
    is_coherent: bool = False
    coherence_level: float = 0.0  # C value for phase transition check


class ConsistencyPressure:
    """
    P_C: Consistency Pressure Field (Section 4.1.1)
    
    Minimizes logical contradictions — ensures similar inputs produce
    similar latent representations.
    
    L_C = Σ_{i,j} ||f(x_i) - f(x_j)||² · sim(x_i, x_j)   (Eq. 2)
    ∇_{z_i} L_C = 2 Σ_{j≠i} (z_i - z_j) · sim(x_i, x_j)   (Eq. 3)
    """

    def compute(
        self,
        current: CognitiveState,
        history: list[CognitiveState],
        substrate: LatentCognitiveSubstrate,
    ) -> PressureFieldResult:
        if len(history) < 2:
            return PressureFieldResult(name="consistency", loss=0.0, details={"pairs": 0})

        total_loss = 0.0
        gradient = np.zeros_like(current.vector)
        pair_count = 0

        # Compare current state with recent history
        for other in history[-20:]:
            # Context similarity (sim function) — based on context hash proximity
            sim = self._compute_similarity(current, other, substrate)
            if sim < 0.1:
                continue

            # L2 distance between belief dimensions
            belief_current = current.vector[substrate.BELIEF_DIMS]
            belief_other = other.vector[substrate.BELIEF_DIMS]
            diff = belief_current - belief_other
            dist_sq = float(np.sum(diff ** 2))

            # Loss: penalize high distance when similarity is high (Eq. 2)
            pair_loss = dist_sq * sim
            total_loss += pair_loss

            # Gradient (Eq. 3)
            gradient[substrate.BELIEF_DIMS] += 2.0 * diff * sim
            pair_count += 1

        if pair_count > 0:
            total_loss /= pair_count
            gradient /= pair_count

        return PressureFieldResult(
            name="consistency",
            loss=total_loss,
            gradient=gradient,
            details={"pairs_compared": pair_count},
        )

    def _compute_similarity(
        self,
        a: CognitiveState,
        b: CognitiveState,
        substrate: LatentCognitiveSubstrate,
    ) -> float:
        """Compute semantic similarity sim(x_i, x_j) between two states."""
        # Use context vectors for similarity
        ctx_a = a.vector[substrate.CONTEXT_DIMS]
        ctx_b = b.vector[substrate.CONTEXT_DIMS]
        norm_a = np.linalg.norm(ctx_a)
        norm_b = np.linalg.norm(ctx_b)
        if norm_a < 1e-8 or norm_b < 1e-8:
            return 0.0
        cos_sim = float(np.dot(ctx_a, ctx_b) / (norm_a * norm_b))
        return max(0.0, cos_sim)  # clip negative similarities


class IdentityPressure:
    """
    P_I: Identity Pressure Field (Section 4.1.2)
    
    Maintains stable self-representation over time.
    Uses KL divergence between consecutive states.
    
    L_I = E_t[D_KL(q(z_t) || q(z_{t-1}))]   (Eq. 4)
    
    For simplified (diagonal Gaussian) case:
    D_KL ≈ 0.5 * (||μ_t - μ_{t-1}||² / σ² + Σ(σ_t²/σ_{t-1}² - 1 - log(σ_t²/σ_{t-1}²)))
    """

    def compute(
        self,
        current: CognitiveState,
        history: list[CognitiveState],
        substrate: LatentCognitiveSubstrate,
    ) -> PressureFieldResult:
        if not history:
            return PressureFieldResult(name="identity", loss=0.0)

        previous = history[-1]

        # Identity sub-vectors
        id_current = current.vector[substrate.IDENTITY_DIMS]
        id_previous = previous.vector[substrate.IDENTITY_DIMS]

        # Confidence as proxy for variance (σ²)
        conf_current = current.confidence[substrate.IDENTITY_DIMS]
        conf_previous = previous.confidence[substrate.IDENTITY_DIMS]

        # Simplified KL divergence (Eq. 5 — diagonal Gaussian approximation)
        # σ = 1 - confidence (low confidence = high variance)
        var_current = np.clip(1.0 - conf_current, 0.01, 1.0) ** 2
        var_previous = np.clip(1.0 - conf_previous, 0.01, 1.0) ** 2

        # Mean difference term
        mean_diff = (id_current - id_previous) ** 2 / var_previous

        # Variance ratio terms
        var_ratio = var_current / var_previous
        log_var_ratio = np.log(var_ratio + 1e-8)

        # KL divergence (Eq. 5)
        kl = 0.5 * np.sum(mean_diff + var_ratio - 1.0 - log_var_ratio)
        kl = float(kl)

        # Gradient: push identity back toward previous state
        gradient = np.zeros_like(current.vector)
        gradient[substrate.IDENTITY_DIMS] = (id_current - id_previous) / var_previous

        # Also check long-term identity drift (average over last N states)
        long_term_drift = 0.0
        if len(history) >= 5:
            identity_vectors = [s.vector[substrate.IDENTITY_DIMS] for s in history[-10:]]
            mean_identity = np.mean(identity_vectors, axis=0)
            long_term_drift = float(np.linalg.norm(id_current - mean_identity))

        return PressureFieldResult(
            name="identity",
            loss=kl,
            gradient=gradient,
            details={
                "kl_divergence": kl,
                "long_term_drift": long_term_drift,
                "max_dimension_drift": float(np.max(np.abs(id_current - id_previous))),
            },
        )


class CausalPressure:
    """
    P_A: Causal Closure Pressure (Section 4.1.3)
    
    Actions must probabilistically explain outcomes.
    L_A = -E_{s,a,o}[log P(o|a,s; z)]   (Eq. 6)
    
    In practice: tracks whether Aura's causal model (predicted outcomes
    from actions) matches observed outcomes.
    """

    def __init__(self):
        self.action_outcome_log: list[dict] = []  # recent action-outcome pairs
        self.max_log = 50

    def record_action_outcome(self, action: str, predicted_outcome: str, actual_outcome: str):
        """Record an action-outcome pair for causal loss computation."""
        self.action_outcome_log.append({
            "action": action,
            "predicted": predicted_outcome,
            "actual": actual_outcome,
            "match": self._outcome_match(predicted_outcome, actual_outcome),
        })
        if len(self.action_outcome_log) > self.max_log:
            self.action_outcome_log = self.action_outcome_log[-self.max_log:]

    def _outcome_match(self, predicted: str, actual: str) -> float:
        """Simple outcome match score (0-1)."""
        if not predicted or not actual:
            return 0.5  # uncertain
        p_lower = predicted.lower()
        a_lower = actual.lower()
        # Check for key outcome indicators
        success_words = ["ok", "done", "success", "completed", "created"]
        fail_words = ["error", "fail", "unable", "crash", "timeout"]

        p_success = any(w in p_lower for w in success_words)
        a_success = any(w in a_lower for w in success_words)
        p_fail = any(w in p_lower for w in fail_words)
        a_fail = any(w in a_lower for w in fail_words)

        if (p_success and a_success) or (p_fail and a_fail):
            return 1.0
        elif (p_success and a_fail) or (p_fail and a_success):
            return 0.0
        return 0.5

    def compute(
        self,
        current: CognitiveState,
        history: list[CognitiveState],
        substrate: LatentCognitiveSubstrate,
    ) -> PressureFieldResult:
        if not self.action_outcome_log:
            return PressureFieldResult(name="causal", loss=0.0, details={"records": 0})

        # Negative log-likelihood of actual outcomes given causal model (Eq. 6)
        total_nll = 0.0
        for record in self.action_outcome_log[-10:]:
            match = record["match"]
            # -log P(o|a,s;z) — higher loss when match is low
            nll = -math.log(max(match, 0.01))
            total_nll += nll

        avg_loss = total_nll / len(self.action_outcome_log[-10:])

        # Gradient: push causal dimensions toward better prediction
        gradient = np.zeros_like(current.vector)
        avg_match = np.mean([r["match"] for r in self.action_outcome_log[-10:]])
        # If causal model is poor, apply pressure to causal dimensions
        gradient[substrate.CAUSAL_DIMS] = (1.0 - avg_match) * 0.1

        return PressureFieldResult(
            name="causal",
            loss=avg_loss,
            gradient=gradient,
            details={
                "records": len(self.action_outcome_log),
                "avg_match": float(avg_match),
                "recent_accuracy": float(avg_match),
            },
        )


class CompressionPressure:
    """
    P_K: Compression Pressure (Section 4.1.4)
    
    Prefer simpler, more efficient representations.
    L_K = H(z) - β · I(z; x)   (Eq. 7)
    
    In practice: penalize high entropy in cognitive state while maintaining
    mutual information with input.
    """

    def __init__(self, beta: float = 0.5):
        self.beta = beta  # complexity-relevance tradeoff

    def compute(
        self,
        current: CognitiveState,
        history: list[CognitiveState],
        substrate: LatentCognitiveSubstrate,
    ) -> PressureFieldResult:
        z = current.vector

        # Approximate entropy H(z) via variance of state dimensions
        # Higher variance = higher entropy = more complex representation
        state_entropy = float(np.var(z)) * len(z)

        # Approximate mutual information I(z; x) via active dimensions
        # Dimensions near zero carry less information about input
        active_dims = float(np.sum(np.abs(z) > 0.1))
        total_dims = float(len(z))
        sparsity = 1.0 - (active_dims / total_dims)

        # Information content estimate (non-zero dimensions that vary meaningfully)
        mutual_info_estimate = active_dims / total_dims

        # L_K = H(z) - β · I(z; x)
        loss = state_entropy - self.beta * mutual_info_estimate

        # Gradient: push toward sparser representation (lower entropy)
        gradient = np.zeros_like(z)
        mean_z = np.mean(z)
        gradient[:] = 2.0 * (z - mean_z) / len(z)  # push toward mean (reduce variance)
        # But preserve informative dimensions
        informative_mask = np.abs(z) > 0.3
        gradient[informative_mask] *= 0.1  # reduce pressure on informative dims

        return PressureFieldResult(
            name="compression",
            loss=max(loss, 0.0),
            gradient=gradient,
            details={
                "entropy": state_entropy,
                "mutual_info_estimate": mutual_info_estimate,
                "sparsity": sparsity,
                "active_dimensions": int(active_dims),
            },
        )


class EpistemicPressure:
    """
    P_E: Epistemic Coherence Pressure (Section 4.1.5)
    
    Beliefs must form a logically consistent system.
    L_E = Σ_{(p,q)∈B} 𝟙[contradicts(p,q)] · conf(p) · conf(q)   (Eq. 8)
    """

    def __init__(self):
        self.belief_store: list[dict] = []  # {statement, vector, confidence, time}
        self.max_beliefs = 100

    def add_belief(self, statement: str, confidence: float, belief_vector: np.ndarray):
        """Register a belief in the epistemic store."""
        self.belief_store.append({
            "statement": statement,
            "vector": belief_vector.copy() if belief_vector is not None else np.zeros(16),
            "confidence": confidence,
        })
        if len(self.belief_store) > self.max_beliefs:
            self.belief_store = self.belief_store[-self.max_beliefs:]

    def compute(
        self,
        current: CognitiveState,
        history: list[CognitiveState],
        substrate: LatentCognitiveSubstrate,
    ) -> PressureFieldResult:
        if len(self.belief_store) < 2:
            return PressureFieldResult(name="epistemic", loss=0.0, details={"contradictions": 0})

        total_loss = 0.0
        contradiction_count = 0

        # Check belief pairs for contradictions (Eq. 8)
        recent_beliefs = self.belief_store[-20:]
        for i in range(len(recent_beliefs)):
            for j in range(i + 1, len(recent_beliefs)):
                p = recent_beliefs[i]
                q = recent_beliefs[j]

                # Detect contradiction via anti-correlation in belief vectors
                is_contradiction = self._check_contradiction(p, q)
                if is_contradiction:
                    # Loss = 𝟙[contradicts] · conf(p) · conf(q)
                    pair_loss = p["confidence"] * q["confidence"]
                    total_loss += pair_loss
                    contradiction_count += 1

        return PressureFieldResult(
            name="epistemic",
            loss=total_loss,
            details={
                "contradictions": contradiction_count,
                "total_beliefs": len(self.belief_store),
                "avg_confidence": float(np.mean([b["confidence"] for b in self.belief_store])),
            },
        )

    def _check_contradiction(self, p: dict, q: dict) -> bool:
        """Check if two beliefs contradict each other."""
        v_p = np.array(p["vector"], dtype=np.float32)
        v_q = np.array(q["vector"], dtype=np.float32)

        norm_p = np.linalg.norm(v_p)
        norm_q = np.linalg.norm(v_q)
        if norm_p < 1e-8 or norm_q < 1e-8:
            return False

        # Anti-correlation indicates potential contradiction
        cos_sim = float(np.dot(v_p, v_q) / (norm_p * norm_q))

        # Strong anti-correlation with high confidence = contradiction
        if cos_sim < -0.5 and p["confidence"] > 0.6 and q["confidence"] > 0.6:
            return True

        return False


class CognitivePressureFields:
    """
    Unified Cognitive Pressure Field System (Section 3.3.2 + Section 4.1)
    
    Computes the full coherence objective:
    L_coherence = λ_C·L_C + λ_I·L_I + λ_A·L_A + λ_K·L_K + λ_E·L_E   (Eq. 1)
    
    And applies pressure gradients to drive cognitive state toward coherence.
    """

    # Phase transition threshold C* (Section 4.3, Theorem 2)
    COHERENCE_THRESHOLD = 0.7  # C* — above this, emergent properties appear

    def __init__(self, config: Optional[PressureFieldConfig] = None):
        self.config = config or PressureFieldConfig()
        self.consistency = ConsistencyPressure()
        self.identity = IdentityPressure()
        self.causal = CausalPressure()
        self.compression = CompressionPressure()
        self.epistemic = EpistemicPressure()
        self.coherence_history: list[float] = []  # track C over time

    def compute_coherence(
        self,
        substrate: LatentCognitiveSubstrate,
    ) -> CoherenceResult:
        """
        Compute the full coherence objective L_coherence (Eq. 1).
        Returns losses, gradients, and coherence level.
        """
        current = substrate.current_state
        history = list(substrate.state_history)

        # Compute each pressure field
        c_result = self.consistency.compute(current, history, substrate)
        i_result = self.identity.compute(current, history, substrate)
        a_result = self.causal.compute(current, history, substrate)
        k_result = self.compression.compute(current, history, substrate)
        e_result = self.epistemic.compute(current, history, substrate)

        # Total coherence loss (Eq. 1)
        total_loss = (
            self.config.lambda_consistency * c_result.loss
            + self.config.lambda_identity * i_result.loss
            + self.config.lambda_causal * a_result.loss
            + self.config.lambda_compression * k_result.loss
            + self.config.lambda_epistemic * e_result.loss
        )

        # Coherence level C = 1 / (1 + L_coherence)  
        # Maps loss to [0, 1] — higher is more coherent
        coherence_level = 1.0 / (1.0 + total_loss)
        self.coherence_history.append(coherence_level)

        # Phase transition check (Theorem 2)
        is_coherent = coherence_level > self.COHERENCE_THRESHOLD

        # Aggregate gradients
        gradients = {}
        for result in [c_result, i_result, a_result, k_result, e_result]:
            if result.gradient is not None:
                gradients[result.name] = result.gradient

        return CoherenceResult(
            total_loss=total_loss,
            consistency_loss=c_result.loss,
            identity_loss=i_result.loss,
            causal_loss=a_result.loss,
            compression_loss=k_result.loss,
            epistemic_loss=e_result.loss,
            gradients=gradients,
            is_coherent=is_coherent,
            coherence_level=coherence_level,
        )

    def apply_pressure(
        self,
        substrate: LatentCognitiveSubstrate,
        coherence_result: CoherenceResult,
    ):
        """
        Apply pressure gradients to update cognitive state.
        
        This implements the "elicitation" — nudging the cognitive state
        toward greater coherence using the computed pressure fields.
        """
        if substrate.update_mode == "frozen":
            return  # no updates in frozen mode

        state = substrate.current_state
        rate = substrate.adaptation_rate

        for name, grad in coherence_result.gradients.items():
            # Reduce gradient magnitude for stability
            grad_norm = np.linalg.norm(grad)
            if grad_norm > 1.0:
                grad = grad / grad_norm  # gradient clipping

            # Apply negative gradient (minimize loss)
            state.vector -= rate * grad

        # Clamp to valid range
        state.vector = np.clip(state.vector, -1.0, 1.0)

    def check_phase_transition(self) -> dict:
        """
        Check for cognitive phase transition (Theorem 2, Eq. 10-11).
        
        Φ(C) = lim_{N→∞} (1/N) Σ 𝟙[coherent(z_i)]
        Near critical point: Φ(C) ~ |C - C*|^γ
        """
        if len(self.coherence_history) < 10:
            return {"phase": "insufficient_data", "order_parameter": 0.0}

        recent = self.coherence_history[-50:]

        # Order parameter Φ(C) — fraction of coherent states (Eq. 10)
        coherent_fraction = sum(1 for c in recent if c > self.COHERENCE_THRESHOLD) / len(recent)

        # Average coherence level
        avg_coherence = np.mean(recent)

        # Determine phase
        if coherent_fraction > 0.8:
            phase = "coherent"          # Above C* — emergent capabilities
        elif coherent_fraction > 0.3:
            phase = "transitioning"     # Near C* — phase transition zone
        else:
            phase = "fragmented"        # Below C* — task-specific, no emergence

        # Estimate critical exponent γ from coherence trajectory
        if len(self.coherence_history) >= 20:
            early = self.coherence_history[:len(self.coherence_history)//2]
            late = self.coherence_history[len(self.coherence_history)//2:]
            improvement_rate = np.mean(late) - np.mean(early)
        else:
            improvement_rate = 0.0

        return {
            "phase": phase,
            "order_parameter": coherent_fraction,  # Φ(C)
            "avg_coherence": float(avg_coherence),
            "current_coherence": recent[-1] if recent else 0.0,
            "threshold": self.COHERENCE_THRESHOLD,  # C*
            "improvement_rate": float(improvement_rate),
            "total_measurements": len(self.coherence_history),
        }
