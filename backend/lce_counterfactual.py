"""
LCE Counterfactual Engine — Layers 3 & 4 (Counterfactual World Expansion + Selection)

Implements:
- Layer 3: Counterfactual World Expansion (Section 3.3.3)
  Massive parallel simulation of diverse environments that stress-test cognition.
  
- Layer 4: Coherence-Based Selection (Section 3.3.4)
  Population-based selection of latent configurations using Boltzmann distribution.
  Intelligence is selected, not trained.

- Selection Dynamics (Section 4.4, Eq. 12-13)
  P(select z^(i)) = exp(-L(z^(i))/τ) / Σ_j exp(-L(z^(j))/τ)

- Counterfactual Consistency Constraint (Section 4.5, Eq. 14-15)
  L_counterfactual = Var_{w∈W}[f_z(x; w)]

Reference: "Latent Cognitive Elicitation: A Coherence-Driven Paradigm for AI" (Tripathy, 2026)
"""

import copy
import logging
import math
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from lce_cognitive_state import CognitiveState, LatentCognitiveSubstrate
from lce_pressure_fields import CognitivePressureFields, CoherenceResult

log = logging.getLogger("aura.lce.counterfactual")


@dataclass
class CounterfactualWorld:
    """
    A simulated counterfactual world w_i ∈ W (Section 3.3.3).
    
    Each world applies different perturbations to test cognitive robustness:
    - No explicit goals or success criteria
    - Environments stress-test cognition
    - Act as interrogators, not teachers
    """
    world_id: str
    perturbation_type: str      # type of stress test
    perturbation_strength: float # intensity of perturbation
    description: str
    state_delta: Optional[np.ndarray] = None  # perturbation to apply

    def apply_to_state(self, state: CognitiveState) -> CognitiveState:
        """Create a counterfactual version of a cognitive state in this world."""
        cf_state = CognitiveState(dim=state.dim)
        cf_state.vector = state.vector.copy()
        cf_state.confidence = state.confidence.copy()
        cf_state.timestamp = state.timestamp
        cf_state.context_hash = f"{state.context_hash}_cf_{self.world_id}"

        if self.state_delta is not None:
            cf_state.vector += self.state_delta * self.perturbation_strength
            cf_state.vector = np.clip(cf_state.vector, -1.0, 1.0)

        return cf_state


class CounterfactualWorldFactory:
    """
    Generates diverse counterfactual worlds for cognitive stress-testing.
    Each world perturbs different aspects of the cognitive state.
    """

    @staticmethod
    def create_worlds(dim: int, n_worlds: int = 8) -> list[CounterfactualWorld]:
        """
        Generate M parallel counterfactual worlds (W = {w_1, ..., w_M}).
        """
        worlds = []

        # World 1: Emotional inversion — what if mood were opposite?
        delta = np.zeros(dim, dtype=np.float32)
        delta[28:36] = np.random.uniform(-0.5, 0.5, 8).astype(np.float32)  # emotion dims
        worlds.append(CounterfactualWorld(
            world_id="emotional_inversion",
            perturbation_type="emotional",
            perturbation_strength=0.6,
            description="World where emotional state is inverted",
            state_delta=delta,
        ))

        # World 2: Context shift — different conversational context
        delta = np.zeros(dim, dtype=np.float32)
        delta[36:48] = np.random.uniform(-0.4, 0.4, 12).astype(np.float32)  # context dims
        worlds.append(CounterfactualWorld(
            world_id="context_shift",
            perturbation_type="contextual",
            perturbation_strength=0.5,
            description="World with radically different context",
            state_delta=delta,
        ))

        # World 3: Identity challenge — pressure on identity dimensions
        delta = np.zeros(dim, dtype=np.float32)
        delta[16:28] = np.random.uniform(-0.3, 0.3, 12).astype(np.float32)  # identity dims
        worlds.append(CounterfactualWorld(
            world_id="identity_challenge",
            perturbation_type="identity",
            perturbation_strength=0.4,
            description="World that challenges core identity",
            state_delta=delta,
        ))

        # World 4: Causal disruption — broken action-outcome model
        delta = np.zeros(dim, dtype=np.float32)
        delta[48:56] = np.random.uniform(-0.5, 0.5, 8).astype(np.float32)  # causal dims
        worlds.append(CounterfactualWorld(
            world_id="causal_disruption",
            perturbation_type="causal",
            perturbation_strength=0.7,
            description="World where causal relationships are disrupted",
            state_delta=delta,
        ))

        # World 5: Global noise — random perturbation everywhere
        delta = np.random.normal(0, 0.15, dim).astype(np.float32)
        worlds.append(CounterfactualWorld(
            world_id="global_noise",
            perturbation_type="noise",
            perturbation_strength=0.3,
            description="World with uniform random perturbations",
            state_delta=delta,
        ))

        # World 6: Belief inversion — opposite beliefs
        delta = np.zeros(dim, dtype=np.float32)
        delta[0:16] = np.random.uniform(-0.5, 0.5, 16).astype(np.float32)  # belief dims
        worlds.append(CounterfactualWorld(
            world_id="belief_inversion",
            perturbation_type="epistemic",
            perturbation_strength=0.5,
            description="World where beliefs are challenged",
            state_delta=delta,
        ))

        # World 7: Meta-cognitive disruption
        delta = np.zeros(dim, dtype=np.float32)
        delta[56:64] = np.random.uniform(-0.4, 0.4, 8).astype(np.float32)  # meta dims
        worlds.append(CounterfactualWorld(
            world_id="meta_disruption",
            perturbation_type="meta",
            perturbation_strength=0.5,
            description="World where self-awareness is disrupted",
            state_delta=delta,
        ))

        # World 8: Adversarial — targeted worst-case perturbation
        # Perturb in direction of maximum loss gradient (if available)
        delta = np.random.normal(0, 0.2, dim).astype(np.float32)
        worlds.append(CounterfactualWorld(
            world_id="adversarial",
            perturbation_type="adversarial",
            perturbation_strength=0.5,
            description="Adversarial world designed to maximize incoherence",
            state_delta=delta,
        ))

        return worlds[:n_worlds]


@dataclass
class SelectionCandidate:
    """A candidate configuration in the selection population (Section 4.4)."""
    state: CognitiveState
    coherence_loss: float = float("inf")
    selection_probability: float = 0.0
    source: str = "base"  # base | mutated | crossover


class CoherenceBasedSelection:
    """
    Layer 4: Coherence-Based Selection (Section 3.3.4 + Section 4.4)
    
    Implements population-based selection dynamics:
    P(select z^(i)) = exp(-L_coherence(z^(i)) / τ) / Σ_j exp(-L_coherence(z^(j)) / τ)
    
    With annealing schedule: τ(t) = τ_0 / log(1 + t)   (Theorem 3)
    """

    def __init__(
        self,
        population_size: int = 8,
        initial_temperature: float = 1.0,
        mutation_rate: float = 0.1,
    ):
        self.population_size = population_size
        self.tau_0 = initial_temperature
        self.mutation_rate = mutation_rate
        self.generation = 0
        self.best_coherence_loss = float("inf")
        self.best_state: Optional[CognitiveState] = None

    def get_temperature(self) -> float:
        """Annealing schedule: τ(t) = τ_0 / log(1 + t) (Theorem 3)."""
        return self.tau_0 / math.log(2 + self.generation)  # +2 to avoid log(1)=0

    def generate_population(
        self,
        base_state: CognitiveState,
        substrate: LatentCognitiveSubstrate,
    ) -> list[SelectionCandidate]:
        """
        Generate a population of latent configurations Π = {z^(1), ..., z^(N)}.
        """
        population = []

        # Base state (current)
        population.append(SelectionCandidate(
            state=base_state,
            source="base",
        ))

        # Mutations of base state
        for i in range(self.population_size - 1):
            mutated = CognitiveState(dim=base_state.dim)
            mutated.vector = base_state.vector.copy()
            mutated.confidence = base_state.confidence.copy()
            mutated.timestamp = base_state.timestamp

            # Apply random mutation
            mutation = np.random.normal(0, self.mutation_rate, base_state.dim).astype(np.float32)

            # Protect identity dimensions (lower mutation rate)
            mutation[substrate.IDENTITY_DIMS] *= 0.1  # identity is sacred

            mutated.vector += mutation
            mutated.vector = np.clip(mutated.vector, -1.0, 1.0)

            population.append(SelectionCandidate(
                state=mutated,
                source="mutated",
            ))

        return population

    def select(
        self,
        population: list[SelectionCandidate],
        pressure_fields: CognitivePressureFields,
        substrate: LatentCognitiveSubstrate,
    ) -> CognitiveState:
        """
        Select the best configuration using Boltzmann selection (Eq. 12).
        
        P(select z^(i)) = exp(-L(z^(i))/τ) / Σ_j exp(-L(z^(j))/τ)
        """
        tau = self.get_temperature()

        # Evaluate coherence loss for each candidate
        original_state = substrate.current_state

        for candidate in population:
            # Temporarily set candidate as current state
            substrate.current_state = candidate.state
            result = pressure_fields.compute_coherence(substrate)
            candidate.coherence_loss = result.total_loss

        # Restore original state
        substrate.current_state = original_state

        # Compute Boltzmann selection probabilities (Eq. 12)
        losses = np.array([c.coherence_loss for c in population])

        # Numerical stability: subtract min loss
        shifted = -(losses - np.min(losses)) / max(tau, 1e-6)
        exp_vals = np.exp(np.clip(shifted, -50, 50))
        total = np.sum(exp_vals)

        if total < 1e-8:
            # Fallback: uniform selection
            probs = np.ones(len(population)) / len(population)
        else:
            probs = exp_vals / total

        # Assign probabilities
        for i, candidate in enumerate(population):
            candidate.selection_probability = float(probs[i])

        # Select the best (deterministic — could also sample for exploration)
        best_idx = np.argmax(probs)
        selected = population[best_idx]

        # Track progress
        if selected.coherence_loss < self.best_coherence_loss:
            self.best_coherence_loss = selected.coherence_loss
            self.best_state = selected.state

        self.generation += 1

        log.info(
            "Selection gen %d — τ=%.3f, best_loss=%.4f, selected=%s (p=%.3f)",
            self.generation, tau, selected.coherence_loss,
            selected.source, selected.selection_probability,
        )

        return selected.state


class CounterfactualEngine:
    """
    Unified Counterfactual Reasoning Engine (Layers 3 + 4).
    
    Combines counterfactual world expansion with coherence-based selection
    to elicit robust cognitive configurations.
    
    Key constraint (Eq. 14-15):
    L_counterfactual = Var_{w∈W}[f_z(x; w)]  — minimize variance across worlds
    ∀ w_i, w_j ∈ W: ||f_{z*}(x; w_i) - f_{z*}(x; w_j)|| < ε
    """

    def __init__(
        self,
        n_worlds: int = 6,
        population_size: int = 6,
        stability_epsilon: float = 0.5,
    ):
        self.n_worlds = n_worlds
        self.stability_epsilon = stability_epsilon  # ε in Corollary 1
        self.selection = CoherenceBasedSelection(population_size=population_size)
        self.worlds: list[CounterfactualWorld] = []
        self.counterfactual_loss_history: list[float] = []

    def initialize_worlds(self, dim: int):
        """Create the set of counterfactual worlds W = {w_1, ..., w_M}."""
        self.worlds = CounterfactualWorldFactory.create_worlds(dim, self.n_worlds)
        log.info("Initialized %d counterfactual worlds", len(self.worlds))

    def compute_counterfactual_stability(
        self,
        state: CognitiveState,
        substrate: LatentCognitiveSubstrate,
    ) -> dict:
        """
        Compute counterfactual consistency (Eq. 14 & Corollary 1).
        
        L_counterfactual = Var_{w∈W}[f_z(x; w)]
        Stability: ∀ w_i, w_j: ||f_{z*}(x; w_i) - f_{z*}(x; w_j)|| < ε
        """
        if not self.worlds:
            self.initialize_worlds(state.dim)

        # Generate counterfactual states across all worlds
        cf_states = [world.apply_to_state(state) for world in self.worlds]

        # Compute variance across worlds (Eq. 14)
        cf_vectors = np.array([s.vector for s in cf_states])
        variance = np.var(cf_vectors, axis=0).mean()

        # Check pairwise stability (Corollary 1)
        stable_pairs = 0
        total_pairs = 0
        max_deviation = 0.0

        for i in range(len(cf_states)):
            for j in range(i + 1, len(cf_states)):
                dist = np.linalg.norm(cf_states[i].vector - cf_states[j].vector)
                max_deviation = max(max_deviation, dist)
                if dist < self.stability_epsilon:
                    stable_pairs += 1
                total_pairs += 1

        stability_ratio = stable_pairs / max(total_pairs, 1)

        self.counterfactual_loss_history.append(float(variance))

        return {
            "counterfactual_loss": float(variance),
            "stability_ratio": stability_ratio,
            "max_deviation": float(max_deviation),
            "epsilon": self.stability_epsilon,
            "worlds_tested": len(self.worlds),
            "is_stable": stability_ratio > 0.7,
        }

    def run_selection_round(
        self,
        substrate: LatentCognitiveSubstrate,
        pressure_fields: CognitivePressureFields,
    ) -> dict:
        """
        Run one generation of coherence-based selection.
        
        1. Generate population from current state
        2. Evaluate each candidate across counterfactual worlds
        3. Select the most coherent configuration
        4. Update substrate with selected state
        """
        # Generate population
        population = self.selection.generate_population(
            substrate.current_state, substrate
        )

        # Evaluate counterfactual stability for each candidate
        for candidate in population:
            cf_result = self.compute_counterfactual_stability(
                candidate.state, substrate
            )
            # Add counterfactual loss to coherence loss
            candidate.coherence_loss += cf_result["counterfactual_loss"]

        # Select best configuration
        selected = self.selection.select(population, pressure_fields, substrate)

        # Update substrate with selected state
        if substrate.update_mode != "frozen":
            # Blend selected state with current (conservative update)
            blend_rate = 0.3  # don't jump too aggressively
            substrate.current_state.vector = (
                (1 - blend_rate) * substrate.current_state.vector
                + blend_rate * selected.vector
            )
            substrate.current_state.vector = np.clip(
                substrate.current_state.vector, -1.0, 1.0
            )

        return {
            "generation": self.selection.generation,
            "temperature": self.selection.get_temperature(),
            "best_loss": self.selection.best_coherence_loss,
            "population_size": len(population),
        }
