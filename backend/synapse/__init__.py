"""Vendored SYNAPSE core — Scale-Invariant Agent-Tool Protocol.

Source: https://github.com/Debsasish/SYNAPSE (src/synapse), MIT-licensed.
Only the numpy-only *resolution* core is vendored here (types, embedding,
ckg, resolver, receipts) — the planner/metaverbs/tokens modules (which pull
in tiktoken) are intentionally omitted, since Aura only needs the CKG +
hybrid resolver to pick a small, relevant activation set of skills per turn.

See backend/skill_resolver.py for the Aura bridge that builds a CKG from
Aura's tool/skill catalog and resolves it against each user query.
"""

from .types import (
    TrustLevel,
    EdgeType,
    CapabilityNode,
    TypeNode,
    ProviderNode,
    ConceptNode,
)
from .ckg import CKG
from .embedding import HashingEmbedder
from .resolver import Resolver, ResolverConfig, ActivationSet

__all__ = [
    "TrustLevel",
    "EdgeType",
    "CapabilityNode",
    "TypeNode",
    "ProviderNode",
    "ConceptNode",
    "CKG",
    "HashingEmbedder",
    "Resolver",
    "ResolverConfig",
    "ActivationSet",
]

__version__ = "1.0.0-aura-vendored"
