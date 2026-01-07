"""
AEVS: Anchor-Extraction-Verification-Supplement Framework
A hallucination mitigation framework for LLM-based knowledge graph extraction
"""

__version__ = "1.0.0"

from .config import PathConfig, SchemaManager, ModelConfig
from .token_tagger import AnchorTagger, Anchor, AnchorResult
from .grounded_extractor import GroundedExtractor, GroundedTriplet, ExtractionResult
from .triplet_verifier import TripletVerifier, VerifiedTriplet, VerificationResult
from .pipeline import AEVSPipeline, PipelineConfig

__all__ = [
    "PathConfig", "SchemaManager", "ModelConfig",
    "AnchorTagger", "Anchor", "AnchorResult",
    "GroundedExtractor", "GroundedTriplet", "ExtractionResult",
    "TripletVerifier", "VerifiedTriplet", "VerificationResult",
    "AEVSPipeline", "PipelineConfig"
]
