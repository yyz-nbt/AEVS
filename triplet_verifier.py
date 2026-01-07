"""
AEVS - Stage 3: Restoration Verification
Verify triplets through restoration matching and semantic deduplication
"""
import time
from typing import Dict, List, Optional, Set, Tuple
from dataclasses import dataclass, field
from tqdm import tqdm

from config import SchemaManager
from llm_utils import LLMClient, get_llm_client, extract_json
from grounded_extractor import GroundedTriplet, ExtractionResult


@dataclass
class VerifiedTriplet:
    """Verified triplet with restoration info"""
    subject: str
    relation: str
    object: str
    subject_restored: bool = False
    relation_restored: bool = False
    object_restored: bool = False
    restoration_score: float = 0.0
    is_valid: bool = True
    
    def to_dict(self) -> Dict:
        return {
            "subject": self.subject,
            "relation": self.relation,
            "object": self.object,
            "restoration_score": round(self.restoration_score, 2),
            "is_valid": self.is_valid
        }
    
    def to_tuple(self) -> Tuple[str, str, str]:
        return (self.subject, self.relation, self.object)


@dataclass
class VerificationResult:
    """Result of verification stage"""
    original_text: str
    verified_triplets: List[VerifiedTriplet] = field(default_factory=list)
    removed_count: int = 0
    dedup_count: int = 0
    success: bool = True
    error: Optional[str] = None
    
    def to_dict(self) -> Dict:
        return {
            "original_text": self.original_text,
            "triplets": [t.to_dict() for t in self.verified_triplets],
            "triplet_count": len(self.verified_triplets),
            "removed_count": self.removed_count,
            "dedup_count": self.dedup_count,
            "success": self.success
        }


class TripletRestorer:
    """Restore triplet elements to source anchors"""
    
    def __init__(self, schema_manager: SchemaManager = None):
        self.schema_manager = schema_manager
    
    def restore(self, triplet: GroundedTriplet, anchors: List[Dict], text: str) -> VerifiedTriplet:
        result = VerifiedTriplet(
            subject=triplet.subject,
            relation=triplet.relation,
            object=triplet.object
        )
        
        anchor_texts = {a.get("text", "").lower() for a in anchors}
        text_lower = text.lower()
        
        # Restore subject
        if triplet.subject.lower() in anchor_texts or triplet.subject.lower() in text_lower:
            result.subject_restored = True
        
        # Restore relation (check schema)
        if self.schema_manager:
            if self.schema_manager.normalize_relation(triplet.relation):
                result.relation_restored = True
        if triplet.relation.lower() in text_lower:
            result.relation_restored = True
        
        # Restore object
        if triplet.object.lower() in anchor_texts or triplet.object.lower() in text_lower:
            result.object_restored = True
        
        restored = sum([result.subject_restored, result.relation_restored, result.object_restored])
        result.restoration_score = restored / 3
        result.is_valid = (restored >= 2)  # At least 2/3 elements restored
        
        return result


class SemanticDeduplicator:
    """Remove duplicate triplets using semantic similarity"""
    
    def __init__(self, threshold: float = 0.9):
        self.threshold = threshold
        self.model = None
        self._load_model()
    
    def _load_model(self):
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer('all-MiniLM-L6-v2')
        except ImportError:
            self.model = None
    
    def _triplet_to_str(self, t: VerifiedTriplet) -> str:
        return f"{t.subject} {t.relation} {t.object}"
    
    def deduplicate(self, triplets: List[VerifiedTriplet]) -> Tuple[List[VerifiedTriplet], int]:
        if not triplets:
            return [], 0
        
        # Exact deduplication first
        seen = set()
        unique = []
        for t in triplets:
            key = (t.subject.lower(), t.relation.lower(), t.object.lower())
            if key not in seen:
                seen.add(key)
                unique.append(t)
        
        exact_removed = len(triplets) - len(unique)
        
        # Semantic deduplication if model available
        if self.model and len(unique) > 1:
            import numpy as np
            texts = [self._triplet_to_str(t) for t in unique]
            embeddings = self.model.encode(texts)
            
            keep_indices = []
            for i, emb in enumerate(embeddings):
                is_dup = False
                for j in keep_indices:
                    sim = np.dot(emb, embeddings[j]) / (np.linalg.norm(emb) * np.linalg.norm(embeddings[j]))
                    if sim >= self.threshold:
                        is_dup = True
                        break
                if not is_dup:
                    keep_indices.append(i)
            
            semantic_removed = len(unique) - len(keep_indices)
            unique = [unique[i] for i in keep_indices]
            return unique, exact_removed + semantic_removed
        
        return unique, exact_removed


class TripletVerifier:
    """Stage 3: Restoration Verification"""
    
    def __init__(self, llm_client: LLMClient = None, schema_manager: SchemaManager = None,
                 dedup_threshold: float = 0.9):
        self.client = llm_client or get_llm_client()
        self.schema_manager = schema_manager
        self.restorer = TripletRestorer(schema_manager)
        self.deduplicator = SemanticDeduplicator(dedup_threshold)
    
    def verify(self, extraction_result: ExtractionResult) -> VerificationResult:
        text = extraction_result.original_text
        result = VerificationResult(original_text=text)
        
        if not extraction_result.triplets:
            return result
        
        anchors = [a.to_dict() for a in extraction_result.anchor_result.anchors]
        
        # Step 1: Restoration verification
        verified = []
        removed = 0
        for triplet in extraction_result.triplets:
            v = self.restorer.restore(triplet, anchors, text)
            if v.is_valid:
                verified.append(v)
            else:
                removed += 1
        
        # Step 2: Deduplication
        deduplicated, dedup_count = self.deduplicator.deduplicate(verified)
        
        result.verified_triplets = deduplicated
        result.removed_count = removed
        result.dedup_count = dedup_count
        result.success = True
        
        return result
    
    def verify_batch(self, extraction_results: List[ExtractionResult], 
                     show_progress: bool = True) -> List[VerificationResult]:
        results = []
        iterator = tqdm(extraction_results, desc="Verification") if show_progress else extraction_results
        for er in iterator:
            results.append(self.verify(er))
        return results
