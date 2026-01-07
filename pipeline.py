"""
AEVS - Complete Pipeline
Orchestrates all three stages of knowledge graph extraction
"""
import json
import os
from typing import Dict, List, Optional
from dataclasses import dataclass
from tqdm import tqdm

from config import PathConfig, SchemaManager
from llm_utils import get_llm_client
from token_tagger import AnchorTagger, AnchorResult
from grounded_extractor import GroundedExtractor, ExtractionResult
from triplet_verifier import TripletVerifier, VerificationResult


@dataclass
class PipelineConfig:
    """Pipeline configuration"""
    use_schema: bool = True
    dedup_threshold: float = 0.9
    limit: Optional[int] = None
    save_intermediate: bool = True


class AEVSPipeline:
    """
    AEVS Pipeline: Anchor-Extraction-Verification-Supplement
    
    Stage 1: Anchor Discovery - Identify anchors with positions
    Stage 2: Grounded Extraction - Extract triplets grounded to anchors
    Stage 3: Restoration Verification - Verify and deduplicate triplets
    """
    
    def __init__(self, paths: PathConfig, config: PipelineConfig = None):
        self.paths = paths
        self.config = config or PipelineConfig()
        
        # Load schema if available
        self.schema_manager = None
        if self.config.use_schema and os.path.exists(paths.schema_file):
            self.schema_manager = SchemaManager(paths.schema_file)
        
        # Initialize components
        self.client = get_llm_client()
        self.tagger = AnchorTagger(self.client, self.schema_manager)
        self.extractor = GroundedExtractor(self.client, self.schema_manager)
        self.verifier = TripletVerifier(self.client, self.schema_manager, self.config.dedup_threshold)
    
    def load_texts(self) -> List[str]:
        """Load input texts"""
        texts = []
        with open(self.paths.input_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    texts.append(line)
        
        if self.config.limit:
            texts = texts[:self.config.limit]
        
        print(f"Loaded {len(texts)} texts from {self.paths.input_file}")
        return texts
    
    def save_json(self, data: List[Dict], filename: str):
        """Save results to JSON"""
        path = self.paths.get_output_path(filename)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"Saved: {path}")
        return path
    
    def save_eval_format(self, results: List[VerificationResult], filename: str = "predictions.txt"):
        """Save results in evaluation format"""
        path = self.paths.get_output_path(filename)
        with open(path, 'w', encoding='utf-8') as f:
            for r in results:
                triplets = [[t.subject, t.relation, t.object] for t in r.verified_triplets]
                f.write(json.dumps(triplets, ensure_ascii=False) + "\n")
        print(f"Saved evaluation format: {path}")
        return path
    
    def run(self) -> Dict:
        """Run the complete pipeline"""
        print("\n" + "=" * 60)
        print("AEVS Pipeline Starting")
        print("=" * 60)
        
        # Load texts
        texts = self.load_texts()
        
        # Stage 1: Anchor Discovery
        print("\n[Stage 1] Anchor Discovery")
        print("-" * 40)
        anchor_results = self.tagger.tag_batch(texts)
        
        if self.config.save_intermediate:
            self.save_json([r.to_dict() for r in anchor_results], "stage1_anchors.json")
        
        total_anchors = sum(len(r.anchors) for r in anchor_results)
        print(f"Found {total_anchors} anchors in {len(texts)} texts")
        
        # Stage 2: Grounded Extraction
        print("\n[Stage 2] Grounded Extraction")
        print("-" * 40)
        extraction_results = self.extractor.extract_batch(anchor_results)
        
        if self.config.save_intermediate:
            self.save_json([r.to_dict() for r in extraction_results], "stage2_extraction.json")
        
        total_triplets = sum(len(r.triplets) for r in extraction_results)
        print(f"Extracted {total_triplets} triplets")
        
        # Stage 3: Restoration Verification
        print("\n[Stage 3] Restoration Verification")
        print("-" * 40)
        verification_results = self.verifier.verify_batch(extraction_results)
        
        # Save final results
        self.save_json([r.to_dict() for r in verification_results], "stage3_verified.json")
        self.save_eval_format(verification_results)
        
        # Summary
        final_triplets = sum(len(r.verified_triplets) for r in verification_results)
        removed = sum(r.removed_count for r in verification_results)
        deduped = sum(r.dedup_count for r in verification_results)
        
        print("\n" + "=" * 60)
        print("Pipeline Complete")
        print("=" * 60)
        print(f"Input texts: {len(texts)}")
        print(f"Total anchors: {total_anchors}")
        print(f"Extracted triplets: {total_triplets}")
        print(f"Removed (hallucination): {removed}")
        print(f"Removed (duplicates): {deduped}")
        print(f"Final triplets: {final_triplets}")
        print(f"Output directory: {self.paths.output_dir}")
        print("=" * 60)
        
        return {
            "input_count": len(texts),
            "anchor_count": total_anchors,
            "extracted_count": total_triplets,
            "removed_count": removed,
            "dedup_count": deduped,
            "final_count": final_triplets
        }
