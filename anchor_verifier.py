"""
AEVS - Anchor Verifier (Compatibility Layer)

Note: Anchor verification has been merged into Stage 1 (token_tagger.py)
This file is kept for backward compatibility.

Usage:
    # Recommended (use TaggingResult directly)
    from token_tagger import TaggingResult
    result = tagger.tag_text(text)
    verification = result.to_verification_result()
    
    # Compatible (use this module)
    from anchor_verifier import AnchorVerifier
    verifier = AnchorVerifier()
    verification = verifier.verify(tagging_result)
"""

# Import from token_tagger
from token_tagger import (
    Anchor,
    TaggingResult,
    AnchorVerificationResult,
    get_anchor_verification_statistics
)

from typing import List


class AnchorVerifier:
    """
    Simple anchor verifier (compatibility layer)
    
    Note: Actual verification logic is now in TaggingResult.to_verification_result()
    This class is kept for backward compatibility.
    """
    
    def __init__(self, 
                 llm_client = None,  # Kept for interface compatibility, not used
                 schema_manager = None,  # Kept for interface compatibility, not used
                 fix_missing: bool = False,  # Kept for interface compatibility, not used
                 verbose: bool = True):
        self.verbose = verbose
    
    def verify(self, tagging_result: TaggingResult) -> AnchorVerificationResult:
        """
        Directly call TaggingResult's conversion method
        """
        return tagging_result.to_verification_result()
    
    def verify_batch(self, tagging_results: List[TaggingResult],
                     show_progress: bool = True) -> List[AnchorVerificationResult]:
        """Batch verification (compatibility method)"""
        from tqdm import tqdm
        
        results = []
        iterator = tqdm(tagging_results, desc="Converting") if show_progress else tagging_results
        
        for tagging in iterator:
            result = self.verify(tagging)
            results.append(result)
        
        return results


# Export all symbols
__all__ = [
    'Anchor',
    'TaggingResult', 
    'AnchorVerificationResult',
    'AnchorVerifier',
    'get_anchor_verification_statistics'
]
