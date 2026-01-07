"""
AEVS - Stage 2: Grounded Extraction
Extract triplets grounded to source text positions
"""
import time
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from tqdm import tqdm

from config import SchemaManager
from llm_utils import LLMClient, get_llm_client, extract_json
from token_tagger import Anchor, AnchorResult


@dataclass
class GroundingInfo:
    """Grounding info for a triplet element"""
    text: str
    anchor_text: str = ""
    char_start: int = -1
    char_end: int = -1
    is_grounded: bool = False
    
    def to_dict(self) -> Dict:
        return {
            "text": self.text,
            "anchor_text": self.anchor_text,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "is_grounded": self.is_grounded
        }


@dataclass
class GroundedTriplet:
    """Triplet with grounding information"""
    subject: str
    relation: str
    object: str
    subject_grounding: GroundingInfo = None
    relation_grounding: GroundingInfo = None
    object_grounding: GroundingInfo = None
    confidence: float = 0.8
    grounding_score: float = 0.0
    is_fully_grounded: bool = False
    anchors_used: List[str] = field(default_factory=list)
    
    def __post_init__(self):
        if self.subject_grounding is None:
            self.subject_grounding = GroundingInfo(text=self.subject)
        if self.relation_grounding is None:
            self.relation_grounding = GroundingInfo(text=self.relation)
        if self.object_grounding is None:
            self.object_grounding = GroundingInfo(text=self.object)
        
        grounded = sum([
            self.subject_grounding.is_grounded,
            self.relation_grounding.is_grounded,
            self.object_grounding.is_grounded
        ])
        self.grounding_score = grounded / 3
        self.is_fully_grounded = (grounded == 3)
    
    def to_dict(self) -> Dict:
        return {
            "subject": self.subject,
            "relation": self.relation,
            "object": self.object,
            "subject_grounding": self.subject_grounding.to_dict() if self.subject_grounding else None,
            "relation_grounding": self.relation_grounding.to_dict() if self.relation_grounding else None,
            "object_grounding": self.object_grounding.to_dict() if self.object_grounding else None,
            "grounding_score": round(self.grounding_score, 2),
            "is_fully_grounded": self.is_fully_grounded
        }


@dataclass
class ExtractionResult:
    """Result of grounded extraction"""
    original_text: str
    anchor_result: AnchorResult
    triplets: List[GroundedTriplet] = field(default_factory=list)
    success: bool = True
    error: Optional[str] = None
    
    def to_dict(self) -> Dict:
        return {
            "original_text": self.original_text,
            "triplets": [t.to_dict() for t in self.triplets],
            "triplet_count": len(self.triplets),
            "success": self.success,
            "error": self.error
        }


def get_extraction_prompt(text: str, entity_anchors: List[Dict], relation_anchors: List[Dict],
                          attribute_anchors: List[Dict], schema_prompt: str = "") -> str:
    entity_lines = [f"  - '{a['text']}' @{a['char_start']}-{a['char_end']}" for a in entity_anchors]
    relation_lines = [f"  - '{a['text']}' -> {a.get('schema_mapping', 'N/A')} @{a['char_start']}-{a['char_end']}" for a in relation_anchors]
    attribute_lines = [f"  - '{a['text']}' @{a['char_start']}-{a['char_end']}" for a in attribute_anchors]
    
    return f"""Extract knowledge triplets using the identified anchors.

[Text]
{text}

[Anchors]
Entities: {chr(10).join(entity_lines) if entity_lines else "(none)"}
Relations: {chr(10).join(relation_lines) if relation_lines else "(none)"}
Attributes: {chr(10).join(attribute_lines) if attribute_lines else "(none)"}

{f"[Schema]{chr(10)}{schema_prompt}" if schema_prompt else ""}

=== Rules ===
1. Subject/Object must match ENTITY or ATTRIBUTE anchors
2. Relation should use schema_mapping from RELATION anchors
3. Include grounding info (anchor_text, char_start, char_end) for each element

=== Output (JSON) ===
{{
    "triplets": [
        {{
            "subject": "Albert Einstein",
            "relation": "birthPlace",
            "object": "Ulm",
            "subject_grounding": {{"anchor_text": "Albert Einstein", "char_start": 0, "char_end": 15}},
            "relation_grounding": {{"anchor_text": "born in", "char_start": 20, "char_end": 27}},
            "object_grounding": {{"anchor_text": "Ulm", "char_start": 28, "char_end": 31}}
        }}
    ]
}}"""


class GroundedExtractor:
    """Stage 2: Grounded Extraction"""
    
    def __init__(self, llm_client: LLMClient = None, schema_manager: SchemaManager = None):
        self.client = llm_client or get_llm_client()
        self.schema_manager = schema_manager
    
    def _ground_element(self, element: str, grounding_data: Dict, anchors: List[Anchor], text: str) -> GroundingInfo:
        info = GroundingInfo(text=element)
        element_lower = element.lower().strip()
        
        # Match with anchors
        for anchor in anchors:
            anchor_lower = anchor.text.lower()
            if anchor_lower == element_lower or element_lower in anchor_lower or anchor_lower in element_lower:
                info.anchor_text = anchor.text
                info.char_start = anchor.char_start
                info.char_end = anchor.char_end
                info.is_grounded = True
                return info
        
        # Use provided grounding data
        char_start = grounding_data.get("char_start", -1)
        char_end = grounding_data.get("char_end", -1)
        if 0 <= char_start < char_end <= len(text):
            span = text[char_start:char_end]
            if span.lower() in element_lower or element_lower in span.lower():
                info.anchor_text = grounding_data.get("anchor_text", span)
                info.char_start = char_start
                info.char_end = char_end
                info.is_grounded = True
                return info
        
        # Search in text
        idx = text.lower().find(element_lower)
        if idx >= 0:
            info.anchor_text = text[idx:idx+len(element)]
            info.char_start = idx
            info.char_end = idx + len(element)
            info.is_grounded = True
        
        return info
    
    def extract(self, anchor_result: AnchorResult) -> ExtractionResult:
        text = anchor_result.original_text
        result = ExtractionResult(original_text=text, anchor_result=anchor_result)
        
        entity_data = [a.to_dict() for a in anchor_result.entity_anchors]
        relation_data = [a.to_dict() for a in anchor_result.relation_anchors]
        attribute_data = [a.to_dict() for a in anchor_result.attribute_anchors]
        
        schema_prompt = self.schema_manager.get_schema_prompt() if self.schema_manager else ""
        prompt = get_extraction_prompt(text, entity_data, relation_data, attribute_data, schema_prompt)
        
        try:
            resp = self.client.chat_with_retry([{"role": "user", "content": prompt}], max_tokens=3000)
            data = extract_json(resp)
            
            for item in data.get("triplets", []):
                subject = str(item.get("subject", "")).strip()
                relation = str(item.get("relation", "")).strip()
                obj = str(item.get("object", "")).strip()
                
                if not subject or not obj:
                    continue
                
                # Normalize relation
                if self.schema_manager:
                    normalized = self.schema_manager.normalize_relation(relation)
                    if normalized:
                        relation = normalized
                
                # Ground elements
                subj_g = self._ground_element(subject, item.get("subject_grounding", {}),
                                               anchor_result.entity_anchors, text)
                rel_g = self._ground_element(relation, item.get("relation_grounding", {}),
                                              anchor_result.relation_anchors, text)
                obj_g = self._ground_element(obj, item.get("object_grounding", {}),
                                              anchor_result.entity_anchors + anchor_result.attribute_anchors, text)
                
                triplet = GroundedTriplet(
                    subject=subject, relation=relation, object=obj,
                    subject_grounding=subj_g, relation_grounding=rel_g, object_grounding=obj_g,
                    confidence=item.get("confidence", 0.8)
                )
                
                for g in [subj_g, rel_g, obj_g]:
                    if g.is_grounded:
                        triplet.anchors_used.append(g.anchor_text)
                
                result.triplets.append(triplet)
            
            result.success = True
        except Exception as e:
            result.success = False
            result.error = str(e)
        
        return result
    
    def extract_batch(self, anchor_results: List[AnchorResult], show_progress: bool = True) -> List[ExtractionResult]:
        results = []
        iterator = tqdm(anchor_results, desc="Grounded Extraction") if show_progress else anchor_results
        for ar in iterator:
            results.append(self.extract(ar))
        return results
