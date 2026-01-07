"""
AEVS - Stage 1: Anchor Discovery
Identifies anchors (entities, relations, attributes) with character-level positions
"""
import re
import time
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from tqdm import tqdm

from config import SchemaManager
from llm_utils import LLMClient, get_llm_client, extract_json


@dataclass
class Anchor:
    """Anchor with character-level position"""
    text: str
    anchor_type: str  # entity / relation / attribute
    char_start: int
    char_end: int
    schema_mapping: str = ""
    
    def to_dict(self) -> Dict:
        return {
            "text": self.text,
            "anchor_type": self.anchor_type,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "schema_mapping": self.schema_mapping
        }


@dataclass
class AnchorResult:
    """Result of anchor discovery"""
    original_text: str
    anchors: List[Anchor] = field(default_factory=list)
    entity_anchors: List[Anchor] = field(default_factory=list)
    relation_anchors: List[Anchor] = field(default_factory=list)
    attribute_anchors: List[Anchor] = field(default_factory=list)
    success: bool = True
    error: Optional[str] = None
    
    def to_dict(self) -> Dict:
        return {
            "original_text": self.original_text,
            "anchors": [a.to_dict() for a in self.anchors],
            "entity_anchors": [a.to_dict() for a in self.entity_anchors],
            "relation_anchors": [a.to_dict() for a in self.relation_anchors],
            "attribute_anchors": [a.to_dict() for a in self.attribute_anchors],
            "success": self.success,
            "error": self.error
        }


def get_anchor_prompt(text: str, schema_prompt: str = "") -> str:
    schema_section = f"\n[Schema Relations]\n{schema_prompt}\n" if schema_prompt else ""
    return f"""Identify all anchors (meaningful spans) in the text.

[Text]
{text}
{schema_section}
=== Anchor Types ===
- ENTITY: Named entities (people, places, organizations, etc.)
- RELATION: Relation phrases (verbs/prepositions expressing relationships)
- ATTRIBUTE: Attribute values (dates, numbers, titles, etc.)

=== Rules ===
1. For RELATION anchors, map to schema relation if possible (use schema_mapping field)
2. Provide precise character positions (char_start, char_end)

=== Output (JSON) ===
{{
    "anchors": [
        {{"text": "Albert Einstein", "type": "entity", "char_start": 0, "char_end": 15}},
        {{"text": "was born in", "type": "relation", "char_start": 16, "char_end": 27, "schema_mapping": "birthPlace"}},
        {{"text": "1879", "type": "attribute", "char_start": 35, "char_end": 39}}
    ]
}}"""


class AnchorTagger:
    """Stage 1: Anchor Discovery"""
    
    def __init__(self, llm_client: LLMClient = None, schema_manager: SchemaManager = None):
        self.client = llm_client or get_llm_client()
        self.schema_manager = schema_manager
    
    def _validate_position(self, anchor: Anchor, text: str) -> Anchor:
        if 0 <= anchor.char_start < anchor.char_end <= len(text):
            if text[anchor.char_start:anchor.char_end] == anchor.text:
                return anchor
        idx = text.find(anchor.text)
        if idx >= 0:
            anchor.char_start = idx
            anchor.char_end = idx + len(anchor.text)
        return anchor
    
    def tag_text(self, text: str) -> AnchorResult:
        if not text or not text.strip():
            return AnchorResult(original_text=text, success=False, error="Empty text")
        
        schema_prompt = self.schema_manager.get_schema_prompt() if self.schema_manager else ""
        prompt = get_anchor_prompt(text, schema_prompt)
        
        try:
            resp = self.client.chat_with_retry([{"role": "user", "content": prompt}])
            data = extract_json(resp)
            
            anchors, entities, relations, attributes = [], [], [], []
            
            for item in data.get("anchors", []):
                anchor_type = str(item.get("type", "entity")).lower()
                if anchor_type not in ["entity", "relation", "attribute"]:
                    anchor_type = "entity"
                
                anchor = Anchor(
                    text=str(item.get("text", "")),
                    anchor_type=anchor_type,
                    char_start=int(item.get("char_start", -1)),
                    char_end=int(item.get("char_end", -1)),
                    schema_mapping=str(item.get("schema_mapping", ""))
                )
                anchor = self._validate_position(anchor, text)
                
                if anchor.schema_mapping and self.schema_manager:
                    normalized = self.schema_manager.normalize_relation(anchor.schema_mapping)
                    if normalized:
                        anchor.schema_mapping = normalized
                
                anchors.append(anchor)
                if anchor_type == "entity":
                    entities.append(anchor)
                elif anchor_type == "relation":
                    relations.append(anchor)
                else:
                    attributes.append(anchor)
            
            return AnchorResult(
                original_text=text,
                anchors=anchors,
                entity_anchors=entities,
                relation_anchors=relations,
                attribute_anchors=attributes
            )
        except Exception as e:
            return AnchorResult(original_text=text, success=False, error=str(e))
    
    def tag_batch(self, texts: List[str], show_progress: bool = True) -> List[AnchorResult]:
        results = []
        iterator = tqdm(texts, desc="Anchor Discovery") if show_progress else texts
        for text in iterator:
            results.append(self.tag_text(text))
            time.sleep(0.2)
        return results
