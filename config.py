"""
AEVS - Configuration Module
"""
import os
import csv
from dataclasses import dataclass, field
from typing import Optional, List, Dict
from datetime import datetime


# ================== API Configuration ==================
# Set via environment variables:
#   export OPENAI_API_KEY="your-api-key"
#   export OPENAI_BASE_URL="https://api.openai.com"
#   export OPENAI_MODEL="gpt-4o-mini"
API_KEY = os.getenv("OPENAI_API_KEY", "")
BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com")
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


@dataclass
class PathConfig:
    """Path configuration"""
    input_file: str = "datasets/input.txt"
    schema_file: str = "schemas/schema.csv"
    output_dir: str = "outputs"
    experiment_name: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now().strftime("%Y%m%d_%H%M%S"))
    
    def __post_init__(self):
        parts = [self.output_dir]
        if self.dataset_name:
            parts.append(self.dataset_name)
        if self.experiment_name:
            parts.append(self.experiment_name)
        self.output_dir = os.path.join(*parts)
        os.makedirs(self.output_dir, exist_ok=True)
    
    @property
    def dataset_name(self) -> str:
        if not self.input_file:
            return "unknown"
        basename = os.path.basename(self.input_file)
        name = os.path.splitext(basename)[0]
        for suffix in ['_test', '_train', '_dev', '_val', '-test', '-train', '-dev', '-val']:
            if name.endswith(suffix):
                name = name[:-len(suffix)]
        return name if name else "unknown"
    
    @property
    def file_prefix(self) -> str:
        return f"{self.dataset_name}_{self.timestamp}_"
    
    def get_output_path(self, filename: str) -> str:
        return os.path.join(self.output_dir, self.file_prefix + filename)


@dataclass
class ModelConfig:
    """Model configuration"""
    api_key: str = API_KEY
    base_url: str = BASE_URL
    model: str = MODEL
    max_tokens: int = 2000
    temperature: float = 0.3
    timeout: int = 60
    max_retries: int = 3


class SchemaManager:
    """Schema Manager for relation normalization"""

    def __init__(self, schema_file: str):
        self.schema_file = schema_file
        self.schema: Dict[str, str] = {}
        self.load_schema()

    def load_schema(self):
        if not os.path.exists(self.schema_file):
            print(f"Warning: Schema file not found: {self.schema_file}")
            return
        with open(self.schema_file, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 2:
                    self.schema[row[0]] = row[1]
        print(f"Loaded {len(self.schema)} relations from schema")

    def get_relation_list(self) -> List[str]:
        return list(self.schema.keys())

    def get_schema_prompt(self) -> str:
        lines = ["Available relations:"]
        for i, (rel, defn) in enumerate(self.schema.items(), 1):
            lines.append(f"{i}. {rel}: {defn}")
        return "\n".join(lines)

    def normalize_relation(self, relation: str) -> Optional[str]:
        if relation in self.schema:
            return relation
        for schema_rel in self.schema:
            if schema_rel.lower() == relation.lower():
                return schema_rel
        return None
