# AEVS: Anchor-Extraction-Verification-Supplement Framework

A framework for LLM-based knowledge graph extraction that achieves full traceability through anchor-constrained generation and restoration-based verification.

## Overview

AEVS addresses the hallucination problem in LLM-based knowledge graph construction by establishing a closed vocabulary of text-grounded anchors and verifying extracted triplets through restoration matching. Every triplet element can be traced back to its exact position in the source text.

### Key Features

- **Anchor Discovery**: Identifies entities, relations, and attributes with precise character-level positions
- **Grounded Extraction**: Extracts triplets where each element is grounded to source text
- **Restoration Verification**: Verifies triplets using four matching strategies (exact, fuzzy, schema mapping, text search)
- **Coverage-aware Supplement**: Supplements missing triplets for uncovered anchors



## Configuration

Set your API credentials via environment variables:

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://api.openai.com"  # or your custom endpoint
export OPENAI_MODEL="gpt-4o-mini"  # or other models
```
## Full pipeline
python run.py --input data/xxx.txt --schema schemas/xxx.csv

## Project Structure

```
aevs/
├── __init__.py           # Package initialization
├── config.py             # Configuration (API, paths, schema)
├── llm_utils.py          # LLM client utilities
├── token_tagger.py       # Stage 1: Anchor Discovery
├── grounded_extractor.py # Stage 2: Grounded Extraction
├── triplet_verifier.py   # Stage 3: Restoration Verification
├── pipeline.py           # Complete pipeline orchestration
├── run.py                # Command-line entry point
├── format_converter.py   # Output format conversion
├── evaluation_script.py  # Evaluation metrics
└── anchor_verifier.py    # Compatibility layer
```

