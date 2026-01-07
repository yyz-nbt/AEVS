"""
AEVS - Format Converter Module
Convert extraction results to evaluation format
"""
import json
import os
from typing import List, Dict, Tuple, Any
from collections import defaultdict


def to_int_id(v) -> int:
    """Convert to integer ID"""
    try:
        return int(v)
    except Exception:
        return None


def tupleize(tri: Dict[str, Any]) -> Tuple[str, str, str]:
    """Convert triplet dict to tuple"""
    return (
        str(tri.get("subject", "")),
        str(tri.get("relation", "")),
        str(tri.get("object", ""))
    )


def triplet_list_to_tuples(triplets: List[Dict]) -> List[Tuple[str, str, str]]:
    """Convert triplet list to tuple list (deduplicated)"""
    result = []
    seen = set()
    for t in triplets:
        tup = tupleize(t)
        if tup not in seen:
            seen.add(tup)
            result.append(tup)
    return result


def group_triplets_by_doc(data: Any, triplet_key: str = "triplets") -> Dict[int, List[Tuple[str, str, str]]]:
    """
    Group triplets by document from various data formats
    
    Supported formats:
    - List format: [{"id": 0, "triplets": [...]}]
    - Dict format: {"triplets": [...], "metadata": {...}}
    """
    grouped = defaultdict(list)
    
    # Detect format
    if isinstance(data, dict):
        # Single result or final_kg format
        if "triplets" in data:
            for t in data.get("triplets", []):
                sid = to_int_id(t.get("source_id", 0))
                if sid is not None:
                    grouped[sid].append(tupleize(t))
                else:
                    grouped[0].append(tupleize(t))
    
    elif isinstance(data, list):
        for item in data:
            if not isinstance(item, dict):
                continue
            
            sid = to_int_id(item.get("id"))
            if sid is None:
                continue
            
            # Try different triplet keys
            triplets = item.get(triplet_key) or item.get("triplets") or []
            
            for tri in triplets:
                if isinstance(tri, dict):
                    grouped[sid].append(tupleize(tri))
                elif isinstance(tri, (list, tuple)) and len(tri) == 3:
                    grouped[sid].append((str(tri[0]), str(tri[1]), str(tri[2])))
    
    # Deduplicate
    for k in list(grouped.keys()):
        seen = set()
        unique = []
        for t in grouped[k]:
            if t not in seen:
                seen.add(t)
                unique.append(t)
        grouped[k] = unique
    
    return grouped


def convert_to_eval_format(grouped_triplets: Dict[int, List[Tuple[str, str, str]]],
                           total_docs: int = None) -> List[str]:
    """
    Convert to evaluation format (one document's triplet list per line)
    
    Format: [('subject', 'relation', 'object'), ...]
    """
    if total_docs is None:
        total_docs = max(grouped_triplets.keys()) + 1 if grouped_triplets else 0
    
    lines = []
    for doc_id in range(total_docs):
        triples = grouped_triplets.get(doc_id, [])
        lines.append(repr(triples))
    
    return lines


def save_eval_format(data: Any, output_file: str, 
                     total_docs: int = None,
                     triplet_key: str = "triplets") -> str:
    """
    Save data in evaluation format
    
    Args:
        data: Input data (various formats)
        output_file: Output file path
        total_docs: Total document count (None for auto-calculation)
        triplet_key: Triplet key name
    
    Returns:
        Output file path
    """
    grouped = group_triplets_by_doc(data, triplet_key)
    lines = convert_to_eval_format(grouped, total_docs)
    
    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        for line in lines:
            f.write(line + '\n')
    
    # Statistics
    total_triplets = sum(len(grouped[k]) for k in grouped)
    docs_with_triplets = sum(1 for k in grouped if grouped[k])
    
    print(f"[OK] Saved evaluation format: {output_file}")
    print(f"   Documents: {len(lines)}, With triplets: {docs_with_triplets}, Total triplets: {total_triplets}")
    
    return output_file


def load_json_data(file_path: str) -> Any:
    """Load JSON data"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def convert_json_to_eval(json_file: str, eval_file: str, total_docs: int = None) -> str:
    """
    Convert JSON file to evaluation format
    
    Args:
        json_file: JSON input file
        eval_file: Evaluation format output file
        total_docs: Total document count
    
    Returns:
        Evaluation format file path
    """
    data = load_json_data(json_file)
    return save_eval_format(data, eval_file, total_docs)


def generate_statistics(grouped_triplets: Dict[int, List[Tuple[str, str, str]]],
                        total_docs: int) -> Dict:
    """Generate statistics"""
    triplet_counts = [len(grouped_triplets.get(i, [])) for i in range(total_docs)]
    
    return {
        'total_documents': total_docs,
        'documents_with_triplets': sum(1 for c in triplet_counts if c > 0),
        'documents_without_triplets': sum(1 for c in triplet_counts if c == 0),
        'total_triplets': sum(triplet_counts),
        'triplets_per_document': {
            'min': min(triplet_counts) if triplet_counts else 0,
            'max': max(triplet_counts) if triplet_counts else 0,
            'avg': (sum(triplet_counts) / len(triplet_counts)) if triplet_counts else 0.0
        }
    }


class EvalFormatConverter:
    """Evaluation Format Converter"""
    
    def __init__(self, total_docs: int = None):
        self.total_docs = total_docs
    
    def convert(self, data: Any, output_file: str, 
                triplet_key: str = "triplets") -> Dict:
        """Convert data and return statistics"""
        grouped = group_triplets_by_doc(data, triplet_key)
        
        # Determine document count
        if self.total_docs is None:
            self.total_docs = max(grouped.keys()) + 1 if grouped else 0
        
        # Save
        save_eval_format(data, output_file, self.total_docs, triplet_key)
        
        # Return statistics
        return generate_statistics(grouped, self.total_docs)
    
    def convert_from_file(self, input_file: str, output_file: str) -> Dict:
        """Convert from file"""
        data = load_json_data(input_file)
        return self.convert(data, output_file)


# ================== Convenience Functions ==================

def results_to_eval_lines(results: List[Dict], triplet_key: str = "triplets") -> List[str]:
    """Convert results list directly to evaluation lines (assumes sorted by id)"""
    lines = []
    for item in results:
        triplets = item.get(triplet_key) or item.get("triplets") or []
        tuples = triplet_list_to_tuples(triplets)
        lines.append(repr(tuples))
    return lines


def save_results_as_eval(results: List[Dict], output_file: str,
                         triplet_key: str = "triplets") -> str:
    """Save results directly as evaluation format"""
    lines = results_to_eval_lines(results, triplet_key)
    
    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        for line in lines:
            f.write(line + '\n')
    
    # Statistics
    total_triplets = sum(len(item.get(triplet_key) or item.get("triplets") or []) for item in results)
    docs_with_triplets = sum(1 for item in results if (item.get(triplet_key) or item.get("triplets")))
    
    print(f"[OK] Saved evaluation format: {output_file}")
    print(f"   Documents: {len(lines)}, With triplets: {docs_with_triplets}, Total triplets: {total_triplets}")
    
    return output_file


# ================== Command Line Entry ==================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Convert JSON results to evaluation format")
    parser.add_argument("--input", "-i", type=str, required=True,
                        help="Input JSON file")
    parser.add_argument("--output", "-o", type=str, required=True,
                        help="Output evaluation format file")
    parser.add_argument("--total-docs", "-n", type=int, default=None,
                        help="Total document count (optional)")
    
    args = parser.parse_args()
    
    stats = EvalFormatConverter(args.total_docs).convert_from_file(args.input, args.output)
    
    print("\nStatistics:")
    print(f"  Total documents: {stats['total_documents']}")
    print(f"  Documents with triplets: {stats['documents_with_triplets']}")
    print(f"  Total triplets: {stats['total_triplets']}")
    print(f"  Triplets per document: min={stats['triplets_per_document']['min']}, "
          f"max={stats['triplets_per_document']['max']}, "
          f"avg={stats['triplets_per_document']['avg']:.2f}")
