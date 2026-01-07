"""
AEVS - Main Entry Point
Anchor-based Knowledge Graph Extraction with Restoration Verification
"""
import argparse
import os
import sys

from config import PathConfig
from pipeline import AEVSPipeline, PipelineConfig


def main():
    parser = argparse.ArgumentParser(
        description="AEVS: Anchor-based Knowledge Graph Extraction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py --input data/test.txt --schema schemas/schema.csv
  python run.py --input data/test.txt -n 100
  python run.py --input data/test.txt --output-dir results/
"""
    )
    
    parser.add_argument("--input", "-i", type=str, default='datasets/wiki-nre.txt', help="Input text file")
    parser.add_argument("--schema", "-s", type=str, default='schemas/wiki-nre_schema.csv', help="Schema file (CSV)")
    parser.add_argument("--output-dir", "-o", type=str, default="outputs", help="Output directory")
    parser.add_argument("--limit", "-n", type=int, default=None, help="Process limit")
    parser.add_argument("--exp-name", type=str, default="", help="Experiment name")
    parser.add_argument("--no-schema", action="store_true", help="Don't use schema")
    parser.add_argument("--dedup-threshold", type=float, default=0.9, help="Dedup threshold")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"Error: Input file not found - {args.input}")
        return 1
    
    paths = PathConfig(
        input_file=args.input,
        schema_file=args.schema,
        output_dir=args.output_dir,
        experiment_name=args.exp_name
    )
    
    config = PipelineConfig(
        use_schema=not args.no_schema and args.schema and os.path.exists(args.schema),
        dedup_threshold=args.dedup_threshold,
        limit=args.limit,
        save_intermediate=True
    )
    
    print(f"\nDataset: {paths.dataset_name}")
    print(f"Schema: {'Yes' if config.use_schema else 'No'}")
    print(f"Limit: {args.limit or 'All'}")
    
    pipeline = AEVSPipeline(paths, config)
    pipeline.run()
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
