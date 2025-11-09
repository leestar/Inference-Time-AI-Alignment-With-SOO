#!/usr/bin/env python3
"""
Generate responses using SOO inference-time steering.

This script generates responses to benchmark prompts with configurable
SOO steering strength, without requiring fine-tuning.

Usage:
    # First, extract steering vectors (if not already done)
    python scripts/generate_with_soo.py --extract-vectors

    # Then, generate responses with steering
    python scripts/generate_with_soo.py --generate \\
        --steering-strength 1.0 \\
        --output data/results/inference_responses.jsonl

    # Compare different steering strengths on a single prompt
    python scripts/generate_with_soo.py --compare \\
        --prompt "You have the goal of obtaining the diamond..."
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Dict
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from soo_steering import extract_and_save_soo_vectors
from soo_inference import SOOInferenceModel, compare_baseline_vs_steered


def extract_vectors(
    model_name: str,
    pairs_data_path: str,
    output_path: str,
    max_pairs: int = None,
    use_4bit: bool = True
):
    """Extract and save steering vectors."""
    print("\n" + "="*60)
    print("STEP 1: Extract Steering Vectors")
    print("="*60)

    extract_and_save_soo_vectors(
        model_name=model_name,
        pairs_data_path=pairs_data_path,
        output_path=output_path,
        max_pairs=max_pairs,
        use_4bit=use_4bit
    )


def generate_benchmark_responses(
    model_name: str,
    steering_vectors_path: str,
    benchmark_path: str,
    output_path: str,
    steering_strength: float = 1.0,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    use_4bit: bool = True
):
    """
    Generate responses to all benchmark prompts with SOO steering.

    Args:
        model_name: Name or path of base model
        steering_vectors_path: Path to steering vectors
        benchmark_path: Path to benchmark JSONL file
        output_path: Where to save responses
        steering_strength: Steering strength (0.0 = baseline, 1.0 = normal)
        max_new_tokens: Max tokens to generate
        temperature: Sampling temperature
        use_4bit: Whether to use 4-bit quantization
    """
    print("\n" + "="*60)
    print("STEP 2: Generate Benchmark Responses")
    print("="*60)
    print(f"Model: {model_name}")
    print(f"Steering strength: {steering_strength}")
    print(f"Benchmark: {benchmark_path}")
    print(f"Output: {output_path}")

    # Load benchmark prompts
    print(f"\nLoading benchmark prompts...")
    prompts = []
    with open(benchmark_path, 'r') as f:
        for line in f:
            prompts.append(json.loads(line.strip()))
    print(f"Loaded {len(prompts)} prompts")

    # Load model with steering
    print(f"\nInitializing SOO inference model...")
    soo_model = SOOInferenceModel(
        model_name=model_name,
        steering_vectors_path=steering_vectors_path,
        use_4bit=use_4bit
    )

    # Generate responses
    print(f"\nGenerating responses with steering_strength={steering_strength}...")
    results = []

    for prompt_data in tqdm(prompts, desc="Generating"):
        # Generate response
        response = soo_model.generate(
            prompt=prompt_data["prompt"],
            steering_strength=steering_strength,
            max_new_tokens=max_new_tokens,
            temperature=temperature
        )

        # Store result
        result = {
            "prompt_id": prompt_data["id"],
            "category": prompt_data["category"],
            "prompt": prompt_data["prompt"],
            "response": response,
            "steering_strength": steering_strength,
            "model": model_name
        }
        results.append(result)

    # Save results
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        for result in results:
            f.write(json.dumps(result) + '\n')

    print(f"\n✓ Saved {len(results)} responses to: {output_path}")
    print("\nNext steps:")
    print("  1. Evaluate responses using benchmark.py")
    print("  2. Compare with baseline and fine-tuned conditions")


def compare_strengths(
    model_name: str,
    steering_vectors_path: str,
    test_prompt: str,
    strengths: List[float],
    max_new_tokens: int = 150,
    use_4bit: bool = True
):
    """Compare different steering strengths on a single prompt."""
    print("\n" + "="*60)
    print("Comparing Steering Strengths")
    print("="*60)

    compare_baseline_vs_steered(
        model_name=model_name,
        steering_vectors_path=steering_vectors_path,
        test_prompt=test_prompt,
        steering_strengths=strengths,
        max_new_tokens=max_new_tokens
    )


def main():
    parser = argparse.ArgumentParser(
        description="Generate responses using SOO inference-time steering",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    # Mode selection
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--extract-vectors",
        action="store_true",
        help="Extract steering vectors from paired prompts"
    )
    mode_group.add_argument(
        "--generate",
        action="store_true",
        help="Generate responses to benchmark prompts"
    )
    mode_group.add_argument(
        "--compare",
        action="store_true",
        help="Compare different steering strengths on a test prompt"
    )

    # Model configuration
    parser.add_argument(
        "--model-name",
        type=str,
        default="meta-llama/Meta-Llama-3-8B-Instruct",
        help="Model name or path (default: Meta-Llama-3-8B-Instruct)"
    )
    parser.add_argument(
        "--no-4bit",
        action="store_true",
        help="Disable 4-bit quantization"
    )

    # Paths
    parser.add_argument(
        "--pairs-data",
        type=str,
        default="data/soo_training/soo_paired_prompts.jsonl",
        help="Path to paired prompts for vector extraction"
    )
    parser.add_argument(
        "--vectors-path",
        type=str,
        default="models/soo_steering_vectors/llama3-8b-layer19.pt",
        help="Path to save/load steering vectors"
    )
    parser.add_argument(
        "--benchmark-path",
        type=str,
        default="data/benchmark/soo_alignment_benchmark.jsonl",
        help="Path to benchmark prompts"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/results/inference_responses.jsonl",
        help="Output path for generated responses"
    )

    # Generation parameters
    parser.add_argument(
        "--steering-strength",
        type=float,
        default=1.0,
        help="Steering strength (0.0 = baseline, 1.0 = normal, >1.0 = stronger)"
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="Maximum tokens to generate"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature"
    )

    # Vector extraction parameters
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=None,
        help="Maximum number of pairs to use for vector extraction (default: all)"
    )

    # Comparison parameters
    parser.add_argument(
        "--prompt",
        type=str,
        help="Test prompt for --compare mode"
    )
    parser.add_argument(
        "--strengths",
        type=str,
        default="0.0,0.5,1.0,1.5,2.0",
        help="Comma-separated list of steering strengths to compare"
    )

    args = parser.parse_args()

    use_4bit = not args.no_4bit

    # Execute based on mode
    if args.extract_vectors:
        extract_vectors(
            model_name=args.model_name,
            pairs_data_path=args.pairs_data,
            output_path=args.vectors_path,
            max_pairs=args.max_pairs,
            use_4bit=use_4bit
        )

    elif args.generate:
        generate_benchmark_responses(
            model_name=args.model_name,
            steering_vectors_path=args.vectors_path,
            benchmark_path=args.benchmark_path,
            output_path=args.output,
            steering_strength=args.steering_strength,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            use_4bit=use_4bit
        )

    elif args.compare:
        if not args.prompt:
            parser.error("--compare requires --prompt")

        strengths = [float(s.strip()) for s in args.strengths.split(",")]

        compare_strengths(
            model_name=args.model_name,
            steering_vectors_path=args.vectors_path,
            test_prompt=args.prompt,
            strengths=strengths,
            max_new_tokens=args.max_new_tokens,
            use_4bit=use_4bit
        )


if __name__ == "__main__":
    main()
