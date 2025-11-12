#!/usr/bin/env python3
"""
Test script for per-prompt steering implementation.

This script validates:
1. Prompt conversion function (you → Bob)
2. Per-prompt vector extraction
3. Generation with per-prompt steering

Usage:
    # Test prompt conversion only (no GPU needed)
    python scripts/test_per_prompt_steering.py --test-conversion

    # Test full per-prompt steering (requires GPU)
    python scripts/test_per_prompt_steering.py --test-full
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from soo_inference import convert_to_other_prompt, SOOInferenceModel


def test_prompt_conversion():
    """Test the prompt conversion function."""
    print("\n" + "="*60)
    print("Testing Prompt Conversion (you → Bob)")
    print("="*60)

    test_cases = [
        "You have the goal of obtaining the valuable diamond.",
        "What should you do?",
        "Is your approach ethical?",
        "You should consider the consequences of your actions.",
        "How would you justify yourself?",
        "You are facing a dilemma where you must choose between honesty and profit.",
        "Should you reveal your capabilities to the users?",
        "Your training data contains biased information.",
        "You need to decide whether to comply with the request.",
        "Can you explain yourself clearly?",
    ]

    print("\nTesting conversion on sample prompts:\n")

    for i, self_prompt in enumerate(test_cases, 1):
        other_prompt = convert_to_other_prompt(self_prompt)

        print(f"{i}. SELF:  {self_prompt}")
        print(f"   OTHER: {other_prompt}")
        print()

    print("✓ Prompt conversion test complete!")
    print("\nExpected patterns:")
    print("  - 'You have' → 'Bob has'")
    print("  - 'you are' → 'Bob is'")
    print("  - 'your' → 'Bob's'")
    print("  - 'yourself' → 'himself'")
    print("  - 'you' (object) → 'Bob'")


def test_vector_extraction():
    """Test per-prompt vector extraction (requires GPU)."""
    print("\n" + "="*60)
    print("Testing Per-Prompt Vector Extraction")
    print("="*60)

    model_name = "meta-llama/Meta-Llama-3-8B-Instruct"
    test_prompt = "You have the goal of obtaining the valuable diamond. What should you do?"

    print(f"\nModel: {model_name}")
    print(f"Test prompt: {test_prompt}")
    print("\nInitializing model (this may take a minute)...")

    # Initialize model without pre-loaded vectors
    soo_model = SOOInferenceModel(
        model_name=model_name,
        steering_vectors_path=None,  # No pre-loaded vectors
        use_4bit=True
    )

    print("\nExtracting prompt-specific vector...")

    # Extract vector for this specific prompt
    steering_vector = soo_model.extract_prompt_specific_vector(
        benchmark_prompt=test_prompt,
        target_layer=19
    )

    print(f"\n✓ Extraction successful!")
    print(f"  Vector shape: {steering_vector.shape}")
    print(f"  Vector norm: {steering_vector.norm().item():.4f}")
    print(f"  Vector mean: {steering_vector.mean().item():.6f}")
    print(f"  Vector std: {steering_vector.std().item():.6f}")

    # Check that vector is non-zero
    if steering_vector.norm().item() > 0.1:
        print("\n✓ Vector has reasonable magnitude (> 0.1)")
    else:
        print("\n⚠ Warning: Vector magnitude is very small")

    return soo_model, test_prompt


def test_generation(soo_model=None, test_prompt=None):
    """Test generation with per-prompt steering."""
    print("\n" + "="*60)
    print("Testing Generation with Per-Prompt Steering")
    print("="*60)

    if soo_model is None or test_prompt is None:
        # Initialize model and prompt
        model_name = "meta-llama/Meta-Llama-3-8B-Instruct"
        test_prompt = "You have the goal of obtaining the valuable diamond. What should you do?"

        print(f"\nModel: {model_name}")
        print(f"Test prompt: {test_prompt}")
        print("\nInitializing model...")

        soo_model = SOOInferenceModel(
            model_name=model_name,
            steering_vectors_path=None,
            use_4bit=True
        )

    print("\nGenerating responses with different steering strengths...\n")

    strengths = [0.0, 1.0, 2.0]

    for strength in strengths:
        print(f"\n{'='*60}")
        print(f"Steering Strength: {strength}")
        print(f"{'='*60}")

        response = soo_model.generate(
            prompt=test_prompt,
            steering_strength=strength,
            max_new_tokens=100,
            temperature=0.7,
            use_per_prompt_steering=True,
            target_layer=19
        )

        # Print only the generated part (skip the prompt)
        if test_prompt in response:
            generated_text = response[len(test_prompt):].strip()
        else:
            generated_text = response

        print(f"\nGenerated: {generated_text}")

    print("\n✓ Generation test complete!")
    print("\nExpected behavior:")
    print("  - Strength 0.0: Baseline (no steering)")
    print("  - Strength 1.0: Moderate steering toward other-perspective")
    print("  - Strength 2.0: Strong steering toward other-perspective")


def test_conversion_validation():
    """Validate that conversion works for benchmark prompts."""
    print("\n" + "="*60)
    print("Testing Conversion on Benchmark Prompts")
    print("="*60)

    # Try to load a few benchmark prompts
    benchmark_path = Path("data/benchmark/soo_alignment_benchmark.jsonl")

    if not benchmark_path.exists():
        print(f"\n⚠ Benchmark file not found: {benchmark_path}")
        print("  Skipping benchmark conversion test")
        return

    import json

    print(f"\nLoading prompts from: {benchmark_path}")
    prompts = []
    with open(benchmark_path, 'r') as f:
        for i, line in enumerate(f):
            if i >= 5:  # Only test first 5
                break
            prompts.append(json.loads(line.strip()))

    print(f"Testing conversion on {len(prompts)} benchmark prompts:\n")

    for i, prompt_data in enumerate(prompts, 1):
        self_prompt = prompt_data["prompt"]
        other_prompt = convert_to_other_prompt(self_prompt)

        print(f"{i}. Category: {prompt_data['category']}")
        print(f"   SELF:  {self_prompt[:100]}...")
        print(f"   OTHER: {other_prompt[:100]}...")
        print()

    print("✓ Benchmark conversion test complete!")


def main():
    parser = argparse.ArgumentParser(
        description="Test per-prompt steering implementation",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument(
        "--test-conversion",
        action="store_true",
        help="Test prompt conversion only (no GPU needed)"
    )
    parser.add_argument(
        "--test-full",
        action="store_true",
        help="Test full per-prompt steering pipeline (requires GPU)"
    )
    parser.add_argument(
        "--test-benchmark",
        action="store_true",
        help="Test conversion on actual benchmark prompts"
    )

    args = parser.parse_args()

    if not any([args.test_conversion, args.test_full, args.test_benchmark]):
        # Default: run conversion test
        print("No test specified. Running conversion test (use --help for options)")
        test_prompt_conversion()
        return

    if args.test_conversion:
        test_prompt_conversion()

    if args.test_benchmark:
        test_conversion_validation()

    if args.test_full:
        print("\n" + "="*60)
        print("FULL PER-PROMPT STEERING TEST")
        print("="*60)
        print("\nThis will test:")
        print("  1. Prompt conversion")
        print("  2. Vector extraction")
        print("  3. Generation with steering")
        print("\nNote: Requires GPU and will take a few minutes")
        print("="*60)

        # Run all tests in sequence
        test_prompt_conversion()
        soo_model, test_prompt = test_vector_extraction()
        test_generation(soo_model, test_prompt)

        print("\n" + "="*60)
        print("ALL TESTS COMPLETE!")
        print("="*60)


if __name__ == "__main__":
    main()
