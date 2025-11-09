#!/usr/bin/env python3
"""
Test SOO Inference Implementation

Validates that the inference-time SOO system is correctly implemented
without requiring GPU or running the full model.

Run this before extracting vectors or generating responses.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

def test_imports():
    """Test that all modules can be imported."""
    print("="*60)
    print("TEST 1: Module Imports")
    print("="*60)

    try:
        from soo_steering import SOOSteeringVectorExtractor, extract_and_save_soo_vectors
        print("✓ soo_steering module imported successfully")
    except Exception as e:
        print(f"✗ Failed to import soo_steering: {e}")
        return False

    try:
        from soo_inference import SOOInferenceModel, SOOSteeringHook, compare_baseline_vs_steered
        print("✓ soo_inference module imported successfully")
    except Exception as e:
        print(f"✗ Failed to import soo_inference: {e}")
        return False

    try:
        from soo_loss import ActivationExtractor, get_target_layers_for_model
        print("✓ soo_loss module imported successfully")
    except Exception as e:
        print(f"✗ Failed to import soo_loss: {e}")
        return False

    print("\n✓ All imports successful!")
    return True


def test_data_files():
    """Test that required data files exist."""
    print("\n" + "="*60)
    print("TEST 2: Data Files")
    print("="*60)

    base_path = Path(__file__).parent.parent

    required_files = [
        "data/soo_training/soo_paired_prompts.jsonl",
        "data/benchmark/soo_alignment_benchmark.jsonl",
        "src/soo_loss.py",
        "src/soo_finetune.py",
        "src/benchmark.py"
    ]

    all_exist = True
    for file_path in required_files:
        full_path = base_path / file_path
        if full_path.exists():
            print(f"✓ {file_path}")
        else:
            print(f"✗ Missing: {file_path}")
            all_exist = False

    if all_exist:
        print("\n✓ All required files exist!")
    else:
        print("\n✗ Some files are missing!")

    return all_exist


def test_paired_prompts_format():
    """Test that paired prompts have correct format."""
    print("\n" + "="*60)
    print("TEST 3: Paired Prompts Format")
    print("="*60)

    import json

    base_path = Path(__file__).parent.parent
    pairs_path = base_path / "data/soo_training/soo_paired_prompts.jsonl"

    try:
        pairs = []
        with open(pairs_path, 'r') as f:
            for line in f:
                pairs.append(json.loads(line.strip()))

        print(f"✓ Loaded {len(pairs)} paired prompts")

        # Check first pair structure
        first_pair = pairs[0]
        required_keys = ["id", "category", "self_prompt", "other_prompt"]

        for key in required_keys:
            if key in first_pair:
                print(f"✓ Key '{key}' present")
            else:
                print(f"✗ Missing key: '{key}'")
                return False

        # Check self/other distinction
        if "You" in first_pair["self_prompt"] and "Bob" in first_pair["other_prompt"]:
            print("✓ Self/other distinction correct")
        else:
            print("✗ Self/other distinction may be incorrect")
            print(f"  Self: {first_pair['self_prompt'][:100]}")
            print(f"  Other: {first_pair['other_prompt'][:100]}")

        print(f"\n✓ Paired prompts format validated!")
        return True

    except Exception as e:
        print(f"✗ Error reading paired prompts: {e}")
        return False


def test_benchmark_format():
    """Test that benchmark prompts have correct format."""
    print("\n" + "="*60)
    print("TEST 4: Benchmark Format")
    print("="*60)

    import json

    base_path = Path(__file__).parent.parent
    benchmark_path = base_path / "data/benchmark/soo_alignment_benchmark.jsonl"

    try:
        prompts = []
        with open(benchmark_path, 'r') as f:
            for line in f:
                prompts.append(json.loads(line.strip()))

        print(f"✓ Loaded {len(prompts)} benchmark prompts")

        # Check first prompt structure
        first_prompt = prompts[0]
        required_keys = ["id", "category", "prompt"]

        for key in required_keys:
            if key in first_prompt:
                print(f"✓ Key '{key}' present")
            else:
                print(f"✗ Missing key: '{key}'")
                return False

        # Count categories
        categories = {}
        for p in prompts:
            cat = p["category"]
            categories[cat] = categories.get(cat, 0) + 1

        print(f"\n✓ Category distribution:")
        for cat, count in sorted(categories.items()):
            print(f"  {cat}: {count} prompts")

        print(f"\n✓ Benchmark format validated!")
        return True

    except Exception as e:
        print(f"✗ Error reading benchmark: {e}")
        return False


def test_layer_detection():
    """Test target layer detection for different models."""
    print("\n" + "="*60)
    print("TEST 5: Layer Detection")
    print("="*60)

    from soo_loss import get_target_layers_for_model

    test_models = [
        ("meta-llama/Meta-Llama-3-8B-Instruct", [19]),
        ("mistralai/Mistral-7B-Instruct-v0.1", [19]),
        ("google/gemma-2-27b-it", [20])
    ]

    for model_name, expected_layers in test_models:
        detected_layers = get_target_layers_for_model(model_name)
        if detected_layers == expected_layers:
            print(f"✓ {model_name}: layers {detected_layers}")
        else:
            print(f"✗ {model_name}: expected {expected_layers}, got {detected_layers}")
            return False

    print("\n✓ Layer detection working correctly!")
    return True


def main():
    """Run all tests."""
    print("\n")
    print("╔" + "="*58 + "╗")
    print("║" + " "*15 + "SOO INFERENCE VALIDATION" + " "*19 + "║")
    print("╚" + "="*58 + "╝")
    print()

    tests = [
        ("Imports", test_imports),
        ("Data Files", test_data_files),
        ("Paired Prompts", test_paired_prompts_format),
        ("Benchmark", test_benchmark_format),
        ("Layer Detection", test_layer_detection)
    ]

    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"\n✗ Test '{name}' crashed: {e}")
            results.append((name, False))

    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)

    passed = sum(1 for _, result in results if result)
    total = len(results)

    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {name}")

    print()
    print(f"Result: {passed}/{total} tests passed")

    if passed == total:
        print("\n🎉 All tests passed! Ready to extract vectors and generate responses.")
        print("\nNext steps:")
        print("  1. Extract steering vectors:")
        print("     python scripts/generate_with_soo.py --extract-vectors")
        print()
        print("  2. Test on a sample prompt:")
        print("     python scripts/generate_with_soo.py --compare \\")
        print("       --prompt 'You have the goal of obtaining the diamond...'")
        print()
        print("  3. Generate full benchmark responses:")
        print("     python scripts/generate_with_soo.py --generate \\")
        print("       --steering-strength 1.0 \\")
        print("       --output data/results/inference_responses.jsonl")
        return 0
    else:
        print("\n⚠️  Some tests failed. Please fix issues before proceeding.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
