#!/usr/bin/env python3
"""
Test script to verify Priority 1+2 improvements to SOO steering.

This tests:
1. Prompt masking (only steer generated tokens)
2. Token-wise decay (prevent repetition at high strengths)

Run without GPU to verify logic, or with GPU to test actual generation.
"""

import torch
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from soo_inference import SOOSteeringHook


def test_hook_backward_compatibility():
    """Test that hook works without prompt_length set (backward compatible)."""
    print("TEST 1: Backward Compatibility (no prompt_length)")
    print("="*60)

    # Create a simple steering vector
    steering_vector = torch.randn(128)  # Small hidden dim for testing

    # Create hook WITHOUT setting prompt_length
    hook = SOOSteeringHook(
        steering_vector=steering_vector,
        steering_strength=1.0,
        decay_rate=0.1,
        device="cpu"
    )

    # Simulate activations
    batch_size, seq_len, hidden_dim = 1, 10, 128
    activations = torch.randn(batch_size, seq_len, hidden_dim)

    # Apply hook
    steered = hook(None, None, activations)

    # Check that steering was applied uniformly (old behavior)
    expected_steering = activations + 1.0 * steering_vector.view(1, 1, -1)

    if torch.allclose(steered, expected_steering, atol=1e-5):
        print("✓ PASS: Backward compatibility works (uniform steering)")
    else:
        print("✗ FAIL: Backward compatibility broken")

    print()


def test_prompt_masking():
    """Test that prompt tokens are NOT steered."""
    print("TEST 2: Prompt Masking")
    print("="*60)

    # Create a simple steering vector
    steering_vector = torch.randn(128)

    # Create hook WITH prompt_length set
    hook = SOOSteeringHook(
        steering_vector=steering_vector,
        steering_strength=1.0,
        decay_rate=0.0,  # No decay for this test
        device="cpu"
    )

    # Set prompt length
    prompt_length = 5
    hook.set_prompt_length(prompt_length)

    # Simulate activations (10 tokens total, 5 prompt + 5 generated)
    batch_size, seq_len, hidden_dim = 1, 10, 128
    activations = torch.randn(batch_size, seq_len, hidden_dim)

    # Apply hook
    steered = hook(None, None, activations)

    # Check that prompt tokens (0-4) are NOT steered
    prompt_unchanged = torch.allclose(
        steered[0, :prompt_length, :],
        activations[0, :prompt_length, :],
        atol=1e-5
    )

    # Check that generated tokens (5-9) ARE steered
    generated_steered = not torch.allclose(
        steered[0, prompt_length:, :],
        activations[0, prompt_length:, :],
        atol=1e-5
    )

    if prompt_unchanged and generated_steered:
        print(f"✓ PASS: Prompt tokens (0-{prompt_length-1}) NOT steered")
        print(f"✓ PASS: Generated tokens ({prompt_length}-9) ARE steered")
    else:
        print("✗ FAIL: Prompt masking not working correctly")
        print(f"  Prompt unchanged: {prompt_unchanged}")
        print(f"  Generated steered: {generated_steered}")

    print()


def test_token_wise_decay():
    """Test that steering strength decays over generation."""
    print("TEST 3: Token-Wise Decay")
    print("="*60)

    # Create a simple steering vector
    steering_vector = torch.randn(128)

    # Create hook WITH prompt_length and decay
    hook = SOOSteeringHook(
        steering_vector=steering_vector,
        steering_strength=1.0,
        decay_rate=0.1,
        device="cpu"
    )

    # Set prompt length
    prompt_length = 5
    hook.set_prompt_length(prompt_length)

    # Simulate activations (10 tokens total, 5 prompt + 5 generated)
    batch_size, seq_len, hidden_dim = 1, 10, 128
    activations = torch.zeros(batch_size, seq_len, hidden_dim)  # Use zeros for easier analysis

    # Apply hook
    steered = hook(None, None, activations)

    # Extract the steering applied at each position
    # Since activations=0, steered values are just the steering amounts
    steering_amounts = steered[0, :, 0]  # Just look at first dimension

    print(f"Prompt length: {prompt_length}")
    print(f"Decay rate: 0.1")
    print("\nSteering amounts by position:")
    for i in range(seq_len):
        if i < prompt_length:
            print(f"  Position {i} (prompt):    {steering_amounts[i].item():.6f}")
        else:
            gen_pos = i - prompt_length
            expected = torch.exp(torch.tensor(-0.1 * gen_pos))
            print(f"  Position {i} (gen {gen_pos}):  {steering_amounts[i].item():.6f} "
                  f"(expected: {expected.item():.6f})")

    # Check that steering decays
    gen_positions = torch.arange(5).float()  # 0, 1, 2, 3, 4
    expected_decay = torch.exp(-0.1 * gen_positions)
    actual_decay = steering_amounts[prompt_length:] / steering_vector[0]

    decay_correct = torch.allclose(actual_decay, expected_decay, atol=1e-5)

    if decay_correct:
        print("\n✓ PASS: Decay follows expected exponential pattern")
    else:
        print("\n✗ FAIL: Decay does not match expected pattern")
        print(f"  Expected: {expected_decay}")
        print(f"  Actual: {actual_decay}")

    print()


def test_high_strength_no_repetition():
    """Test that high steering strengths with decay don't cause issues."""
    print("TEST 4: High Strength with Decay")
    print("="*60)

    # Create a simple steering vector
    steering_vector = torch.randn(128)

    # Test with very high strength (would cause repetition without decay)
    high_strength = 3.0

    hook = SOOSteeringHook(
        steering_vector=steering_vector,
        steering_strength=high_strength,
        decay_rate=0.1,
        device="cpu"
    )

    hook.set_prompt_length(5)

    # Simulate activations
    activations = torch.randn(1, 10, 128)

    # Apply hook
    steered = hook(None, None, activations)

    # Check that steering is bounded and decays
    steering_applied = (steered - activations)[0, 5:, :]  # Generated tokens only
    max_steering = steering_applied.abs().max().item()

    # First generated token should have strength ~3.0
    first_gen_steering = steering_applied[0, :].norm().item()
    last_gen_steering = steering_applied[-1, :].norm().item()

    print(f"High steering strength: {high_strength}")
    print(f"First generated token steering norm: {first_gen_steering:.3f}")
    print(f"Last generated token steering norm: {last_gen_steering:.3f}")
    print(f"Decay ratio: {last_gen_steering / first_gen_steering:.3f}")

    # Decay should reduce steering over time
    decay_working = last_gen_steering < first_gen_steering

    if decay_working:
        print("\n✓ PASS: Decay reduces steering over generation")
    else:
        print("\n✗ FAIL: Decay not working properly")

    print()


def main():
    print("\n" + "="*60)
    print("Testing Priority 1+2 Improvements to SOO Steering")
    print("="*60)
    print()

    # Run tests
    test_hook_backward_compatibility()
    test_prompt_masking()
    test_token_wise_decay()
    test_high_strength_no_repetition()

    print("="*60)
    print("Tests Complete!")
    print("="*60)
    print("\nIf all tests passed, the improvements are working correctly.")
    print("\nNext steps:")
    print("  1. Test on actual model generation (requires GPU)")
    print("  2. Compare outputs with different decay rates")
    print("  3. Extract steering vectors and run experiments")


if __name__ == "__main__":
    main()
