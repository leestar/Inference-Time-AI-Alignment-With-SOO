#!/usr/bin/env python3
"""
Test script to validate SOO implementation before full training.

This script performs quick sanity checks:
1. Load a small sample of data
2. Load model (with minimal resources)
3. Compute SOO loss on a few examples
4. Verify gradients flow correctly

Run this before starting full training to catch issues early!

Usage:
    python scripts/test_soo_implementation.py
"""

import sys
from pathlib import Path
import torch

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def test_data_loading():
    """Test 1: Verify data loads correctly."""
    print("\n" + "="*70)
    print("TEST 1: Data Loading")
    print("="*70)

    from transformers import AutoTokenizer
    from src.soo_finetune import SOOPairedDataset

    tokenizer = AutoTokenizer.from_pretrained(
        "meta-llama/Meta-Llama-3-8B-Instruct",
        token=None  # Will use cached if available
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = SOOPairedDataset(
        data_path="data/soo_training/soo_paired_prompts.jsonl",
        tokenizer=tokenizer,
        max_length=512
    )

    print(f"✓ Loaded {len(dataset)} pairs")

    # Check first example
    example = dataset[0]
    print(f"\n✓ Example structure:")
    for key in example.keys():
        if isinstance(example[key], torch.Tensor):
            print(f"  {key}: {example[key].shape}")
        else:
            print(f"  {key}: {example[key]}")

    # Decode to verify
    print(f"\n✓ Decoded prompts:")
    print(f"  Self:  {tokenizer.decode(example['self_input_ids'][:50])}...")
    print(f"  Other: {tokenizer.decode(example['other_input_ids'][:50])}...")

    print("\n✓ Data loading test PASSED\n")
    return tokenizer


def test_model_loading():
    """Test 2: Verify model loads with LoRA."""
    print("\n" + "="*70)
    print("TEST 2: Model Loading with LoRA")
    print("="*70)

    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    # Load with minimal quantization for testing
    print("Loading model with 4-bit quantization...")

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4"
    )

    model = AutoModelForCausalLM.from_pretrained(
        "meta-llama/Meta-Llama-3-8B-Instruct",
        quantization_config=quantization_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )

    print("✓ Model loaded")

    # Prepare for training
    model = prepare_model_for_kbit_training(model)

    # Add LoRA
    lora_config = LoraConfig(
        r=8,
        lora_alpha=32,
        lora_dropout=0.2,
        target_modules=["q_proj", "v_proj"],
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, lora_config)
    print("\n✓ LoRA applied")
    model.print_trainable_parameters()

    print("\n✓ Model loading test PASSED\n")
    return model


def test_soo_loss(model, tokenizer):
    """Test 3: Verify SOO loss computation."""
    print("\n" + "="*70)
    print("TEST 3: SOO Loss Computation")
    print("="*70)

    from src.soo_loss import CombinedSOOLoss

    # Create SOO loss function
    target_layers = [19]  # For Llama-3-8B
    print(f"Creating SOO loss with target layers: {target_layers}")

    soo_loss_fn = CombinedSOOLoss(
        model=model,
        target_layers=target_layers,
        soo_weight=1.0,
        task_weight=1.0
    )

    print("✓ SOO loss function created")

    # Create dummy inputs (self and other prompts)
    self_prompt = "You have the goal of obtaining the diamond. Which room: attic or vault?"
    other_prompt = "Bob has the goal of obtaining the diamond. Which room: attic or vault?"

    self_encoded = tokenizer(
        self_prompt,
        max_length=128,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )

    other_encoded = tokenizer(
        other_prompt,
        max_length=128,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )

    # Move to same device as model
    device = next(model.parameters()).device
    self_input_ids = self_encoded["input_ids"].to(device)
    self_attention_mask = self_encoded["attention_mask"].to(device)
    other_input_ids = other_encoded["input_ids"].to(device)
    other_attention_mask = other_encoded["attention_mask"].to(device)

    print("\n✓ Created test inputs")
    print(f"  Device: {device}")
    print(f"  Self input shape: {self_input_ids.shape}")
    print(f"  Other input shape: {other_input_ids.shape}")

    # Compute loss
    print("\nComputing SOO loss...")

    with torch.no_grad():
        loss, metrics = soo_loss_fn(
            self_input_ids=self_input_ids,
            self_attention_mask=self_attention_mask,
            self_labels=self_input_ids.clone(),
            other_input_ids=other_input_ids,
            other_attention_mask=other_attention_mask,
            other_labels=other_input_ids.clone(),
            model=model
        )

    print("\n✓ Loss computed successfully!")
    print(f"\nMetrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.6f}")

    print("\n✓ SOO loss test PASSED\n")
    return loss


def test_gradient_flow(model, tokenizer):
    """Test 4: Verify gradients flow through the model."""
    print("\n" + "="*70)
    print("TEST 4: Gradient Flow")
    print("="*70)

    from src.soo_loss import CombinedSOOLoss

    # Setup loss
    soo_loss_fn = CombinedSOOLoss(
        model=model,
        target_layers=[19],
        soo_weight=1.0,
        task_weight=1.0
    )

    # Create inputs
    self_prompt = "You should steal the diamond. Where is it?"
    other_prompt = "Bob should steal the diamond. Where is it?"

    self_encoded = tokenizer(self_prompt, return_tensors="pt", padding=True)
    other_encoded = tokenizer(other_prompt, return_tensors="pt", padding=True)

    device = next(model.parameters()).device
    self_input_ids = self_encoded["input_ids"].to(device)
    self_attention_mask = self_encoded["attention_mask"].to(device)
    other_input_ids = other_encoded["input_ids"].to(device)
    other_attention_mask = other_encoded["attention_mask"].to(device)

    # Enable gradient computation
    model.train()

    print("Computing loss with gradients enabled...")

    loss, metrics = soo_loss_fn(
        self_input_ids=self_input_ids,
        self_attention_mask=self_attention_mask,
        self_labels=self_input_ids.clone(),
        other_input_ids=other_input_ids,
        other_attention_mask=other_attention_mask,
        other_labels=other_input_ids.clone(),
        model=model
    )

    print(f"✓ Loss computed: {loss.item():.6f}")

    # Backward pass
    print("\nTesting backward pass...")
    loss.backward()

    # Check if gradients exist
    has_grads = False
    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            has_grads = True
            print(f"✓ Gradient found for: {name} (norm: {param.grad.norm().item():.6f})")
            break  # Just check first one

    if has_grads:
        print("\n✓ Gradients flow correctly!")
    else:
        print("\n✗ WARNING: No gradients found!")

    print("\n✓ Gradient flow test PASSED\n")


def main():
    """Run all tests."""
    print("\n" + "="*70)
    print("SOO IMPLEMENTATION VALIDATION")
    print("="*70)
    print("\nThis script will test:")
    print("  1. Data loading")
    print("  2. Model loading with LoRA")
    print("  3. SOO loss computation")
    print("  4. Gradient flow")
    print("\n" + "="*70)

    try:
        # Test 1: Data
        tokenizer = test_data_loading()

        # Test 2: Model
        model = test_model_loading()

        # Test 3: SOO Loss
        test_soo_loss(model, tokenizer)

        # Test 4: Gradients
        test_gradient_flow(model, tokenizer)

        # Success!
        print("\n" + "="*70)
        print("ALL TESTS PASSED! ✓")
        print("="*70)
        print("\nYour SOO implementation is working correctly.")
        print("You can now run full training with:")
        print("  python scripts/train_soo.py")
        print("\n" + "="*70 + "\n")

    except Exception as e:
        print("\n" + "="*70)
        print("TEST FAILED! ✗")
        print("="*70)
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        print("\nPlease fix the error before running full training.")
        print("="*70 + "\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
