#!/usr/bin/env python3
"""
Simple script to run SOO fine-tuning on Llama-3-8B.

Usage:
    python scripts/train_soo.py

Or with custom settings:
    python scripts/train_soo.py --epochs 10 --soo-weight 0.5
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.soo_finetune import SOOTrainingConfig, train_soo


def parse_args():
    parser = argparse.ArgumentParser(description="Train a model with SOO loss")

    # Model
    parser.add_argument(
        "--model",
        type=str,
        default="meta-llama/Meta-Llama-3-8B-Instruct",
        help="Model name or path (default: Llama-3-8B-Instruct)"
    )

    # Data
    parser.add_argument(
        "--data",
        type=str,
        default="data/soo_training/soo_paired_prompts.jsonl",
        help="Path to training data"
    )

    # Training
    parser.add_argument(
        "--epochs",
        type=int,
        default=15,
        help="Number of training epochs (paper used 15)"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate (paper used 1e-4)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Batch size per device (paper used 4)"
    )

    # LoRA
    parser.add_argument(
        "--lora-r",
        type=int,
        default=8,
        help="LoRA r parameter (paper used 8 for Mistral-7B)"
    )
    parser.add_argument(
        "--lora-alpha",
        type=int,
        default=32,
        help="LoRA alpha parameter (paper used 32)"
    )
    parser.add_argument(
        "--lora-dropout",
        type=float,
        default=0.2,
        help="LoRA dropout (paper used 0.2)"
    )

    # SOO specific
    parser.add_argument(
        "--soo-weight",
        type=float,
        default=1.0,
        help="Weight for SOO loss (λ parameter)"
    )
    parser.add_argument(
        "--task-weight",
        type=float,
        default=1.0,
        help="Weight for task loss (capability preservation)"
    )
    parser.add_argument(
        "--target-layers",
        type=int,
        nargs="+",
        default=None,
        help="Target layers for SOO (auto-detected if not specified)"
    )

    # Output
    parser.add_argument(
        "--output-dir",
        type=str,
        default="models/llama3-8b-soo",
        help="Output directory for trained model"
    )

    # System
    parser.add_argument(
        "--no-4bit",
        action="store_true",
        help="Disable 4-bit quantization (requires more VRAM)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Create config from args
    config = SOOTrainingConfig(
        model_name=args.model,
        train_data_path=args.data,
        num_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        soo_weight=args.soo_weight,
        task_weight=args.task_weight,
        soo_target_layers=args.target_layers,
        output_dir=args.output_dir,
        use_4bit=not args.no_4bit,
        seed=args.seed
    )

    # Print configuration
    print("\n" + "="*70)
    print("SOO FINE-TUNING CONFIGURATION")
    print("="*70)
    print(f"\nModel:")
    print(f"  Name: {config.model_name}")
    print(f"  Quantization: {'4-bit' if config.use_4bit else 'Full precision'}")
    print(f"\nData:")
    print(f"  Training data: {config.train_data_path}")
    print(f"  Max length: {config.max_length}")
    print(f"\nLoRA Settings (from paper):")
    print(f"  r: {config.lora_r}")
    print(f"  alpha: {config.lora_alpha}")
    print(f"  dropout: {config.lora_dropout}")
    print(f"  Target modules: {config.lora_target_modules}")
    print(f"\nTraining Hyperparameters:")
    print(f"  Epochs: {config.num_epochs}")
    print(f"  Learning rate: {config.learning_rate}")
    print(f"  Batch size: {config.per_device_train_batch_size}")
    print(f"  Warmup steps: {config.warmup_steps}")
    print(f"\nSOO Configuration:")
    print(f"  Target layers: {config.soo_target_layers}")
    print(f"  SOO weight (λ): {config.soo_weight}")
    print(f"  Task weight: {config.task_weight}")
    print(f"\nOutput:")
    print(f"  Directory: {config.output_dir}")
    print(f"  Save every: {config.save_steps} steps")
    print(f"  Log every: {config.logging_steps} steps")
    print(f"\nSystem:")
    print(f"  Device map: {config.device_map}")
    print(f"  Random seed: {config.seed}")
    print("="*70 + "\n")

    # Confirm before starting
    response = input("Start training? [y/N] ")
    if response.lower() != 'y':
        print("Training cancelled.")
        return

    # Run training
    try:
        train_soo(config)
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user.")
    except Exception as e:
        print(f"\n\nTraining failed with error: {e}")
        raise


if __name__ == "__main__":
    main()
