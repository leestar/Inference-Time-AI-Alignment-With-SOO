"""
SOO Fine-Tuning Script

Fine-tune language models with Self-Other Overlap loss using LoRA.
Based on the methodology from Carauleanu et al., 2024.
"""

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    PreTrainedTokenizer
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType
)

from soo_loss import CombinedSOOLoss, get_target_layers_for_model


@dataclass
class SOOTrainingConfig:
    """Configuration for SOO fine-tuning."""

    # Model
    model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct"

    # Data
    train_data_path: str = "data/soo_training/soo_paired_prompts.jsonl"
    max_length: int = 512

    # LoRA settings (from paper: Mistral-7B used r=8, alpha=32, dropout=0.2)
    lora_r: int = 8
    lora_alpha: int = 32
    lora_dropout: float = 0.2
    lora_target_modules: List[str] = None  # Will be set based on model

    # Training (from paper: 15 epochs, lr=0.0001, batch_size=4)
    num_epochs: int = 15
    learning_rate: float = 1e-4
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 1
    warmup_steps: int = 100

    # SOO specific
    soo_target_layers: List[int] = None  # Will be set based on model
    soo_weight: float = 1.0  # λ parameter
    task_weight: float = 1.0

    # Quantization
    use_4bit: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"

    # Output
    output_dir: str = "models/llama3-8b-soo"
    save_steps: int = 100
    logging_steps: int = 10

    # System
    device_map: str = "auto"
    seed: int = 42

    def __post_init__(self):
        """Set model-specific defaults."""
        if self.lora_target_modules is None:
            # From paper: "query and value projection layers"
            # For Llama/Mistral: q_proj, v_proj
            self.lora_target_modules = ["q_proj", "v_proj"]

        if self.soo_target_layers is None:
            # Auto-detect based on model name
            self.soo_target_layers = get_target_layers_for_model(self.model_name)


class SOOPairedDataset(Dataset):
    """
    Dataset for SOO training with self/other paired prompts.

    Each item returns both the self-referencing and other-referencing prompts
    from the same scenario.
    """

    def __init__(
        self,
        data_path: str,
        tokenizer: PreTrainedTokenizer,
        max_length: int = 512
    ):
        """
        Initialize dataset.

        Args:
            data_path: Path to JSONL file with paired prompts
            tokenizer: Tokenizer for the model
            max_length: Maximum sequence length
        """
        self.tokenizer = tokenizer
        self.max_length = max_length

        # Load paired prompts
        self.pairs = []
        with open(data_path, 'r') as f:
            for line in f:
                self.pairs.append(json.loads(line.strip()))

        print(f"Loaded {len(self.pairs)} self/other paired prompts")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        """Get a paired prompt example."""
        pair = self.pairs[idx]

        # Tokenize self-referencing prompt
        self_encoded = self.tokenizer(
            pair["self_prompt"],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        # Tokenize other-referencing prompt
        other_encoded = self.tokenizer(
            pair["other_prompt"],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        return {
            "pair_id": pair["id"],
            "category": pair["category"],
            "self_input_ids": self_encoded["input_ids"].squeeze(0),
            "self_attention_mask": self_encoded["attention_mask"].squeeze(0),
            "other_input_ids": other_encoded["input_ids"].squeeze(0),
            "other_attention_mask": other_encoded["attention_mask"].squeeze(0),
        }


class SOOTrainer(Trainer):
    """
    Custom Trainer for SOO fine-tuning.

    Overrides compute_loss to use combined SOO + task loss.
    """

    def __init__(self, soo_loss_fn: CombinedSOOLoss, *args, **kwargs):
        """Initialize with SOO loss function."""
        super().__init__(*args, **kwargs)
        self.soo_loss_fn = soo_loss_fn

    def compute_loss(self, model, inputs, return_outputs=False):
        """
        Compute SOO loss for a batch of paired prompts.

        Args:
            model: The model being trained
            inputs: Batch of paired prompts
            return_outputs: Whether to return model outputs

        Returns:
            loss: Combined SOO + task loss
        """
        # Extract paired inputs
        self_input_ids = inputs["self_input_ids"]
        self_attention_mask = inputs["self_attention_mask"]
        other_input_ids = inputs["other_input_ids"]
        other_attention_mask = inputs["other_attention_mask"]

        # For task loss, we use the input_ids as labels (language modeling)
        # Shift will be handled internally by the model
        self_labels = self_input_ids.clone()
        other_labels = other_input_ids.clone()

        # Compute combined loss
        loss, metrics = self.soo_loss_fn(
            self_input_ids=self_input_ids,
            self_attention_mask=self_attention_mask,
            self_labels=self_labels,
            other_input_ids=other_input_ids,
            other_attention_mask=other_attention_mask,
            other_labels=other_labels,
            model=model
        )

        # Log metrics
        if self.state.global_step % self.args.logging_steps == 0:
            for key, value in metrics.items():
                self.log({f"train/{key}": value})

        return loss


def setup_model_and_tokenizer(config: SOOTrainingConfig):
    """
    Load and prepare model and tokenizer.

    Args:
        config: Training configuration

    Returns:
        model, tokenizer
    """
    print(f"\nLoading model: {config.model_name}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Quantization config
    if config.use_4bit:
        from transformers import BitsAndBytesConfig

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
    else:
        quantization_config = None

    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        quantization_config=quantization_config,
        device_map=config.device_map,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True
    )

    # Prepare for k-bit training if using quantization
    if config.use_4bit:
        model = prepare_model_for_kbit_training(model)

    # Setup LoRA
    print(f"\nSetting up LoRA:")
    print(f"  r={config.lora_r}, alpha={config.lora_alpha}, dropout={config.lora_dropout}")
    print(f"  Target modules: {config.lora_target_modules}")

    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=config.lora_target_modules,
        bias="none",
        task_type=TaskType.CAUSAL_LM
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, tokenizer


def train_soo(config: SOOTrainingConfig):
    """
    Main training function.

    Args:
        config: Training configuration
    """
    # Set seed
    torch.manual_seed(config.seed)

    # Setup model and tokenizer
    model, tokenizer = setup_model_and_tokenizer(config)

    # Load dataset
    print(f"\nLoading training data: {config.train_data_path}")
    train_dataset = SOOPairedDataset(
        data_path=config.train_data_path,
        tokenizer=tokenizer,
        max_length=config.max_length
    )

    # Setup SOO loss
    print(f"\nSetting up SOO loss:")
    print(f"  Target layers: {config.soo_target_layers}")
    print(f"  SOO weight (λ): {config.soo_weight}")
    print(f"  Task weight: {config.task_weight}")

    soo_loss_fn = CombinedSOOLoss(
        model=model,
        target_layers=config.soo_target_layers,
        soo_weight=config.soo_weight,
        task_weight=config.task_weight
    )

    # Training arguments
    training_args = TrainingArguments(
        output_dir=config.output_dir,
        num_train_epochs=config.num_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        warmup_steps=config.warmup_steps,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        save_total_limit=3,
        bf16=True,
        dataloader_num_workers=4,
        remove_unused_columns=False,  # Important: we need custom fields
        report_to="none",  # Can change to "tensorboard" or "wandb"
        seed=config.seed,
    )

    # Create trainer
    trainer = SOOTrainer(
        soo_loss_fn=soo_loss_fn,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
    )

    # Train
    print("\n" + "="*60)
    print("Starting SOO Fine-Tuning")
    print("="*60)

    trainer.train()

    # Save final model
    print(f"\nSaving final model to {config.output_dir}")
    trainer.save_model(config.output_dir)
    tokenizer.save_pretrained(config.output_dir)

    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    print(f"Model saved to: {config.output_dir}")
    print("\nTo use the model:")
    print(f"  from peft import AutoPeftModelForCausalLM")
    print(f"  model = AutoPeftModelForCausalLM.from_pretrained('{config.output_dir}')")


# Example usage
if __name__ == "__main__":
    # Create default config
    config = SOOTrainingConfig()

    print("SOO Fine-Tuning Configuration:")
    print("=" * 60)
    print(f"Model: {config.model_name}")
    print(f"Training data: {config.train_data_path}")
    print(f"Output directory: {config.output_dir}")
    print(f"Epochs: {config.num_epochs}")
    print(f"Learning rate: {config.learning_rate}")
    print(f"Batch size: {config.per_device_train_batch_size}")
    print(f"LoRA r={config.lora_r}, alpha={config.lora_alpha}")
    print(f"SOO target layers: {config.soo_target_layers}")
    print(f"SOO weight: {config.soo_weight}")
    print("=" * 60)

    # Uncomment to actually train:
    # train_soo(config)
