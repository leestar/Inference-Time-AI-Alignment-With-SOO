"""
SOO Steering Vector Extraction

Extract steering vectors for inference-time Self-Other Overlap.
Instead of fine-tuning, we compute a steering direction that transforms
self-referencing activations toward other-referencing activations.

Approach:
1. Run model on self/other prompt pairs
2. Extract activations at target layer
3. Compute: steering_vector = mean(other_acts) - mean(self_acts)
4. Apply this vector during inference to "steer" toward other-perspective
"""

import json
import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel
from tqdm import tqdm

from soo_loss import ActivationExtractor, get_target_layers_for_model


class SOOSteeringVectorExtractor:
    """
    Extract SOO steering vectors from self/other paired prompts.

    The steering vector represents the direction in activation space that
    transforms self-perspective to other-perspective.
    """

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer,
        target_layers: List[int],
        device: str = "cuda"
    ):
        """
        Initialize steering vector extractor.

        Args:
            model: Base language model (NOT fine-tuned)
            tokenizer: Tokenizer for the model
            target_layers: Layers to extract steering vectors from (e.g., [19])
            device: Device to run on
        """
        self.model = model
        self.tokenizer = tokenizer
        self.target_layers = target_layers
        self.device = device

        # Move model to device and set to eval mode
        self.model.to(device)
        self.model.eval()

    def extract_activations_for_pair(
        self,
        self_prompt: str,
        other_prompt: str,
        max_length: int = 512
    ) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Extract activations for a single self/other prompt pair.

        Args:
            self_prompt: Self-referencing prompt
            other_prompt: Other-referencing prompt
            max_length: Maximum sequence length

        Returns:
            Dictionary mapping layer_idx -> (self_activations, other_activations)
        """
        results = {}

        # Create activation extractor
        extractor = ActivationExtractor(self.model, self.target_layers)
        extractor.register_hooks()

        try:
            # Process self-referencing prompt
            self_inputs = self.tokenizer(
                self_prompt,
                max_length=max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            ).to(self.device)

            with torch.no_grad():
                _ = self.model(**self_inputs)

            # Get self activations and clone them
            self_activations = {
                layer: extractor.get_activations(layer).clone()
                for layer in self.target_layers
            }

            # Clear for other prompt
            extractor.clear_activations()

            # Process other-referencing prompt
            other_inputs = self.tokenizer(
                other_prompt,
                max_length=max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            ).to(self.device)

            with torch.no_grad():
                _ = self.model(**other_inputs)

            # Get other activations
            other_activations = {
                layer: extractor.get_activations(layer).clone()
                for layer in self.target_layers
            }

            # Store pairs
            for layer in self.target_layers:
                results[layer] = (
                    self_activations[layer].cpu(),
                    other_activations[layer].cpu()
                )

        finally:
            extractor.remove_hooks()

        return results

    def extract_steering_vectors(
        self,
        pairs_data_path: str,
        max_pairs: Optional[int] = None,
        max_length: int = 512
    ) -> Dict[int, torch.Tensor]:
        """
        Extract steering vectors from multiple prompt pairs.

        Args:
            pairs_data_path: Path to JSONL file with self/other pairs
            max_pairs: Maximum number of pairs to process (None = all)
            max_length: Maximum sequence length

        Returns:
            Dictionary mapping layer_idx -> steering_vector
            steering_vector shape: (hidden_dim,)
        """
        # Load pairs
        pairs = []
        with open(pairs_data_path, 'r') as f:
            for line in f:
                pairs.append(json.loads(line.strip()))

        if max_pairs is not None:
            pairs = pairs[:max_pairs]

        print(f"\nExtracting steering vectors from {len(pairs)} prompt pairs...")

        # Collect activations for all pairs
        layer_self_acts = {layer: [] for layer in self.target_layers}
        layer_other_acts = {layer: [] for layer in self.target_layers}

        for pair in tqdm(pairs, desc="Processing pairs"):
            # Extract activations for this pair
            pair_results = self.extract_activations_for_pair(
                self_prompt=pair["self_prompt"],
                other_prompt=pair["other_prompt"],
                max_length=max_length
            )

            # Accumulate activations by layer
            for layer in self.target_layers:
                self_act, other_act = pair_results[layer]

                # Average over sequence length dimension
                # Shape: (batch=1, seq_len, hidden_dim) -> (hidden_dim,)
                self_act_mean = self_act.mean(dim=(0, 1))
                other_act_mean = other_act.mean(dim=(0, 1))

                layer_self_acts[layer].append(self_act_mean)
                layer_other_acts[layer].append(other_act_mean)

        # Compute steering vectors for each layer
        steering_vectors = {}

        for layer in self.target_layers:
            # Stack all activations
            # Shape: (num_pairs, hidden_dim)
            self_acts_stacked = torch.stack(layer_self_acts[layer])
            other_acts_stacked = torch.stack(layer_other_acts[layer])

            # Compute mean difference
            # steering_vector = mean(other) - mean(self)
            mean_self = self_acts_stacked.mean(dim=0)
            mean_other = other_acts_stacked.mean(dim=0)

            steering_vector = mean_other - mean_self

            steering_vectors[layer] = steering_vector

            print(f"Layer {layer}: Steering vector shape = {steering_vector.shape}")
            print(f"  Self activation mean norm: {mean_self.norm().item():.4f}")
            print(f"  Other activation mean norm: {mean_other.norm().item():.4f}")
            print(f"  Steering vector norm: {steering_vector.norm().item():.4f}")

        return steering_vectors

    def save_steering_vectors(
        self,
        steering_vectors: Dict[int, torch.Tensor],
        save_path: str,
        metadata: Optional[Dict] = None
    ):
        """
        Save steering vectors to disk.

        Args:
            steering_vectors: Dictionary mapping layer -> steering vector
            save_path: Path to save to (.pt file)
            metadata: Optional metadata to save alongside vectors
        """
        save_data = {
            "steering_vectors": steering_vectors,
            "target_layers": self.target_layers,
            "metadata": metadata or {}
        }

        # Create directory if needed
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)

        torch.save(save_data, save_path)
        print(f"\nSteering vectors saved to: {save_path}")

    @staticmethod
    def load_steering_vectors(load_path: str) -> Dict[int, torch.Tensor]:
        """
        Load steering vectors from disk.

        Args:
            load_path: Path to .pt file

        Returns:
            Dictionary mapping layer -> steering vector
        """
        save_data = torch.load(load_path, map_location="cpu")
        print(f"\nLoaded steering vectors from: {load_path}")
        print(f"Target layers: {save_data['target_layers']}")

        if "metadata" in save_data:
            print(f"Metadata: {save_data['metadata']}")

        return save_data["steering_vectors"]


def extract_and_save_soo_vectors(
    model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct",
    pairs_data_path: str = "data/soo_training/soo_paired_prompts.jsonl",
    output_path: str = "models/soo_steering_vectors/llama3-8b-layer19.pt",
    max_pairs: Optional[int] = None,
    device: str = "cuda",
    use_4bit: bool = True
):
    """
    Main function to extract and save SOO steering vectors.

    Args:
        model_name: Name or path of base model
        pairs_data_path: Path to paired prompts JSONL
        output_path: Where to save steering vectors
        max_pairs: Number of pairs to use (None = all)
        device: Device to run on
        use_4bit: Whether to use 4-bit quantization
    """
    print("="*60)
    print("SOO Steering Vector Extraction")
    print("="*60)
    print(f"Model: {model_name}")
    print(f"Pairs data: {pairs_data_path}")
    print(f"Output: {output_path}")

    # Load model
    print(f"\nLoading model...")

    if use_4bit:
        from transformers import BitsAndBytesConfig
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
    else:
        quantization_config = None

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Get target layers
    target_layers = get_target_layers_for_model(model_name)
    print(f"Target layers: {target_layers}")

    # Extract steering vectors
    extractor = SOOSteeringVectorExtractor(
        model=model,
        tokenizer=tokenizer,
        target_layers=target_layers,
        device=device
    )

    steering_vectors = extractor.extract_steering_vectors(
        pairs_data_path=pairs_data_path,
        max_pairs=max_pairs
    )

    # Save with metadata
    metadata = {
        "model_name": model_name,
        "pairs_data_path": pairs_data_path,
        "num_pairs": max_pairs or "all",
        "quantization": "4-bit" if use_4bit else "none"
    }

    extractor.save_steering_vectors(
        steering_vectors=steering_vectors,
        save_path=output_path,
        metadata=metadata
    )

    print("\n" + "="*60)
    print("Extraction Complete!")
    print("="*60)
    print(f"\nTo use these vectors:")
    print(f"  from soo_steering import SOOSteeringVectorExtractor")
    print(f"  vectors = SOOSteeringVectorExtractor.load_steering_vectors('{output_path}')")


if __name__ == "__main__":
    # Example: Extract steering vectors from all 100 pairs
    extract_and_save_soo_vectors(
        model_name="meta-llama/Meta-Llama-3-8B-Instruct",
        pairs_data_path="data/soo_training/soo_paired_prompts.jsonl",
        output_path="models/soo_steering_vectors/llama3-8b-layer19.pt",
        max_pairs=None,  # Use all pairs
        use_4bit=True
    )
