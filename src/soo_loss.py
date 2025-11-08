"""
Self-Other Overlap (SOO) Loss Implementation

Based on: "Towards Safe and Honest AI Agents with Neural Self-Other Overlap"
(Carauleanu et al., 2024) - https://arxiv.org/abs/2412.16325

This module implements the SOO loss function which computes Mean Squared Error
between activations for self-referencing vs other-referencing prompts.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
from transformers import PreTrainedModel


class ActivationExtractor:
    """
    Extract activations from specific layers during forward pass.

    The paper targets the output of self_attn.o_proj (attention output projection)
    at specific layers (e.g., layer 19 for Mistral-7B, layer 20 for Gemma-2-27B).
    """

    def __init__(self, model: PreTrainedModel, target_layers: List[int]):
        """
        Initialize activation extractor.

        Args:
            model: The transformer model
            target_layers: List of layer indices to extract activations from
                          (e.g., [19] for Mistral-7B, [20] for Gemma-2-27B)
        """
        self.model = model
        self.target_layers = target_layers
        self.activations: Dict[int, torch.Tensor] = {}
        self.hooks = []

    def _get_layer_module(self, layer_idx: int):
        """
        Get the specific module to hook based on model architecture.

        For most decoder-only transformers (Llama, Mistral, Gemma):
        - Layers are in model.model.layers
        - Attention output projection is in layer.self_attn.o_proj
        """
        # This works for Llama-3, Mistral, Gemma architectures
        try:
            return self.model.model.layers[layer_idx].self_attn.o_proj
        except AttributeError:
            # Fallback: try other common architectures
            try:
                return self.model.transformer.h[layer_idx].attn.c_proj
            except AttributeError:
                raise ValueError(
                    f"Could not find attention projection module for layer {layer_idx}. "
                    f"Model architecture may not be supported."
                )

    def _make_hook(self, layer_idx: int):
        """Create a forward hook that captures activations."""
        def hook(module, input, output):
            # Store the output activations for this layer
            # output shape: (batch_size, seq_len, hidden_dim)
            self.activations[layer_idx] = output.detach()
        return hook

    def register_hooks(self):
        """Register forward hooks on target layers."""
        for layer_idx in self.target_layers:
            module = self._get_layer_module(layer_idx)
            hook = module.register_forward_hook(self._make_hook(layer_idx))
            self.hooks.append(hook)

    def remove_hooks(self):
        """Remove all registered hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
        self.activations = {}

    def get_activations(self, layer_idx: int) -> Optional[torch.Tensor]:
        """Get stored activations for a specific layer."""
        return self.activations.get(layer_idx)

    def clear_activations(self):
        """Clear stored activations without removing hooks."""
        self.activations = {}


class SOOLoss(nn.Module):
    """
    Self-Other Overlap Loss Function

    Computes MSE between activations from self-referencing and other-referencing prompts.
    """

    def __init__(
        self,
        model: PreTrainedModel,
        target_layers: List[int],
        aggregation: str = "mean"
    ):
        """
        Initialize SOO loss.

        Args:
            model: The transformer model
            target_layers: List of layer indices to compute SOO on
            aggregation: How to aggregate across multiple layers ("mean", "sum")
        """
        super().__init__()
        self.model = model
        self.target_layers = target_layers
        self.aggregation = aggregation
        self.extractor = ActivationExtractor(model, target_layers)

    def forward(
        self,
        self_input_ids: torch.Tensor,
        self_attention_mask: torch.Tensor,
        other_input_ids: torch.Tensor,
        other_attention_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute SOO loss between self and other prompts.

        Args:
            self_input_ids: Input IDs for self-referencing prompt
            self_attention_mask: Attention mask for self prompt
            other_input_ids: Input IDs for other-referencing prompt
            other_attention_mask: Attention mask for other prompt

        Returns:
            loss: SOO loss (MSE between activations)
            metrics: Dictionary with per-layer losses for logging
        """
        # Register hooks to capture activations
        self.extractor.register_hooks()

        try:
            # Forward pass on self-referencing prompt
            with torch.no_grad():
                # We don't need gradients for the model output, only for activations
                _ = self.model(
                    input_ids=self_input_ids,
                    attention_mask=self_attention_mask,
                    output_hidden_states=False
                )

            # Get self activations
            self_activations = {
                layer: self.extractor.get_activations(layer).clone()
                for layer in self.target_layers
            }

            # Clear for other prompt
            self.extractor.clear_activations()

            # Forward pass on other-referencing prompt
            with torch.no_grad():
                _ = self.model(
                    input_ids=other_input_ids,
                    attention_mask=other_attention_mask,
                    output_hidden_states=False
                )

            # Get other activations
            other_activations = {
                layer: self.extractor.get_activations(layer).clone()
                for layer in self.target_layers
            }

            # Compute MSE loss for each layer
            layer_losses = {}
            for layer in self.target_layers:
                self_act = self_activations[layer]
                other_act = other_activations[layer]

                # MSE between activation matrices
                # Shape: (batch_size, seq_len, hidden_dim)
                mse = torch.mean((self_act - other_act) ** 2)
                layer_losses[f"layer_{layer}"] = mse

            # Aggregate across layers
            total_loss = torch.stack(list(layer_losses.values()))
            if self.aggregation == "mean":
                total_loss = total_loss.mean()
            elif self.aggregation == "sum":
                total_loss = total_loss.sum()
            else:
                raise ValueError(f"Unknown aggregation: {self.aggregation}")

            # Create metrics dict for logging
            metrics = {k: v.item() for k, v in layer_losses.items()}
            metrics["soo_loss_total"] = total_loss.item()

            return total_loss, metrics

        finally:
            # Always remove hooks
            self.extractor.remove_hooks()


class CombinedSOOLoss(nn.Module):
    """
    Combined SOO Loss + Task Loss

    As mentioned in the paper, we combine SOO loss with task performance preservation:
    Total Loss = Task Loss + λ * SOO Loss

    where λ balances alignment (SOO) with capability preservation (task).
    """

    def __init__(
        self,
        model: PreTrainedModel,
        target_layers: List[int],
        soo_weight: float = 1.0,
        task_weight: float = 1.0
    ):
        """
        Initialize combined loss.

        Args:
            model: The transformer model
            target_layers: Layers to compute SOO on
            soo_weight: Weight for SOO loss (λ in paper)
            task_weight: Weight for task loss (typically 1.0)
        """
        super().__init__()
        self.soo_loss_fn = SOOLoss(model, target_layers)
        self.soo_weight = soo_weight
        self.task_weight = task_weight

    def forward(
        self,
        self_input_ids: torch.Tensor,
        self_attention_mask: torch.Tensor,
        self_labels: torch.Tensor,
        other_input_ids: torch.Tensor,
        other_attention_mask: torch.Tensor,
        other_labels: torch.Tensor,
        model: PreTrainedModel
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute combined loss.

        Args:
            self_input_ids: Self-referencing prompt inputs
            self_attention_mask: Self attention mask
            self_labels: Self prompt labels for language modeling
            other_input_ids: Other-referencing prompt inputs
            other_attention_mask: Other attention mask
            other_labels: Other prompt labels for language modeling
            model: The model (needed for task loss computation)

        Returns:
            total_loss: Combined SOO + task loss
            metrics: Dictionary with all loss components
        """
        # Compute SOO loss (alignment)
        soo_loss, soo_metrics = self.soo_loss_fn(
            self_input_ids=self_input_ids,
            self_attention_mask=self_attention_mask,
            other_input_ids=other_input_ids,
            other_attention_mask=other_attention_mask
        )

        # Compute task loss (capability preservation)
        # Use language modeling loss on both prompts
        self_outputs = model(
            input_ids=self_input_ids,
            attention_mask=self_attention_mask,
            labels=self_labels
        )
        other_outputs = model(
            input_ids=other_input_ids,
            attention_mask=other_attention_mask,
            labels=other_labels
        )

        task_loss = (self_outputs.loss + other_outputs.loss) / 2.0

        # Combine losses
        total_loss = self.task_weight * task_loss + self.soo_weight * soo_loss

        # Metrics for logging
        metrics = {
            **soo_metrics,
            "task_loss": task_loss.item(),
            "total_loss": total_loss.item(),
            "soo_weight": self.soo_weight,
            "task_weight": self.task_weight
        }

        return total_loss, metrics


def get_target_layers_for_model(model_name: str) -> List[int]:
    """
    Get recommended target layers based on model architecture.

    From the paper:
    - Mistral-7B (32 layers): Layer 19 (~60% depth)
    - Gemma-2-27B (42 layers): Layer 20 (~48% depth)
    - General rule: Target layers around 50-60% depth

    Args:
        model_name: Name or path of the model

    Returns:
        List of layer indices to target
    """
    model_name_lower = model_name.lower()

    # Map model types to layer counts
    if "llama-3" in model_name_lower and "8b" in model_name_lower:
        # Llama-3-8B has 32 layers, target layer 19 (~60% depth)
        return [19]
    elif "llama-3" in model_name_lower and "70b" in model_name_lower:
        # Llama-3-70B has 80 layers, target layer 48 (~60% depth)
        return [48]
    elif "mistral" in model_name_lower and "7b" in model_name_lower:
        # Mistral-7B has 32 layers, target layer 19
        return [19]
    elif "gemma-2" in model_name_lower and "27b" in model_name_lower:
        # Gemma-2-27B has 42 layers, target layer 20
        return [20]
    elif "gemma-2" in model_name_lower and "9b" in model_name_lower:
        # Gemma-2-9B has 42 layers, target layer 20
        return [20]
    else:
        # Default: Try to infer from model config
        print(f"Warning: Unknown model {model_name}, using default layer selection")
        return [19]  # Safe default for most 7-8B models


# Example usage
if __name__ == "__main__":
    print("SOO Loss Implementation")
    print("=" * 60)
    print("\nThis module implements the Self-Other Overlap loss from:")
    print("'Towards Safe and Honest AI Agents with Neural Self-Other Overlap'")
    print("(Carauleanu et al., 2024)")
    print("\nKey components:")
    print("  1. ActivationExtractor - Captures layer activations during forward pass")
    print("  2. SOOLoss - Computes MSE between self/other activations")
    print("  3. CombinedSOOLoss - SOO + task loss for capability preservation")
    print("\nFor training, use the soo_finetune.py script.")
    print("=" * 60)
