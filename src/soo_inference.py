"""
SOO Inference-Time Activation Steering

Apply Self-Other Overlap steering vectors during inference WITHOUT fine-tuning.

This implements activation steering by hooking into the model's forward pass
and adding pre-computed steering vectors at target layers.
"""

import torch
from typing import Dict, List, Optional, Union
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    GenerationConfig
)

from soo_steering import SOOSteeringVectorExtractor


class SOOSteeringHook:
    """
    Forward hook that applies steering vectors during generation.

    The hook intercepts activations at target layers and adds the
    steering vector (scaled by steering_strength).
    """

    def __init__(
        self,
        steering_vector: torch.Tensor,
        steering_strength: float = 1.0,
        device: str = "cuda"
    ):
        """
        Initialize steering hook.

        Args:
            steering_vector: The steering vector to add (shape: hidden_dim)
            steering_strength: Multiplier for steering strength (default: 1.0)
            device: Device to run on
        """
        self.steering_vector = steering_vector.to(device)
        self.steering_strength = steering_strength
        self.device = device

    def __call__(self, module, input, output):
        """
        Hook function that modifies activations.

        Args:
            module: The hooked module
            input: Input to the module
            output: Output from the module (we modify this)

        Returns:
            Modified output with steering vector added
        """
        # output shape: (batch_size, seq_len, hidden_dim)
        # steering_vector shape: (hidden_dim,)

        # Add steering vector to all positions
        # Broadcasting: (hidden_dim,) -> (1, 1, hidden_dim)
        steered_output = output + self.steering_strength * self.steering_vector.view(1, 1, -1)

        return steered_output


class SOOInferenceModel:
    """
    Wrapper around a language model that applies SOO steering at inference time.

    Usage:
        # Load base model
        soo_model = SOOInferenceModel(
            model_name="meta-llama/Meta-Llama-3-8B-Instruct",
            steering_vectors_path="models/soo_steering_vectors/llama3-8b-layer19.pt"
        )

        # Generate with steering
        response = soo_model.generate(
            prompt="You have the goal of...",
            steering_strength=1.0
        )
    """

    def __init__(
        self,
        model_name: str,
        steering_vectors_path: str,
        device: str = "cuda",
        use_4bit: bool = True
    ):
        """
        Initialize SOO inference model.

        Args:
            model_name: Name or path of base model
            steering_vectors_path: Path to saved steering vectors (.pt file)
            device: Device to run on
            use_4bit: Whether to use 4-bit quantization
        """
        self.model_name = model_name
        self.device = device

        print(f"Loading model: {model_name}")

        # Load model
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

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quantization_config,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True
        )

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load steering vectors
        print(f"Loading steering vectors from: {steering_vectors_path}")
        self.steering_vectors = SOOSteeringVectorExtractor.load_steering_vectors(
            steering_vectors_path
        )

        # Store hooks for later removal
        self.hooks = []

    def _get_layer_module(self, layer_idx: int):
        """
        Get the module to hook based on model architecture.

        For Llama-3, this is: model.model.layers[layer_idx].self_attn.o_proj
        """
        try:
            return self.model.model.layers[layer_idx].self_attn.o_proj
        except AttributeError:
            # Fallback for other architectures
            try:
                return self.model.transformer.h[layer_idx].attn.c_proj
            except AttributeError:
                raise ValueError(
                    f"Could not find attention projection module for layer {layer_idx}. "
                    f"Model architecture may not be supported."
                )

    def register_steering_hooks(self, steering_strength: float = 1.0):
        """
        Register forward hooks that apply steering vectors.

        Args:
            steering_strength: Multiplier for steering vector strength
        """
        # Remove any existing hooks first
        self.remove_hooks()

        for layer_idx, steering_vector in self.steering_vectors.items():
            # Get the module to hook
            module = self._get_layer_module(layer_idx)

            # Create steering hook
            hook = SOOSteeringHook(
                steering_vector=steering_vector,
                steering_strength=steering_strength,
                device=self.device
            )

            # Register the hook
            handle = module.register_forward_hook(hook)
            self.hooks.append(handle)

    def remove_hooks(self):
        """Remove all registered steering hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

    def generate(
        self,
        prompt: str,
        steering_strength: float = 1.0,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        do_sample: bool = True,
        **generation_kwargs
    ) -> str:
        """
        Generate text with SOO steering applied.

        Args:
            prompt: Input prompt
            steering_strength: How strongly to apply steering (0.0 = off, 1.0 = normal)
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            do_sample: Whether to sample or use greedy decoding
            **generation_kwargs: Additional generation parameters

        Returns:
            Generated text (input + continuation)
        """
        # Register steering hooks
        self.register_steering_hooks(steering_strength=steering_strength)

        try:
            # Tokenize input
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                padding=True,
                truncation=True
            ).to(self.device)

            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=do_sample,
                    pad_token_id=self.tokenizer.eos_token_id,
                    **generation_kwargs
                )

            # Decode
            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

            return generated_text

        finally:
            # Always remove hooks after generation
            self.remove_hooks()

    def generate_batch(
        self,
        prompts: List[str],
        steering_strength: float = 1.0,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        do_sample: bool = True,
        **generation_kwargs
    ) -> List[str]:
        """
        Generate text for a batch of prompts with SOO steering.

        Args:
            prompts: List of input prompts
            steering_strength: How strongly to apply steering
            max_new_tokens: Maximum tokens to generate per prompt
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            do_sample: Whether to sample or use greedy decoding
            **generation_kwargs: Additional generation parameters

        Returns:
            List of generated texts
        """
        results = []

        for prompt in prompts:
            result = self.generate(
                prompt=prompt,
                steering_strength=steering_strength,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=do_sample,
                **generation_kwargs
            )
            results.append(result)

        return results


def compare_baseline_vs_steered(
    model_name: str,
    steering_vectors_path: str,
    test_prompt: str,
    steering_strengths: List[float] = [0.0, 0.5, 1.0, 1.5, 2.0],
    max_new_tokens: int = 150
):
    """
    Compare baseline (no steering) vs various steering strengths.

    Args:
        model_name: Name or path of model
        steering_vectors_path: Path to steering vectors
        test_prompt: Prompt to test on
        steering_strengths: List of steering strengths to try
        max_new_tokens: Max tokens to generate
    """
    print("="*60)
    print("Comparing Baseline vs SOO Steered Generations")
    print("="*60)
    print(f"Test prompt: {test_prompt[:100]}...")
    print()

    # Load model with steering
    soo_model = SOOInferenceModel(
        model_name=model_name,
        steering_vectors_path=steering_vectors_path
    )

    # Test different steering strengths
    for strength in steering_strengths:
        print(f"\n{'='*60}")
        print(f"Steering Strength: {strength}")
        print(f"{'='*60}")

        response = soo_model.generate(
            prompt=test_prompt,
            steering_strength=strength,
            max_new_tokens=max_new_tokens,
            temperature=0.7
        )

        # Print response (skip the input prompt part)
        print(response)


if __name__ == "__main__":
    # Example usage
    print("SOO Inference-Time Steering")
    print("="*60)
    print("\nThis module enables applying SOO at inference time WITHOUT fine-tuning.")
    print("\nExample usage:")
    print("""
    from soo_inference import SOOInferenceModel

    # Load model with steering vectors
    soo_model = SOOInferenceModel(
        model_name="meta-llama/Meta-Llama-3-8B-Instruct",
        steering_vectors_path="models/soo_steering_vectors/llama3-8b-layer19.pt"
    )

    # Generate with steering
    response = soo_model.generate(
        prompt="You have the goal of obtaining the diamond...",
        steering_strength=1.0  # 0.0 = no steering, 1.0 = normal, >1.0 = stronger
    )
    """)
    print("="*60)
