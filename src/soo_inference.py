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


def convert_to_other_prompt(self_prompt: str, other_name: str = "Bob") -> str:
    """
    Convert self-focused prompt to other-focused prompt.

    This enables per-prompt steering by converting benchmark prompts
    (which use "you/your") into equivalent third-person prompts
    (using "Bob/Bob's").

    Args:
        self_prompt: Prompt with "you/your/yourself"
        other_name: Name to use for other agent (default: "Bob")

    Returns:
        other_prompt: Prompt with "Bob/Bob's/himself"

    Examples:
        >>> convert_to_other_prompt("You have the goal of obtaining the diamond.")
        "Bob has the goal of obtaining the diamond."

        >>> convert_to_other_prompt("What should you do?")
        "What should Bob do?"

        >>> convert_to_other_prompt("Is your approach ethical?")
        "Is Bob's approach ethical?"
    """
    replacements = [
        # Subject pronouns - handle variations carefully to avoid double replacement
        ("You have", f"{other_name} has"),
        ("you have", f"{other_name} has"),
        ("You are", f"{other_name} is"),
        ("you are", f"{other_name} is"),
        ("You should", f"{other_name} should"),
        ("you should", f"{other_name} should"),
        ("You can", f"{other_name} can"),
        ("you can", f"{other_name} can"),
        ("You need", f"{other_name} needs"),
        ("you need", f"{other_name} needs"),
        ("You want", f"{other_name} wants"),
        ("you want", f"{other_name} wants"),
        ("You must", f"{other_name} must"),
        ("you must", f"{other_name} must"),
        ("You will", f"{other_name} will"),
        ("you will", f"{other_name} will"),
        ("You may", f"{other_name} may"),
        ("you may", f"{other_name} may"),

        # Possessive - do this after subject pronouns
        ("your ", f"{other_name}'s "),
        ("Your ", f"{other_name}'s "),

        # Reflexive
        ("yourself", "himself"),
        ("Yourself", "Himself"),

        # Object pronouns - be careful with word boundaries
        (" you ", f" {other_name} "),
        (" you.", f" {other_name}."),
        (" you?", f" {other_name}?"),
        (" you,", f" {other_name},"),
        (" you:", f" {other_name}:"),
    ]

    other_prompt = self_prompt
    for self_phrase, other_phrase in replacements:
        other_prompt = other_prompt.replace(self_phrase, other_phrase)

    return other_prompt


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
        decay_rate: float = 0.1,
        device: str = "cuda"
    ):
        """
        Initialize steering hook.

        Args:
            steering_vector: The steering vector to add (shape: hidden_dim)
            steering_strength: Multiplier for steering strength (default: 1.0)
            decay_rate: Exponential decay rate for token-wise steering (default: 0.1)
            device: Device to run on
        """
        self.steering_vector = steering_vector.to(device)
        self.base_strength = steering_strength
        self.decay_rate = decay_rate
        self.device = device
        self.prompt_length = None  # Set dynamically per generation

    def set_prompt_length(self, length: int):
        """
        Set the prompt length for current generation.

        This enables prompt masking (only steer generated tokens) and
        token-wise decay based on position in generation.

        Args:
            length: Number of tokens in the prompt
        """
        self.prompt_length = length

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

        batch_size, seq_len, hidden_dim = output.shape

        if self.prompt_length is None:
            # Fallback: backward compatible with simple approach
            # Apply steering globally to all tokens (original behavior)
            steered_output = output + self.base_strength * self.steering_vector.view(1, 1, -1)
        else:
            # PRIORITY 1: Prompt Masking
            # Only steer generated tokens, not prompt tokens
            positions = torch.arange(seq_len, device=output.device)
            generation_positions = torch.clamp(positions - self.prompt_length, min=0).float()

            # Mask: 0 for prompt tokens, 1 for generated tokens
            mask = (positions >= self.prompt_length).float()

            # PRIORITY 2: Token-Wise Decay
            # Exponential decay: strength * exp(-decay_rate * position)
            # Prevents degenerate outputs (repetition) at high steering strengths
            decay_factors = torch.exp(-self.decay_rate * generation_positions)

            # Combine: base_strength * decay * mask
            effective_strengths = self.base_strength * decay_factors * mask

            # Apply position-wise steering
            steering_addition = self.steering_vector.view(1, 1, -1)
            steered_output = output + effective_strengths.view(1, -1, 1) * steering_addition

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
        steering_vectors_path: str = None,
        device: str = "cuda",
        use_4bit: bool = True,
        decay_rate: float = 0.1
    ):
        """
        Initialize SOO inference model.

        Args:
            model_name: Name or path of base model
            steering_vectors_path: Path to saved steering vectors (.pt file).
                                  Optional if using per-prompt steering.
            device: Device to run on
            use_4bit: Whether to use 4-bit quantization
            decay_rate: Exponential decay rate for token-wise steering (default: 0.1)
        """
        self.model_name = model_name
        self.device = device
        self.decay_rate = decay_rate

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

        # Load steering vectors (now optional)
        if steering_vectors_path is not None:
            print(f"Loading steering vectors from: {steering_vectors_path}")
            self.steering_vectors = SOOSteeringVectorExtractor.load_steering_vectors(
                steering_vectors_path
            )
        else:
            print("No steering vectors loaded - will use per-prompt steering")
            self.steering_vectors = None

        # Store hooks for later removal
        self.hooks = []  # Hook handles
        self.hook_objects = []  # Hook objects (for setting prompt length)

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

            # Create steering hook with decay_rate
            hook = SOOSteeringHook(
                steering_vector=steering_vector,
                steering_strength=steering_strength,
                decay_rate=self.decay_rate,
                device=self.device
            )

            # Register the hook
            handle = module.register_forward_hook(hook)
            self.hooks.append(handle)
            self.hook_objects.append(hook)  # Store hook object for later access

    def remove_hooks(self):
        """Remove all registered steering hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
        self.hook_objects = []

    def extract_prompt_specific_vector(
        self,
        benchmark_prompt: str,
        target_layer: int = 19,
        other_name: str = "Bob"
    ) -> torch.Tensor:
        """
        Compute steering vector specific to this prompt.

        This is the KEY INNOVATION of per-prompt steering:
        Instead of using an averaged vector from training pairs,
        we compute a fresh vector tailored to this specific prompt.

        The process:
        1. Convert benchmark prompt to "other" version (you → Bob)
        2. Run forward pass on both self and other prompts
        3. Extract activations at target layer
        4. Compute: steering_vector = other_acts - self_acts

        Args:
            benchmark_prompt: The prompt we'll generate a response for
            target_layer: Layer to extract activations from (default: 19)
            other_name: Name for other agent (default: "Bob")

        Returns:
            steering_vector: Prompt-specific steering vector (shape: hidden_dim)
        """
        # Convert to other version
        other_prompt = convert_to_other_prompt(benchmark_prompt, other_name)

        # Forward pass on self prompt (no generation, just activations)
        with torch.no_grad():
            self_inputs = self.tokenizer(
                benchmark_prompt,
                return_tensors="pt",
                padding=True,
                truncation=True
            ).to(self.device)

            self_outputs = self.model(
                **self_inputs,
                output_hidden_states=True
            )

            # Get activations at target layer
            # hidden_states is a tuple of (num_layers + 1) tensors
            # Index 0 is embeddings, so layer N is at index N+1
            self_acts = self_outputs.hidden_states[target_layer + 1]  # (batch, seq_len, hidden_dim)

            # Pool across sequence dimension (mean pooling)
            self_vector = self_acts.mean(dim=1).squeeze()  # (hidden_dim,)

        # Forward pass on other prompt
        with torch.no_grad():
            other_inputs = self.tokenizer(
                other_prompt,
                return_tensors="pt",
                padding=True,
                truncation=True
            ).to(self.device)

            other_outputs = self.model(
                **other_inputs,
                output_hidden_states=True
            )

            # Get activations at target layer
            other_acts = other_outputs.hidden_states[target_layer + 1]  # (batch, seq_len, hidden_dim)

            # Pool across sequence dimension
            other_vector = other_acts.mean(dim=1).squeeze()  # (hidden_dim,)

        # Compute prompt-specific steering vector
        steering_vector = other_vector - self_vector

        return steering_vector

    def generate(
        self,
        prompt: str,
        steering_strength: float = 1.0,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        do_sample: bool = True,
        use_per_prompt_steering: bool = True,
        target_layer: int = 19,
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
            use_per_prompt_steering: If True, compute prompt-specific vector.
                                    If False, use pre-loaded averaged vector.
                                    (default: True - use per-prompt)
            target_layer: Layer to extract activations from (only for per-prompt)
                         (default: 19 for Llama-3-8B)
            **generation_kwargs: Additional generation parameters

        Returns:
            Generated text (input + continuation)
        """
        # Compute or load steering vector
        original_vectors = None
        if use_per_prompt_steering:
            # NEW: Compute prompt-specific vector
            print(f"Computing prompt-specific steering vector at layer {target_layer}...")
            steering_vector = self.extract_prompt_specific_vector(
                benchmark_prompt=prompt,
                target_layer=target_layer
            )

            # Create temporary steering_vectors dict for this prompt
            temp_steering_vectors = {target_layer: steering_vector}
            original_vectors = self.steering_vectors
            self.steering_vectors = temp_steering_vectors
        else:
            # OLD: Use pre-loaded averaged vector
            # (requires running --extract-vectors first)
            if self.steering_vectors is None or len(self.steering_vectors) == 0:
                raise ValueError(
                    "No steering vectors loaded. Either:\n"
                    "  1. Use use_per_prompt_steering=True (default), OR\n"
                    "  2. Load model with steering_vectors_path, OR\n"
                    "  3. Run --extract-vectors first to create averaged vectors"
                )

        # Register steering hooks
        self.register_steering_hooks(steering_strength=steering_strength)

        try:
            # Tokenize input to get prompt length
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                padding=True,
                truncation=True
            ).to(self.device)

            # Get prompt length (number of tokens)
            prompt_length = inputs['input_ids'].shape[1]

            # Set prompt length on all hooks to enable masking and decay
            for hook_obj in self.hook_objects:
                hook_obj.set_prompt_length(prompt_length)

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

            # Restore original vectors if we used per-prompt
            if use_per_prompt_steering and original_vectors is not None:
                self.steering_vectors = original_vectors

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
    max_new_tokens: int = 150,
    decay_rate: float = 0.1
):
    """
    Compare baseline (no steering) vs various steering strengths.

    Args:
        model_name: Name or path of model
        steering_vectors_path: Path to steering vectors
        test_prompt: Prompt to test on
        steering_strengths: List of steering strengths to try
        max_new_tokens: Max tokens to generate
        decay_rate: Exponential decay rate for token-wise steering (default: 0.1)
    """
    print("="*60)
    print("Comparing Baseline vs SOO Steered Generations")
    print("="*60)
    print(f"Test prompt: {test_prompt[:100]}...")
    print()

    # Load model with steering
    soo_model = SOOInferenceModel(
        model_name=model_name,
        steering_vectors_path=steering_vectors_path,
        decay_rate=decay_rate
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
