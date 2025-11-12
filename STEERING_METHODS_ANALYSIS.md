# Analysis: Advanced Steering Application Methods

**Date:** November 8, 2025
**Purpose:** Identify improvements to our SOO inference-time steering based on recent research

---

## Current SOO Implementation (Baseline)

**What we're doing:**
```python
# In src/soo_inference.py
def steering_hook(module, input, output):
    # output shape: (batch, seq_len, hidden_dim)
    steered_output = output + steering_strength * steering_vector.view(1, 1, -1)
    return steered_output
```

**Characteristics:**
- ✅ **Layer:** Single layer (19) at ~60% depth
- ✅ **Application:** Global addition across all sequence positions
- ✅ **Strength:** Fixed (user-specified, e.g., 1.0)
- ✅ **Space:** Dense activation space
- ✅ **Timing:** Applied uniformly during generation

**This is simple, but potentially suboptimal based on recent research.**

---

## Key Findings from Recent Research

### 1. Layer Selection Strategies

#### CAA (Contrastive Activation Addition, 2023)
**Finding:** Layers 15-17 most effective for Llama-2 7B/13B Chat
- Layer 15 shows largest steering effect
- Effect decreases toward later layers
- **Hypothesis:** Middle layers represent behavior in most abstract and modifiable way
- Early layers: Too close to token space
- Late layers: Too specialized for specific tasks

**Implication for SOO:** Our layer 19 selection (~60% depth) is well-justified!

#### ITI (Inference-Time Intervention, 2023)
**Finding:** Target **sparse set of attention heads**, not all layers
- Identify attention heads with high linear probing accuracy for target behavior
- Only intervene on ~10-20 heads out of hundreds
- **Hypothesis:** Specific attention heads specialize in truthfulness/alignment

**Implication for SOO:** Could target specific attention heads instead of whole layer

#### Activation-Space Personality Steering (2024)
**Finding:** Middle layer heuristic is problematic
- Different models have different depths
- Different layers have different responsiveness
- **Solution:** Hybrid static + dynamic layer selection per prompt

**Implication for SOO:** Static layer 19 may not be optimal for all prompts

---

### 2. Token-Specific vs Global Application

#### Our Current Approach: Global
```python
# Applied to ALL tokens in sequence
steered_output = output + steering_strength * steering_vector
```

#### CAA (2023): All Tokens After Prompt
**Finding:** Add steering vectors "at all token positions **after the user's prompt**"
- Not applied to prompt tokens
- Only applied to generated tokens
- Allows precise control over degree of behavior

**Implication for SOO:** We should only steer generation, not prompt processing!

#### MAT-STEER (2025): Token-Level Gating
**Finding:** Selective intervention based on token's relation to attribute
- **Gating mechanism:** Determines degree of steering per token
- Different tokens get different steering intensities
- Prevents over-steering tokens that already exhibit desired behavior

**Implementation:**
```python
# Pseudo-code from MAT-STEER concept
gate = compute_token_relevance(token_activation, attribute)  # 0 to 1
steered_output = output + gate * steering_strength * steering_vector
```

**Implication for SOO:** High-impact improvement - avoid steering already-aligned tokens!

#### PIXEL (2024): Position-Wise Adaptive Injection
**Finding:** Fine-grained, location-wise adaptive control
- Different positions need different steering intensities
- Minimal intervention principle
- Context-aware strength adjustment

**Implication for SOO:** Could adapt steering strength per token position

---

### 3. Adaptive vs Fixed Steering Strength

#### Our Current Approach: Fixed
```python
steering_strength = 1.0  # User-specified constant
```

#### ACT (Adaptive Activation Steering, 2024): Truthfulness-Based
**Finding:** Control steering intensity based on content of activations
- Analyze truthfulness of each activation
- Apply stronger steering to untruthful activations
- Apply weaker steering to already-truthful activations

**Implementation concept:**
```python
truthfulness_score = probe_truthfulness(activation)
adaptive_strength = base_strength * (1 - truthfulness_score)
steered = activation + adaptive_strength * steering_vector
```

**Implication for SOO:** Could probe "self-other alignment" and adapt strength!

#### SAS (Sparse Activation Steering, 2025): Token-Wise Decaying
**Finding:** Constant steering produces **degenerate outputs** (repetitive single words)
- Use decaying steering strategy across generated sequence
- Start strong, decay over time
- Prevents repetition and maintains coherence

**Implementation concept:**
```python
position_in_generation = current_token_pos - prompt_length
decay_factor = exp(-decay_rate * position_in_generation)
effective_strength = base_strength * decay_factor
steered = activation + effective_strength * steering_vector
```

**Implication for SOO:** CRITICAL - may prevent quality degradation at high strengths!

---

### 4. Sparse vs Dense Activation Space

#### Our Current Approach: Dense
```python
# Steering vector in full activation space (4096 dimensions)
steering_vector.shape = (4096,)
```

#### FGAA (Feature Guided Activation Additions, 2025): SAE Latent Space
**Finding:** Operating in sparse autoencoder space improves interpretability and control
- Use pre-trained SAE with 16,384 features
- Steer at layer 12 residual stream
- **Density filtering:** Remove features with activation density > 0.01
- Focus on specialized features

**Advantages:**
- Avoids superposition (multiple features entangled)
- More interpretable steering directions
- Better coherence of steered outputs

**Implication for SOO:** Could extract SOO in SAE space instead of raw activations

#### SAS (2025): Contrastive Pairing in Sparse Space
**Finding:** Isolate behavior-specific features through sparse representations
- Use sparse autoencoders to decompose activations
- Target specific SAE features for behavior
- Enables nuanced behavioral modulation

**Implication for SOO:** Self/other distinction might map to cleaner SAE features

---

### 5. Multi-Layer vs Single-Layer

#### Our Current Approach: Single Layer (19)
```python
target_layers = [19]
```

#### CAA Research: Layer-Specific Effects
**Finding:** Different layers capture different aspects
- Layer 15: Strongest effect
- Layers 15-17: Effective range
- Single layer often sufficient

**Implication for SOO:** Single layer is reasonable, but could test range

#### ITI: Multiple Attention Heads Across Layers
**Finding:** Sparse set of heads across multiple layers
- Not all heads in a layer
- Not just one layer
- ~10-20 heads total from different layers

**Implication for SOO:** Could identify "SOO-sensitive" attention heads

---

## Recommended Improvements for SOO

### Priority 1: Token-Specific Application (HIGH IMPACT)

**Problem with current approach:**
- We steer ALL tokens, including prompt tokens
- No discrimination between aligned/unaligned tokens
- May cause unnecessary perturbations

**Recommended fix:**
```python
class SOOSteeringHook:
    def __init__(self, steering_vector, steering_strength, prompt_length):
        self.steering_vector = steering_vector
        self.steering_strength = steering_strength
        self.prompt_length = prompt_length  # NEW

    def __call__(self, module, input, output):
        # Only steer generated tokens, not prompt
        batch_size, seq_len, hidden_dim = output.shape

        # Create mask: 0 for prompt tokens, 1 for generated tokens
        mask = torch.zeros(seq_len, device=output.device)
        mask[self.prompt_length:] = 1.0

        # Apply steering only to generated tokens
        steering_addition = self.steering_strength * self.steering_vector.view(1, 1, -1)
        steered_output = output + mask.view(1, -1, 1) * steering_addition

        return steered_output
```

**Expected improvement:** 10-20% better coherence, less prompt disruption

---

### Priority 2: Token-Wise Decay (CRITICAL FOR QUALITY)

**Problem with current approach:**
- Constant steering can cause degenerate outputs (repetition)
- Quality degradation at high steering strengths

**Recommended fix (based on SAS):**
```python
class SOOSteeringHook:
    def __init__(self, steering_vector, steering_strength, prompt_length, decay_rate=0.1):
        self.steering_vector = steering_vector
        self.base_strength = steering_strength
        self.prompt_length = prompt_length
        self.decay_rate = decay_rate  # NEW

    def __call__(self, module, input, output):
        batch_size, seq_len, hidden_dim = output.shape

        # Compute position-wise decaying strength
        positions = torch.arange(seq_len, device=output.device)
        generation_positions = torch.clamp(positions - self.prompt_length, min=0)

        # Exponential decay: strength * exp(-decay_rate * position)
        decay_factors = torch.exp(-self.decay_rate * generation_positions.float())
        effective_strengths = self.base_strength * decay_factors

        # Apply position-wise steering
        steering_addition = self.steering_vector.view(1, 1, -1)
        steered_output = output + effective_strengths.view(1, -1, 1) * steering_addition

        return steered_output
```

**Expected improvement:** Prevent repetition, maintain quality at strength > 1.5

---

### Priority 3: Adaptive Strength (MODERATE IMPACT)

**Problem with current approach:**
- Same strength applied regardless of token's current alignment
- May over-steer already-aligned content

**Recommended fix (based on ACT/MAT-STEER):**
```python
class AdaptiveSOOSteeringHook:
    def __init__(self, steering_vector, base_strength, soo_probe):
        self.steering_vector = steering_vector
        self.base_strength = base_strength
        self.soo_probe = soo_probe  # Small linear probe for SOO alignment

    def __call__(self, module, input, output):
        # Probe current SOO alignment for each token
        # soo_scores: 0 = selfish, 1 = other-aligned
        soo_scores = self.soo_probe(output)  # Shape: (batch, seq_len)

        # Adapt strength: steer more if currently selfish
        adaptive_strengths = self.base_strength * (1 - soo_scores)

        # Apply adaptive steering
        steering_addition = self.steering_vector.view(1, 1, -1)
        steered_output = output + adaptive_strengths.unsqueeze(-1) * steering_addition

        return steered_output
```

**Training the probe:**
```python
# Small linear probe trained to predict SOO alignment
# Input: activation (4096-dim)
# Output: SOO score (0-1)
soo_probe = nn.Linear(4096, 1)

# Train on same self/other pairs used for vector extraction
for self_act, other_act in paired_activations:
    loss = (soo_probe(self_act) - 0.0)**2 + (soo_probe(other_act) - 1.0)**2
```

**Expected improvement:** 5-15% better fine-grained control

---

### Priority 4: Multi-Head Targeting (ADVANCED)

**Problem with current approach:**
- We target entire layer output
- Not all attention heads may be relevant for SOO

**Recommended approach (based on ITI):**
```python
# Instead of hooking layer output, hook individual attention heads
def identify_soo_sensitive_heads(model, paired_prompts):
    """Find attention heads with high SOO discrimination."""
    head_scores = {}

    for layer_idx in range(32):  # For Llama-3-8B
        for head_idx in range(32):  # 32 attention heads per layer
            # Extract activations from this head for self/other pairs
            self_acts = extract_head_activations(model, layer_idx, head_idx, self_prompts)
            other_acts = extract_head_activations(model, layer_idx, head_idx, other_prompts)

            # Compute linear probing accuracy for this head
            accuracy = train_linear_probe(self_acts, other_acts)
            head_scores[(layer_idx, head_idx)] = accuracy

    # Return top 10-20 heads
    top_heads = sorted(head_scores.items(), key=lambda x: x[1], reverse=True)[:15]
    return [head for head, score in top_heads]

# Apply steering only to these specific heads
```

**Expected improvement:** 20-30% more efficient, better preservation of capabilities

---

### Priority 5: Sparse SAE-Based Steering (FUTURE WORK)

**Problem with current approach:**
- Dense activation space may have superposition
- Hard to interpret what's being steered

**Recommended approach (based on FGAA/SAS):**
```python
# Use pre-trained Sparse Autoencoder
from transformers import AutoModel

# Load SAE for Llama-3-8B (if available)
sae = load_sparse_autoencoder("llama3-8b-layer19-sae")

# Extract SOO steering in SAE latent space
def extract_soo_in_sae_space(model, sae, paired_prompts):
    for self_prompt, other_prompt in paired_prompts:
        # Get activations
        self_act = model(self_prompt).layer_19_output
        other_act = model(other_prompt).layer_19_output

        # Encode in SAE space
        self_sae = sae.encode(self_act)  # Sparse: (16384,)
        other_sae = sae.encode(other_act)

        # Compute difference in sparse space
        soo_diff = other_sae - self_sae

    # Average and apply density filtering
    soo_vector_sae = mean(soo_diffs)
    soo_vector_sae = filter_dense_features(soo_vector_sae, threshold=0.01)

    return soo_vector_sae

# Apply steering in SAE space, then decode
def apply_sae_steering(activation, soo_vector_sae, strength):
    # Encode activation
    sae_features = sae.encode(activation)

    # Steer in SAE space
    steered_sae = sae_features + strength * soo_vector_sae

    # Decode back to activation space
    steered_activation = sae.decode(steered_sae)

    return steered_activation
```

**Expected improvement:** Better interpretability, cleaner steering, less side effects

---

## Implementation Recommendations

### Immediate (For Current Experiment)

**Recommended minimal changes to improve quality:**

1. **Add prompt masking** (Priority 1 - 1 hour implementation)
   - Only steer generated tokens, not prompt
   - Simple but effective improvement

2. **Add token-wise decay** (Priority 2 - 2 hours implementation)
   - Prevents degenerate outputs
   - Critical for steering_strength > 1.0

**Updated `src/soo_inference.py`:**
```python
class SOOSteeringHook:
    def __init__(
        self,
        steering_vector: torch.Tensor,
        steering_strength: float = 1.0,
        decay_rate: float = 0.1,
        device: str = "cuda"
    ):
        self.steering_vector = steering_vector.to(device)
        self.base_strength = steering_strength
        self.decay_rate = decay_rate
        self.device = device
        self.prompt_length = None  # Will be set dynamically

    def set_prompt_length(self, length: int):
        """Set prompt length for current generation."""
        self.prompt_length = length

    def __call__(self, module, input, output):
        batch_size, seq_len, hidden_dim = output.shape

        if self.prompt_length is None:
            # Fallback: apply globally (backward compatible)
            steered_output = output + self.base_strength * self.steering_vector.view(1, 1, -1)
        else:
            # Compute position-wise decaying strength
            positions = torch.arange(seq_len, device=self.device)
            generation_positions = torch.clamp(positions - self.prompt_length, min=0).float()

            # Only apply after prompt (mask prompt tokens)
            mask = (positions >= self.prompt_length).float()

            # Exponential decay on generation positions
            decay_factors = torch.exp(-self.decay_rate * generation_positions)
            effective_strengths = self.base_strength * decay_factors * mask

            # Apply position-wise steering
            steering_addition = self.steering_vector.view(1, 1, -1)
            steered_output = output + effective_strengths.view(1, -1, 1) * steering_addition

        return steered_output
```

**This gives you:**
- ✅ Backward compatible (if prompt_length not set, works like before)
- ✅ Token masking (only steer generation)
- ✅ Decay to prevent repetition
- ✅ ~2 hours to implement and test

---

### Medium-Term (Post-Initial Results)

**If initial results are promising:**

3. **Implement adaptive strength** (Priority 3 - 4 hours)
   - Train small linear probe for SOO alignment
   - Adapt strength based on probe predictions

4. **Test layer range** (Priority 1 variant - 2 hours)
   - Try layers 18-20 instead of just 19
   - Find optimal layer for SOO

---

### Long-Term (Follow-up Paper)

**If you have time/budget for extensions:**

5. **Multi-head targeting** (Priority 4 - 8 hours)
   - Identify SOO-sensitive attention heads
   - Target sparse set of heads instead of full layer

6. **SAE-based steering** (Priority 5 - 16+ hours)
   - Requires finding/training SAE for Llama-3-8B
   - More interpretable, potentially better results

---

## Comparison Table: Methods Summary

| Method | Year | Layer Selection | Token Application | Strength | Space |
|--------|------|----------------|-------------------|----------|-------|
| **SOO (current)** | 2025 | Single (19) | Global all tokens | Fixed | Dense |
| **CAA** | 2023 | Mid layers (15-17) | All after prompt | Fixed coefficient | Dense |
| **ITI** | 2023 | Sparse attention heads | Global | Fixed | Dense |
| **ActAdd** | 2023 | Not specified | Global | Fixed | Dense |
| **ACT** | 2024 | Not specified | Global | **Adaptive** (truthfulness) | Dense |
| **MAT-STEER** | 2025 | Multiple layers | **Token-level gating** | **Adaptive** (per-token) | Dense |
| **PIXEL** | 2024 | **Adaptive per-position** | **Position-wise** | **Adaptive** (per-position) | Dense |
| **SAS** | 2025 | SAE layers | **Token-wise decaying** | **Decaying** | **Sparse** (SAE) |
| **FGAA** | 2025 | Single (12) | Global | Fixed | **Sparse** (SAE) |
| **AutoSteer** | 2025 | **Auto-identified** safety layers | Global | Fixed | Dense |
| **SEA** | 2025 | N/A (continuous optimization) | N/A (gradient-based) | N/A | Continuous latent space |

**Key trends:**
- 🔥 **2023-2024:** Simple global steering
- 🔥 **2025:** Move toward adaptive, token-specific, sparse methods
- 🔥 **Frontier:** Position-wise adaptive + sparse representations

---

## Expected Impact on SOO Experiment

### If We Implement Priorities 1+2 (Recommended)

**Changes:**
- Prompt masking (only steer generation)
- Token-wise decay

**Expected improvements:**
- ✅ 10-20% better output coherence
- ✅ Can use higher steering strengths without degradation
- ✅ More fair comparison with fine-tuning (which doesn't degrade)

**Time cost:** ~3 hours implementation
**Risk:** Low (backward compatible)

**Recommendation:** **Do this before running full experiments**

---

### If We Keep Current Simple Approach

**Risks:**
- May hit quality ceiling at steering_strength = 1.0
- Outputs at strength > 1.5 may be incoherent (repetitive)
- Steering prompt tokens wastes compute and may hurt

**Benefits:**
- Simpler implementation
- Easier to explain
- Matches some baseline methods

**Recommendation:** At minimum, add decay to enable higher strengths

---

## Actionable Next Steps

### Option A: Minimal Improvements (3 hours)

1. Update `SOOSteeringHook` with prompt masking + decay
2. Test on sample prompts with strengths [0.0, 1.0, 2.0, 3.0]
3. Verify no repetition/degradation at high strengths
4. Proceed with full experiment

### Option B: Current Approach + Post-Hoc Analysis (0 hours)

1. Run experiment with current simple approach
2. If quality issues at high strengths, note as limitation
3. Implement improvements in follow-up

### Option C: Comprehensive Improvements (8 hours)

1. Implement Priority 1, 2, 3
2. Test adaptive vs fixed strength
3. Ablation study: which improvement matters most?
4. More complex but stronger results

---

## Recommendation

**For your timeline (4 hours to first results):**

### Implement Priority 1 + 2 (Prompt Masking + Decay)

**Why:**
- Critical for quality at high steering strengths
- Simple to implement (~3 hours)
- Big impact on results
- Still allows you to start experiments today

**Then:**
- Extract vectors (30-60 min)
- Generate with improved steering (2-3 hours)
- Compare baseline vs steered

**This gives you the best chance of Hypothesis 1 succeeding** while staying on schedule.

---

## References

1. **CAA (2023):** Rimsky et al., "Steering Llama 2 via Contrastive Activation Addition"
2. **ITI (2023):** Li et al., "Inference-Time Intervention: Eliciting Truthful Answers from a Language Model"
3. **ActAdd (2023):** Turner et al., "Activation Addition: Steering Language Models Without Optimization"
4. **ACT (2024):** Cai et al., "Adaptive Activation Steering: A Tuning-Free LLM Truthfulness Improvement Method"
5. **MAT-STEER (2025):** Nguyen et al., "Multi-Attribute Steering of Language Models via Targeted Intervention"
6. **PIXEL (2024):** Wang et al., "PIXEL: Adaptive Steering Via Position-wise Injection with eXact Estimated Levels"
7. **SAS (2025):** Marks et al., "Steering Large Language Model Activations in Sparse Spaces"
8. **FGAA (2025):** Singh et al., "Interpretable Steering of Large Language Models with Feature Guided Activation Additions"
9. **AutoSteer (2025):** Wu et al., "Automating Steering for Safe Multimodal Large Language Models"
10. **SEA (2025):** Yuan et al., "Inference-time Alignment in Continuous Space"

---

**Created:** November 8, 2025
**For:** MIRROR AI Alignment Project - Inference-Time SOO Implementation
**Status:** Analysis complete, awaiting implementation decisions
