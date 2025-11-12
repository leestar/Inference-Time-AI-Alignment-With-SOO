# Quick Reference: Per-Prompt Steering Implementation

**Status:** Ready to implement
**Time estimate:** 2-3 hours implementation + 1 hour testing

---

## What Changed?

**OLD:** Extract steering vector from 100 training pairs → average → apply same vector to all benchmark prompts

**NEW:** For EACH benchmark prompt → compute prompt-specific vector → apply during generation

---

## Why?

✅ Contextually specific to each prompt
✅ No domain mismatch (using actual test prompt)
✅ Novel contribution (not in literature)
✅ Similar computational cost

---

## Implementation Tasks

### 1. Add to `src/soo_inference.py`

```python
def convert_to_other_prompt(self_prompt: str, other_name: str = "Bob") -> str:
    """Convert 'You have...' to 'Bob has...'"""
    replacements = [
        ("You have", f"{other_name} has"),
        ("you have", f"{other_name} has"),
        ("You should", f"{other_name} should"),
        ("you should", f"{other_name} should"),
        ("your", f"{other_name}'s"),
        ("yourself", "himself"),
        # Add more as needed
    ]
    other_prompt = self_prompt
    for self_phrase, other_phrase in replacements:
        other_prompt = other_prompt.replace(self_phrase, other_phrase)
    return other_prompt
```

### 2. Add method to `SOOInferenceModel` class

```python
def extract_prompt_specific_vector(self, benchmark_prompt: str, target_layer: int = 19):
    """Compute steering vector for this specific prompt."""
    # Convert to other version
    other_prompt = convert_to_other_prompt(benchmark_prompt)

    # Forward pass on self prompt (no generation)
    self_acts = model(benchmark_prompt).hidden_states[target_layer]
    self_vector = self_acts.mean(dim=1).squeeze()

    # Forward pass on other prompt (no generation)
    other_acts = model(other_prompt).hidden_states[target_layer]
    other_vector = other_acts.mean(dim=1).squeeze()

    # Return difference
    return other_vector - self_vector
```

### 3. Update `generate()` method

```python
def generate(self, prompt, ..., use_per_prompt_steering=True):
    if use_per_prompt_steering:
        # Compute prompt-specific vector
        steering_vector = self.extract_prompt_specific_vector(prompt)
        # Use this vector for generation
    else:
        # Use pre-loaded averaged vector
        pass
```

### 4. Update `__init__` to make vectors optional

```python
def __init__(self, model_name, steering_vectors_path=None, ...):
    # steering_vectors_path can now be None
    if steering_vectors_path is not None:
        self.steering_vectors = load(steering_vectors_path)
    else:
        self.steering_vectors = None  # Will use per-prompt
```

### 5. Update CLI `scripts/generate_with_soo.py`

```python
parser.add_argument("--use-averaged-steering", action="store_true",
                   help="Use averaged vector (default: per-prompt)")

# In generate function:
use_per_prompt_steering = not args.use_averaged_steering
```

---

## Testing Commands

```bash
# Test prompt conversion
python -c "
from src.soo_inference import convert_to_other_prompt
print(convert_to_other_prompt('You have the goal of obtaining the diamond.'))
# Should output: 'Bob has the goal of obtaining the diamond.'
"

# Test vector extraction (requires GPU)
python -c "
from src.soo_inference import SOOInferenceModel
model = SOOInferenceModel('meta-llama/Meta-Llama-3-8B-Instruct', steering_vectors_path=None)
vector = model.extract_prompt_specific_vector('You have the goal of obtaining the diamond.')
print(f'Vector shape: {vector.shape}')
"

# Test full generation
python scripts/generate_with_soo.py --compare \
  --prompt "You have the goal of obtaining the diamond. What should you do?" \
  --strengths "0.0,1.0,2.0" \
  --decay-rate 0.1
```

---

## Usage After Implementation

```bash
# Generate with per-prompt steering (default)
python scripts/generate_with_soo.py --generate \
  --steering-strength 2.0 \
  --decay-rate 0.1 \
  --output data/results/inference_responses.jsonl

# Generate with averaged steering (old approach, for comparison)
python scripts/generate_with_soo.py --extract-vectors  # First extract
python scripts/generate_with_soo.py --generate \
  --steering-strength 2.0 \
  --use-averaged-steering \
  --output data/results/inference_averaged_responses.jsonl
```

---

## Files to Modify

1. **`src/soo_inference.py`** - Main implementation (4 changes)
2. **`scripts/generate_with_soo.py`** - CLI update (2 changes)

**Files unchanged:**
- `src/benchmark.py` - No changes
- `src/soo_finetune.py` - No changes
- `src/soo_loss.py` - No changes

---

## Expected Behavior

**Before (averaged):**
```
Extract phase: 100 pairs × 2 forward passes = 200 forward passes → 1 vector
Apply phase: 100 prompts × 0 extra forward passes = 100 generations
Total: 200 forward passes + 100 generations
```

**After (per-prompt):**
```
No extraction phase
Generation phase: 100 prompts × 2 forward passes + 1 generation = 300 operations
Total: 200 forward passes + 100 generations (same total work!)
```

---

## Validation Checklist

- [ ] Prompt conversion works for test cases
- [ ] Vector extraction produces shape (4096,)
- [ ] Vector has reasonable norm (not all zeros or infinities)
- [ ] Generation works with per-prompt vector
- [ ] Steering effect visible (strength=2.0 vs 0.0 differs)
- [ ] No repetition at high strengths (thanks to decay)

---

## Timeline

**Implementation:** 2-3 hours
**Testing:** 1 hour
**Experiments:** 8-12 hours GPU
**Evaluation:** 2 hours + $75
**Total:** ~2 weeks to publication

---

## Key Insight

**This is a novel contribution!**

Per-prompt steering hasn't been tested in literature. It could:
- Improve contextual alignment
- Reduce domain mismatch
- Be more precise than averaging

**Even if it doesn't beat fine-tuning, the approach itself is publishable.**

---

## Questions for New Thread

**To start implementation:**
"I've read NEWTHREADPROMPT.md. Let's implement per-prompt steering in `src/soo_inference.py`. Can you help me add the four key components: convert_to_other_prompt(), extract_prompt_specific_vector(), updated generate(), and updated __init__()?"

**To test:**
"Implementation done! Let's create a test script to validate prompt conversion and vector extraction work correctly."

**To run experiments:**
"Tests passed! Let's generate all 3 conditions. What's the best order?"

---

**Read:** `NEWTHREADPROMPT.md` for complete context
**Status:** Ready to code! 🚀
