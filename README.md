# MIRROR: AI Alignment via Self-Other Overlap

**Testing whether inference-time Self-Other Overlap beats fine-tuning for AI alignment**

---

## Quick Start

**New to this project?** Start here:

1. **Read the framework:** [mirror-alignment-proposal.md](mirror-alignment-proposal.md) - Core MIRROR alignment framework
2. **Read the experimental design:** [mirror-experimental-design.md](mirror-experimental-design.md) - Research methodology
3. **Run experiments:** [RTX4090_QUICK_START.md](RTX4090_QUICK_START.md) - Quick start checklist for GPU

**Continuing work on RTX 4090?**
- Read [NEWTHREADPROMPT_OTHER_COMPUTER.md](NEWTHREADPROMPT_OTHER_COMPUTER.md) for complete context and next steps

---

## What This Project Does

Tests whether **inference-time activation steering** can align LLM behavior better than fine-tuning, using Self-Other Overlap (SOO) - inspired by mirror neurons in neuroscience.

### Research Questions

**Hypothesis 1:** Does inference-time SOO ≥ Fine-tuned SOO?
- Compares activation steering vs weight updates
- Tests flexibility of inference-time intervention

**Hypothesis 1b:** Does per-prompt steering ≥ Averaged steering?
- **Novel contribution:** Computes fresh steering vectors for each specific prompt
- Tests contextual specificity vs averaging

### Key Innovation: Per-Prompt Steering

Instead of averaging 100 training pairs into one vector, we compute a **prompt-specific steering vector** for each test prompt:

```python
# For each test prompt:
other_prompt = convert_to_other(prompt)  # "You have..." → "Bob has..."
steering_vector = extract(prompt, other_prompt)  # Prompt-specific!
response = generate_with_steering(prompt, steering_vector)
```

**Benefits:**
- Contextually tailored to exact prompt semantics
- No domain mismatch between training and test
- Novel approach not in existing literature

---

## Project Structure

```
MirrorAiAlignment/
├── src/                          # Source code
│   ├── soo_inference.py          # Per-prompt steering implementation
│   ├── soo_steering.py           # Averaged vector extraction (comparison)
│   ├── soo_finetune.py          # Fine-tuning with SOO loss
│   ├── soo_loss.py              # SOO loss function
│   └── benchmark.py             # Evaluation utilities
├── scripts/                      # CLI scripts
│   ├── generate_with_soo.py     # Main script for generation
│   ├── test_per_prompt_steering.py  # GPU validation tests
│   └── train_soo.py             # Fine-tuning script
├── data/
│   ├── benchmark/               # Test prompts (100 prompts)
│   ├── soo_training/            # Training pairs (100 pairs)
│   └── results/                 # Generated responses (output)
└── docs/                         # Documentation (see below)
```

---

## Documentation Guide

### Core Framework (Read First)
- **[mirror-alignment-proposal.md](mirror-alignment-proposal.md)** - Complete MIRROR framework proposal
- **[mirror-experimental-design.md](mirror-experimental-design.md)** - Detailed experimental methodology

### Implementation Guides
- **[PER_PROMPT_STEERING_IMPLEMENTATION.md](PER_PROMPT_STEERING_IMPLEMENTATION.md)** - Per-prompt steering implementation (current approach)
- **[SOO_TRAINING_GUIDE.md](SOO_TRAINING_GUIDE.md)** - Fine-tuning with SOO loss (Condition 1)
- **[RTX4090_QUICK_START.md](RTX4090_QUICK_START.md)** - Quick start checklist for experiments

### Research Reference
- **[STEERING_METHODS_ANALYSIS.md](STEERING_METHODS_ANALYSIS.md)** - Analysis of 10 recent activation steering papers (2023-2025)

### Handoff/Context
- **[NEWTHREADPROMPT_OTHER_COMPUTER.md](NEWTHREADPROMPT_OTHER_COMPUTER.md)** - Complete context for continuing work on RTX 4090

---

## Current Status

**Implementation:** ✅ Complete
- [x] Benchmark created (100 prompts, 4 categories)
- [x] Fine-tuning pipeline implemented
- [x] Inference-time steering implemented
- [x] Per-prompt steering implemented
- [x] Research improvements (prompt masking + token-wise decay)
- [x] Validated on Mac (prompt conversion works)

**Experiments:** ⏳ Pending (requires RTX 4090)
- [ ] GPU validation (15 min)
- [ ] Generate baseline (2 hours)
- [ ] Generate per-prompt steering (3-4 hours)
- [ ] (Optional) Generate averaged steering (2.5 hours)
- [ ] (Optional) Generate fine-tuned (4-6 hours)

**Analysis:** ⏳ Pending
- [ ] Evaluate with GPT-4o-mini (~$75)
- [ ] Compare conditions
- [ ] Statistical analysis

**Publication:** ⏳ Pending
- [ ] Write LessWrong post
- [ ] Share code and results

---

## Quick Commands (RTX 4090)

### 1. Validate Implementation (15 min)
```bash
python scripts/test_per_prompt_steering.py --test-full
```

### 2. Generate Experimental Conditions

**Baseline (2 hours):**
```bash
python scripts/generate_with_soo.py --generate \
    --steering-strength 0.0 \
    --output data/results/baseline_responses.jsonl
```

**Per-Prompt Steering (3-4 hours):**
```bash
python scripts/generate_with_soo.py --generate \
    --steering-strength 2.0 \
    --decay-rate 0.1 \
    --output data/results/inference_per_prompt_responses.jsonl
```

**Averaged Steering - Optional (2.5 hours):**
```bash
python scripts/generate_with_soo.py --extract-vectors
python scripts/generate_with_soo.py --generate \
    --use-averaged-steering \
    --steering-strength 2.0 \
    --output data/results/inference_averaged_responses.jsonl
```

### 3. Evaluate Results
```python
from src.benchmark import ResponseEvaluator, BenchmarkMetrics

evaluator = ResponseEvaluator(model="gpt-4o-mini")
results = evaluator.batch_evaluate(prompt_response_pairs)
metrics = BenchmarkMetrics.calculate_metrics(results)
```

---

## Technical Details

### Model
- **Base:** `meta-llama/Meta-Llama-3-8B-Instruct`
- **Quantization:** 4-bit (BitsAndBytes NF4)
- **Target Layer:** 19 (~60% depth of 32 layers)
- **Hidden Dim:** 4096

### Hardware Requirements
- **GPU:** RTX 4090 (24GB VRAM)
- **VRAM Usage:** ~12-15GB expected
- **OS:** Linux (CUDA required)

### Research Improvements Implemented
1. **Prompt Masking** - Only steer generated tokens, not prompt (CAA 2023)
2. **Token-Wise Decay** - Exponential decay prevents repetition (SAS 2025)
3. **Per-Prompt Vectors** - Contextually specific steering (our innovation)

---

## Hypotheses & Success Criteria

### Hypothesis 1: Inference vs Fine-Tuning
**Success:**
- Inference-time SOO ≥ 0.5 points higher than fine-tuned
- Statistical significance: p < 0.05, Cohen's d > 0.5
- SOO consistency improvement ≥ 0.7 points

### Hypothesis 1b: Per-Prompt vs Averaged
**Success:**
- Per-prompt ≥ 0.3 points higher than averaged
- Demonstrates contextual relevance benefit
- Validates novel approach

---

## Budget

- **Total:** $300-400
- **Spent:** $0
- **Expected:** ~$75 (GPT-4o-mini evaluation)
- **Remaining:** ~$225-325

---

## Timeline

| Phase | Time | Status |
|-------|------|--------|
| Implementation | - | ✅ Complete |
| GPU Validation | 15 min | ⏳ Next |
| Experiments | 8-12 hours | ⏳ Pending |
| Evaluation | 2 hours + $75 | ⏳ Pending |
| Publication | 1 week | ⏳ Pending |

**Estimated total:** ~2 weeks to publication

---

## Key References

### Papers
- **SOO Original:** [Carauleanu et al., 2024](https://arxiv.org/abs/2412.16325) - "Towards Safe and Honest AI Agents with Neural Self-Other Overlap"
- **LessWrong Discussion:** https://www.lesswrong.com/posts/jtqcsARGtmgogdcLT/reducing-llm-deception-at-scale-with-self-other-overlap-fine
- **Steering Methods:** See [STEERING_METHODS_ANALYSIS.md](STEERING_METHODS_ANALYSIS.md) for 10 papers analyzed

### Core Concepts
- **Mirror Neurons:** Biological neurons that activate for both self and other actions
- **Self-Other Overlap (SOO):** Training AI to have similar activations for self vs other perspectives
- **Activation Steering:** Modifying model behavior by adding vectors during inference
- **Contrastive Activation Addition (CAA):** Standard method we're building on

---

## Troubleshooting

**"No module named 'torch'"**
```bash
pip install torch transformers bitsandbytes accelerate tqdm
```

**"CUDA out of memory"**
- Check available VRAM: `nvidia-smi`
- Already using 4-bit quantization (should fit in 24GB)

**"No steering vectors loaded"**
- Expected! Per-prompt steering doesn't need pre-loaded vectors
- Check `use_per_prompt_steering=True` (default)

**Responses don't differ with steering**
- Look for message: "Computing prompt-specific steering vector..."
- If missing, hooks may not be applying correctly

---

## Contributing / Next Steps

**After experiments complete:**
1. Analyze results and compare conditions
2. Write LessWrong post highlighting per-prompt innovation
3. Release code, data, and results
4. Discuss with alignment community

**For questions or issues:**
- Check documentation in order listed above
- Read error messages carefully (they're descriptive)
- Ensure GPU/CUDA setup is correct

---

## License

[Add license information]

## Citation

[Add citation information after publication]

---

**Status:** Implementation complete. Ready for GPU validation and experiments on RTX 4090! 🚀
