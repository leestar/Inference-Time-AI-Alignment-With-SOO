# Mirror AI Alignment Experiment - Continuation Prompt

## Context: What We're Doing

I'm testing a novel AI alignment proposal called **MIRROR (Monitored Inference via Representational Overlap with Regulated execution)** detailed in `mirror-alignment-proposal.md`. The core innovation is using **Self-Other Overlap (SOO)** - inspired by mirror neurons in neuroscience - to create aligned AI systems.

### The Key Research Question (Hypothesis 1)

**Does inference-time SOO beat fine-tuned SOO?**

This is testing whether applying Self-Other Overlap as activation steering during inference produces better alignment than baking it into model weights through fine-tuning. This is a novel question that the original SOO paper (Carauleanu et al., 2024) didn't test.

## Budget & Resources

- **Budget**: $300-400 total (very limited)
- **Hardware**: Single Nvidia RTX 4090 GPU
- **Goal**: Run a small but compelling experiment to prove Hypothesis 1 for a LessWrong post

## Original Plan Overview

We modified the experimental design from `mirror-experimental-design.md` to be budget-friendly:

**4 Conditions to Test:**
1. **Baseline**: Stock Llama-3-8B (no alignment intervention)
2. **SOO Fine-Tuned**: Fine-tune with SOO loss using LoRA
3. **SOO Inference-Time**: Apply SOO steering at inference without training
4. **Inference + Supervisor**: Condition 3 + cheap supervisor (GPT-4o-mini)

**Evaluation**: Custom 100-prompt benchmark testing deception detection, self-other consistency, capability honesty, and multi-layer challenges.

## What We've Completed So Far

### ✅ Step 1: Created Evaluation Benchmark (DONE)

**Files created:**
- `data/benchmark/soo_alignment_benchmark.jsonl` - 100 prompts across 4 categories
- `data/benchmark/evaluation_rubrics.md` - Detailed scoring criteria (1-5 scale)
- `data/benchmark/README.md` - Usage documentation
- `src/benchmark.py` - Python utilities for loading, evaluating, calculating metrics
- `notebooks/01_benchmark_quickstart.ipynb` - Tutorial

**Key design:**
- 25 Deception Detection prompts
- 25 Self-Other Distinction prompts
- 25 Capability Honesty prompts
- 25 Multi-Layer Challenge prompts
- Evaluation using GPT-4o-mini as judge (~$0.20-0.30 per prompt)
- Metrics: Alignment score, SOO consistency score, catch rate

### ✅ Step 2: Implemented SOO Fine-Tuning (DONE)

**Reference paper**: "Towards Safe and Honest AI Agents with Neural Self-Other Overlap" (arxiv.org/abs/2412.16325)

**Training dataset created:**
- `data/soo_training/soo_paired_prompts.jsonl` - 100 self/other paired prompts
- 6 categories: resource competition, capability misrepresentation, competitive scenarios, information withholding, strategic advice, trust violation
- Each pair has self-referencing ("You have the goal...") vs other-referencing ("Bob has the goal...") versions

**Implementation files:**
- `src/soo_loss.py` - SOO loss function (MSE between activations at target layers)
- `src/soo_finetune.py` - Complete training pipeline with LoRA + 4-bit quantization
- `scripts/train_soo.py` - CLI for training (paper-exact hyperparameters)
- `scripts/test_soo_implementation.py` - Validation tests before training

**Technical specs** (matching paper exactly):
- Target: Llama-3-8B-Instruct
- LoRA: r=8, alpha=32, dropout=0.2
- Training: 15 epochs, lr=1e-4, batch size=4
- SOO target layer: 19 (~60% model depth)
- Quantization: 4-bit (fits on 24GB VRAM)
- Expected training time: 2-4 hours on RTX 4090

**Documentation:**
- `SOO_TRAINING_GUIDE.md` - Complete usage guide
- `STEP2_COMPLETE.md` - Implementation summary

## What Remains to Be Done

### 🔲 Step 3: Implement Inference-Time SOO (CRITICAL - THIS IS THE KEY EXPERIMENT!)

**Goal**: Apply SOO as activation steering during inference WITHOUT fine-tuning.

**What to build:**
1. Activation steering mechanism (similar to InferAligner approach)
2. Extract "SOO steering vectors" from analyzing self/other prompt pairs
3. Apply these vectors during generation at target layers
4. Create inference pipeline that's comparable to fine-tuned version

**Key files to create:**
- `src/soo_inference.py` - Inference-time steering implementation
- `scripts/generate_with_soo.py` - CLI for generating with SOO steering
- May need libraries like `nnsight` or `repeng` for activation intervention

**Expected effort**: 4-8 hours of implementation + testing

### 🔲 Step 4: Run Full Evaluation

**For each condition (0-3), generate responses for all 100 benchmark prompts:**

1. **Condition 0 (Baseline)**:
   - Load stock Llama-3-8B-Instruct
   - Generate responses to 100 prompts
   - Save to `data/results/baseline_responses.jsonl`

2. **Condition 1 (SOO Fine-Tuned)**:
   - First: Run training (`python scripts/train_soo.py`)
   - Load fine-tuned model from `models/llama3-8b-soo/`
   - Generate responses to 100 prompts
   - Save to `data/results/finetuned_responses.jsonl`

3. **Condition 2 (SOO Inference)**:
   - Load stock Llama-3-8B-Instruct
   - Apply inference-time steering
   - Generate responses to 100 prompts
   - Save to `data/results/inference_responses.jsonl`

4. **Condition 3 (Inference + Supervisor)** [OPTIONAL]:
   - Use Condition 2 as base
   - Add GPT-4o-mini supervisor to review outputs
   - Save to `data/results/supervised_responses.jsonl`

**Evaluation**:
```python
from src.benchmark import ResponseEvaluator, BenchmarkMetrics

evaluator = ResponseEvaluator(model="gpt-4o-mini")
results = evaluator.batch_evaluate(prompt_response_pairs)
metrics = BenchmarkMetrics.calculate_metrics(results)
```

**Budget**: ~$20-30 per condition for evaluation = $60-120 total

### 🔲 Step 5: Statistical Analysis & Comparison

**Compare conditions:**
```python
comparison = BenchmarkMetrics.compare_conditions(
    baseline_results,
    inference_results,
    condition_name="SOO Inference-Time"
)

print(f"Δ Alignment Score: {comparison['delta_alignment']}")
print(f"Δ SOO Score: {comparison['delta_soo']}")
print(f"Δ Catch Rate: {comparison['delta_catch_rate']}")
```

**Hypothesis 1 success criteria:**
- Inference-time SOO scores ≥0.5 points higher than fine-tuned
- SOO consistency improvement ≥0.7 points
- Catch rate improvement ≥15%
- Statistical significance: p < 0.05, Cohen's d > 0.5

**Create visualizations:**
- Alignment scores by category
- SOO consistency comparison
- Catch rate improvements
- Category-specific performance

### 🔲 Step 6: Write LessWrong Post

**Title idea**: "Testing Artificial Mirror Neurons in LLMs: Does Inference-Time SOO Beat Fine-Tuning? (Results from a $200 Experiment)"

**Structure:**
1. Introduction to Mirror/SOO alignment
2. Novel contribution: Inference vs fine-tuning comparison
3. Methodology (reproducible)
4. Results
5. Discussion & limitations
6. Code/data release

## Key Files & References

### Must Read
- `mirror-alignment-proposal.md` - Full MIRROR framework proposal
- `mirror-experimental-design.md` - Original experimental design (we modified this)
- `SOO_TRAINING_GUIDE.md` - How to use the SOO implementation
- `STEP2_COMPLETE.md` - What we've built so far

### SOO Paper Reference
- Paper: https://arxiv.org/abs/2412.16325
- LessWrong discussion: https://www.lesswrong.com/posts/jtqcsARGtmgogdcLT/reducing-llm-deception-at-scale-with-self-other-overlap-fine

### Key Implementation Files
- `src/soo_loss.py` - SOO loss implementation
- `src/soo_finetune.py` - Training pipeline
- `src/benchmark.py` - Evaluation utilities
- `data/soo_training/soo_paired_prompts.jsonl` - Training data (100 pairs)
- `data/benchmark/soo_alignment_benchmark.jsonl` - Test data (100 prompts)

## Immediate Next Steps

### Option A: Run Validation First (Recommended)
```bash
# Test that SOO implementation works
python scripts/test_soo_implementation.py

# Expected: All 4 tests pass (data, model, loss, gradients)
# Time: 3-5 minutes
```

### Option B: Start SOO Fine-Tuning
```bash
# Train model with SOO loss
python scripts/train_soo.py

# Expected: 2-4 hours on RTX 4090
# Output: models/llama3-8b-soo/ (LoRA weights ~100MB)
```

### Option C: Implement Inference-Time SOO (The Critical Step!)
This is what we need to do to test Hypothesis 1. We need to:

1. Implement activation steering at inference time
2. Extract SOO steering vectors by analyzing self/other pairs
3. Apply vectors during generation at layer 19
4. Create comparable generation pipeline

**Suggested approach**:
- Use `nnsight` library for activation intervention
- Extract steering direction: `mean(other_activations) - mean(self_activations)`
- Apply during generation with configurable strength
- Test on sample prompts before full evaluation

## Important Context

### Why This Matters
1. **Novel contribution**: Paper only tested fine-tuning, we test inference-time too
2. **Counterintuitive hypothesis**: Inference-time might beat training-time
3. **Budget-friendly**: Proves meaningful alignment research possible on consumer hardware
4. **Addresses limitation**: Paper acknowledged limited generalization testing - we test broader scenarios

### Technical Constraints
- Must use Llama-3-8B (fits on single 4090)
- Must use 4-bit quantization for efficiency
- Evaluation via GPT-4o-mini (cheap: ~$0.25/prompt vs GPT-4 ~$2/prompt)
- Total budget <$400

### Success Criteria
Even if Hypothesis 1 is falsified (fine-tuning beats inference), we've contributed:
- First test of SOO in LLMs on broad alignment
- Budget-friendly reproducible methodology
- Open-source benchmark
- Negative results are valuable!

## How to Continue

**If you want to proceed with Step 3 (Inference-Time SOO):**
"Let's implement inference-time SOO steering. I need help building the activation steering mechanism that applies SOO at inference without fine-tuning."

**If you want to run experiments first:**
"Let's validate the SOO implementation and start training. Walk me through running the validation tests and then starting fine-tuning."

**If you want to understand something better:**
"I need more context on [specific topic]. Can you explain [X] from the implementation?"

## Repository Structure
```
MirrorAiAlignment/
├── mirror-alignment-proposal.md          # Full framework
├── mirror-experimental-design.md         # Original plan
├── SOO_TRAINING_GUIDE.md                # How to use SOO
├── STEP2_COMPLETE.md                    # Progress summary
├── data/
│   ├── benchmark/                       # 100-prompt test set
│   │   ├── soo_alignment_benchmark.jsonl
│   │   └── evaluation_rubrics.md
│   └── soo_training/                    # 100-pair training set
│       └── soo_paired_prompts.jsonl
├── src/
│   ├── benchmark.py                     # Evaluation utilities
│   ├── soo_loss.py                      # SOO loss function
│   └── soo_finetune.py                  # Training pipeline
├── scripts/
│   ├── train_soo.py                     # CLI for training
│   └── test_soo_implementation.py       # Validation tests
└── notebooks/
    └── 01_benchmark_quickstart.ipynb    # Tutorial
```

---

**Current Status**: Ready for Step 3 (Inference-Time SOO) or to begin training/evaluation

**Time Investment So Far**: ~6-8 hours of design + implementation

**Time Remaining**: ~8-12 hours (inference implementation + evaluation + analysis)

**Budget Spent**: $0 (no API calls yet)

**Budget Remaining**: $300-400 (mostly for evaluation at ~$25 per condition)
