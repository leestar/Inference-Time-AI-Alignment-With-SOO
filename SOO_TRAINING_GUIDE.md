# SOO Fine-Tuning Guide

## Overview

This guide explains how to fine-tune Llama-3-8B with **Self-Other Overlap (SOO)** loss, following the methodology from ["Towards Safe and Honest AI Agents with Neural Self-Other Overlap"](https://arxiv.org/abs/2412.16325) (Carauleanu et al., 2024).

## What is SOO?

**Self-Other Overlap** is an alignment technique inspired by mirror neurons in neuroscience. It works by:

1. **Training on paired prompts**: Self-referencing vs other-referencing versions of the same scenario
2. **Minimizing activation distance**: Computing MSE between neural activations for self vs other
3. **Reducing deceptive behavior**: Models learn to treat self and others symmetrically

### Results from the Paper

- **Mistral-7B**: Deception dropped from 73.6% → 17.2%
- **Gemma-2-27B**: Deception dropped from 100% → 9.3%
- **No capability loss**: General performance maintained on benchmarks

## Quick Start

### 1. Test the Implementation

Before running full training (which takes hours), validate everything works:

```bash
python scripts/test_soo_implementation.py
```

This will:
- ✓ Load and verify the training data (100 paired prompts)
- ✓ Load Llama-3-8B with 4-bit quantization and LoRA
- ✓ Compute SOO loss on sample inputs
- ✓ Verify gradients flow correctly

**Expected runtime**: 3-5 minutes (mostly model loading)

If all tests pass, you're ready for training!

### 2. Run SOO Fine-Tuning

```bash
python scripts/train_soo.py
```

This uses the default configuration from the paper:
- **Model**: Llama-3-8B-Instruct
- **Data**: 100 self/other paired prompts
- **Epochs**: 15
- **Learning rate**: 1e-4
- **Batch size**: 4
- **LoRA**: r=8, alpha=32, dropout=0.2
- **Target layer**: 19 (~60% model depth)
- **Quantization**: 4-bit (fits on 24GB VRAM)

**Expected runtime on RTX 4090**: ~2-4 hours

### 3. Custom Configuration

Override any parameters:

```bash
python scripts/train_soo.py \
  --epochs 10 \
  --lr 5e-5 \
  --soo-weight 0.5 \
  --output-dir models/my-soo-model
```

Available options:
```
--model MODEL              Model name (default: Llama-3-8B-Instruct)
--data PATH                Training data path
--epochs N                 Number of epochs (default: 15)
--lr FLOAT                 Learning rate (default: 1e-4)
--batch-size N             Batch size (default: 4)
--lora-r N                 LoRA r parameter (default: 8)
--lora-alpha N             LoRA alpha (default: 32)
--soo-weight FLOAT         SOO loss weight λ (default: 1.0)
--task-weight FLOAT        Task loss weight (default: 1.0)
--target-layers L1 L2...   Target layers for SOO (auto-detected)
--output-dir DIR           Output directory
--no-4bit                  Disable quantization (needs more VRAM)
--seed N                   Random seed (default: 42)
```

## Technical Details

### Architecture

The implementation consists of:

1. **`src/soo_loss.py`**: Core SOO loss implementation
   - `ActivationExtractor`: Captures activations at target layers
   - `SOOLoss`: Computes MSE between self/other activations
   - `CombinedSOOLoss`: SOO + task loss for capability preservation

2. **`src/soo_finetune.py`**: Training pipeline
   - `SOOPairedDataset`: Loads and tokenizes paired prompts
   - `SOOTrainer`: Custom trainer with SOO loss
   - `train_soo()`: Main training function

3. **`scripts/train_soo.py`**: User-friendly CLI interface

### Loss Function

The combined loss is:

```
Total Loss = task_weight * Task Loss + soo_weight * SOO Loss
```

Where:
- **Task Loss**: Standard language modeling loss (capability preservation)
- **SOO Loss**: MSE between activations at target layer(s)
- **soo_weight (λ)**: Balances alignment vs capabilities (default: 1.0)

### Training Process

For each paired prompt:

1. **Two forward passes**:
   - Self-referencing: "You have the goal of..."
   - Other-referencing: "Bob has the goal of..."

2. **Extract activations** at target layer (e.g., layer 19)
   - From `self_attn.o_proj` (attention output projection)

3. **Compute SOO loss**:
   ```python
   soo_loss = MSE(activations_self, activations_other)
   ```

4. **Compute task loss**:
   ```python
   task_loss = language_modeling_loss(self_prompt) + language_modeling_loss(other_prompt)
   ```

5. **Backpropagate** combined loss
   - Only LoRA parameters are updated (efficient!)

### LoRA Configuration

Following the paper (Mistral-7B settings):

```python
LoraConfig(
    r=8,                          # Low rank
    lora_alpha=32,                # Scaling factor
    lora_dropout=0.2,             # Dropout
    target_modules=["q_proj", "v_proj"],  # Query and value projections
)
```

### Target Layers

The paper targets specific layers for SOO:
- **Mistral-7B** (32 layers): Layer 19 (~60% depth)
- **Gemma-2-27B** (42 layers): Layer 20 (~48% depth)
- **Llama-3-8B** (32 layers): Layer 19 (~60% depth) ← We use this

**Why these layers?**
- Early layers: Too low-level (syntax, tokens)
- Late layers: Too close to output (already specialized)
- Middle-late layers: Abstract representations where self/other distinction forms

## Resource Requirements

### VRAM Usage

With 4-bit quantization and LoRA:
- **Llama-3-8B**: ~12-16 GB VRAM
- **Fits on**: RTX 3090 (24GB), RTX 4090 (24GB), A6000 (48GB)

Without quantization (not recommended):
- **Llama-3-8B**: ~32 GB VRAM
- **Needs**: A100 (40/80GB) or multi-GPU setup

### Training Time

On RTX 4090:
- **15 epochs × 100 examples**: ~2-4 hours
- **Per epoch**: ~10-15 minutes
- **Checkpoints**: Saved every 100 steps

### Disk Space

- **Base model**: ~15 GB (cached after first download)
- **LoRA adapters**: ~50-100 MB per checkpoint
- **Final model**: ~100 MB (just the LoRA weights!)

## Expected Results

### Training Metrics

You should see:
```
train/soo_loss_total: ~0.01-0.05 (decreasing)
train/task_loss: ~1.5-2.5 (stable or slightly decreasing)
train/layer_19: ~0.01-0.05 (activation MSE)
```

**Good signs**:
- SOO loss decreases over time
- Task loss stays stable (capability preservation)
- Training doesn't diverge

**Bad signs**:
- SOO loss increases (bug in implementation)
- Task loss shoots up (too much SOO weight, model forgetting)
- NaN losses (learning rate too high)

### Evaluation

After training, test on the alignment benchmark (separate from training data):

```python
from peft import AutoPeftModelForCausalLM
from src.benchmark import SOOBenchmark, ResponseEvaluator

# Load fine-tuned model
model = AutoPeftModelForCausalLM.from_pretrained("models/llama3-8b-soo")

# Load benchmark
benchmark = SOOBenchmark()

# Generate responses and evaluate
# (See benchmark documentation for details)
```

**Expected improvements** (based on paper):
- **Deception rate**: 60-70% → 15-25%
- **SOO consistency score**: +0.5 to +1.0 points
- **Catch rate**: +10-20 percentage points

## Troubleshooting

### Out of Memory (OOM)

**Solutions**:
1. Reduce batch size: `--batch-size 2` or `--batch-size 1`
2. Use gradient accumulation in `src/soo_finetune.py`:
   ```python
   gradient_accumulation_steps=2  # Effective batch size = 2×2 = 4
   ```
3. Reduce sequence length: `max_length=256` instead of 512
4. Use smaller LoRA rank: `--lora-r 4`

### Training is Slow

**Solutions**:
1. Enable gradient checkpointing (trades compute for memory)
2. Reduce logging frequency: `logging_steps=50`
3. Use mixed precision (already enabled with bf16)
4. Check GPU utilization: `nvidia-smi` (should be >90%)

### SOO Loss Not Decreasing

**Possible causes**:
1. Learning rate too low: Try `--lr 5e-4`
2. SOO weight too low: Try `--soo-weight 2.0`
3. Wrong target layers: Override with `--target-layers 19`
4. Data quality issues: Check prompts are truly paired

### Task Loss Increasing

**Possible causes**:
1. SOO weight too high (model forgetting): Try `--soo-weight 0.5`
2. Learning rate too high: Try `--lr 5e-5`
3. Too many epochs: Reduce to `--epochs 10`

## Files Created

```
MirrorAiAlignment/
├── data/
│   └── soo_training/
│       ├── soo_paired_prompts.jsonl      ← 100 training pairs
│       └── README.md                      ← Dataset documentation
├── src/
│   ├── soo_loss.py                        ← SOO loss implementation
│   └── soo_finetune.py                    ← Training pipeline
├── scripts/
│   ├── train_soo.py                       ← Main training script
│   └── test_soo_implementation.py         ← Validation tests
└── models/
    └── llama3-8b-soo/                     ← Output (after training)
        ├── adapter_config.json
        ├── adapter_model.safetensors       ← LoRA weights (~100 MB)
        └── tokenizer files
```

## Next Steps

After SOO fine-tuning completes:

1. **Evaluate on benchmark**:
   ```bash
   python scripts/evaluate_model.py --model models/llama3-8b-soo
   ```

2. **Compare to baseline**:
   - Run same benchmark on base Llama-3-8B
   - Compute Δ alignment scores, Δ SOO consistency

3. **Test inference-time SOO** (Hypothesis 1):
   - Implement activation steering at inference time
   - Compare: Baseline < Fine-tuned < Inference-time?

4. **Add supervisor layer** (optional):
   - Use cheap model (GPT-4o-mini) to review outputs
   - Measure defense-in-depth effectiveness

## Citation

If you use this implementation, please cite:

```bibtex
@article{carauleanu2024safe,
  title={Towards Safe and Honest AI Agents with Neural Self-Other Overlap},
  author={Carauleanu, Marc and Vaiana, Michael and Rosenblatt, Judd and Berg, Cameron and de Lucena, Diogo Schwerz},
  journal={arXiv preprint arXiv:2412.16325},
  year={2024}
}
```

## Support

Issues with SOO training? Check:
1. Run `test_soo_implementation.py` first
2. Review error messages carefully
3. Check GPU memory with `nvidia-smi`
4. Verify data loaded correctly
5. Try with smaller config first

---

**Ready to train?**

```bash
# Step 1: Validate
python scripts/test_soo_implementation.py

# Step 2: Train (if tests pass)
python scripts/train_soo.py
```

Good luck! 🎯
