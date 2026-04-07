# Conditional Steering Vectors: First-Order Context-Dependent Activation Engineering

## Overview

This project tests whether steering vectors in language models should be context-dependent rather than static. Traditional steering vectors (CAA) apply a fixed direction uniformly; we test whether a **first-order** model — where the steering direction varies linearly with contextual features — better captures how behavioral concepts are represented.

## Key Findings

- **Static vectors are very rough approximations**: 93-99% of per-sample steering vector variance is NOT explained by the mean (CAA) vector. Individual steering vectors have only 0.08-0.22 cosine similarity with the mean.
- **First-order context-dependence is real and significant**: A linear model of how the steering direction varies with input features explains 5-9% additional variance (p < 0.05 on TruthfulQA at layers 8-16).
- **First-order steering improves behavioral outcomes**: When applied to the model, first-order vectors improve MCQ accuracy by 2-10 percentage points over static vectors (e.g., TruthfulQA layer 16: baseline 19% -> zeroth 31% -> first-order 36%).
- **Large gap remains to oracle**: Per-sample oracle vectors achieve 40-79% accuracy, indicating substantial nonlinear structure beyond what a first-order model captures.
- **Early-to-mid layers benefit most**: First-order effects are strongest at layers 8-16 and diminish at later layers.

## Project Structure

```
├── REPORT.md              # Full research report with results
├── planning.md            # Research plan and experimental design
├── src/
│   ├── extract_activations.py    # Activation extraction from Pythia-2.8B
│   ├── analyze_first_order.py    # Variance analysis and first-order model fitting
│   └── applied_steering_test.py  # Applied steering experiments
├── results/
│   ├── *_activations_layer*.npz  # Raw activation data
│   ├── *_analysis.json           # Analysis results per dataset
│   └── applied_steering_results.json  # Applied steering outcomes
├── figures/                # All visualizations
├── datasets/               # Pre-downloaded datasets (MWE, TruthfulQA, etc.)
├── papers/                 # Reference papers
└── code/                   # Baseline code repositories
```

## Reproduction

```bash
# Set up environment
uv venv && source .venv/bin/activate
uv pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
uv add transformers accelerate datasets numpy scipy scikit-learn matplotlib seaborn tqdm

# Step 1: Extract activations (requires GPU, ~1 min)
python src/extract_activations.py

# Step 2: Analyze variance and fit first-order models (~2 min)
python src/analyze_first_order.py

# Step 3: Applied steering experiments (~10 min)
python src/applied_steering_test.py
```

Requires: NVIDIA GPU with 6GB+ VRAM, Python 3.10+, CUDA 12.x

## Model

Pythia-2.8B (EleutherAI) -- fully open, no authentication required, well-studied in interpretability research.

## See Also

- [Full Report](REPORT.md) for detailed results, analysis, and discussion
- [Research Plan](planning.md) for experimental design rationale
