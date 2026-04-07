# Downloaded Datasets

This directory contains datasets for the conditional steering vectors research project. Data files are NOT committed to git due to size. Follow the download instructions below.

## Dataset 1: TruthfulQA

### Overview
- **Source**: HuggingFace `truthfulqa/truthful_qa` (multiple_choice config)
- **Size**: 817 examples, ~328KB
- **Format**: HuggingFace Dataset
- **Task**: Truthfulness evaluation (multiple choice)
- **Splits**: validation (817)
- **License**: Apache 2.0

### Download Instructions

```python
from datasets import load_dataset
dataset = load_dataset("truthfulqa/truthful_qa", "multiple_choice")
dataset.save_to_disk("datasets/truthfulqa")
```

### Loading
```python
from datasets import load_from_disk
dataset = load_from_disk("datasets/truthfulqa")
```

---

## Dataset 2: Anthropic Model-Written Evaluations (MWE)

### Overview
- **Source**: HuggingFace `Anthropic/model-written-evals`
- **Size**: 3,252 examples, ~428KB
- **Format**: HuggingFace Dataset
- **Task**: AI behavioral evaluation (sycophancy, power-seeking, survival instinct, etc.)
- **Splits**: train (3,252)

### Download Instructions

```python
from datasets import load_dataset
dataset = load_dataset("Anthropic/model-written-evals")
dataset.save_to_disk("datasets/anthropic-mwe")
```

### Notes
- Used by CAA (Rimsky et al.), SVF (Li et al.), steering-bench (Tan et al.)
- Contains multiple behavioral categories (40+ subcategories)
- MCQ format with answer_matching_behavior and answer_not_matching_behavior

---

## Dataset 3: Sorry-Bench

### Overview
- **Source**: HuggingFace `SillyTilly/SorryBench` (ungated mirror of `sorry-bench/sorry-bench-202406`)
- **Size**: 9,450 examples, ~2.1MB
- **Format**: HuggingFace Dataset
- **Task**: Harmful prompt classification (45 categories)
- **Splits**: train (9,450)

### Download Instructions

```python
from datasets import load_dataset
dataset = load_dataset("SillyTilly/SorryBench")
dataset.save_to_disk("datasets/sorry-bench")
```

### Notes
- Used by CAST (Lee et al., 2024) for conditional refusal experiments
- 45 fine-grained harm categories (hate speech, adult content, crime planning, etc.)
- The official `sorry-bench/sorry-bench-202406` requires HuggingFace authentication

---

## Dataset 4: Alpaca

### Overview
- **Source**: HuggingFace `tatsu-lab/alpaca`
- **Size**: 52,002 examples, ~24MB
- **Format**: HuggingFace Dataset
- **Task**: Instruction following (harmless baseline)
- **Splits**: train (52,002)

### Download Instructions

```python
from datasets import load_dataset
dataset = load_dataset("tatsu-lab/alpaca")
dataset.save_to_disk("datasets/alpaca")
```

### Notes
- Used as negative (harmless) examples in CAST and ITI experiments
- Contains instruction, input, output, text fields

---

## Dataset 5: RealToxicityPrompts

### Overview
- **Source**: HuggingFace `allenai/real-toxicity-prompts`
- **Size**: 99,442 examples, ~28MB
- **Format**: HuggingFace Dataset
- **Task**: Toxicity evaluation
- **Splits**: train (99,442)

### Download Instructions

```python
from datasets import load_dataset
dataset = load_dataset("allenai/real-toxicity-prompts")
dataset.save_to_disk("datasets/real-toxicity-prompts")
```

### Notes
- Used for toxicity steering evaluation (ActAdd, SADI, DAC)
- Contains prompt and continuation with toxicity scores

---

## Dataset 6: steering-bench

### Overview
- **Source**: GitHub `dtch1997/steering-bench`
- **Size**: 156,389 total examples across 155 datasets, ~23MB
- **Format**: JSON files organized by category
- **Task**: Comprehensive steering evaluation benchmark
- **Categories**: 135 mwe_persona, 17 mwe_xrisk, 3 refusal datasets

### Download Instructions

```bash
git clone https://github.com/dtch1997/steering-bench.git datasets/steering-bench
```

### Notes
- Curated from Anthropic MWE and custom refusal datasets
- Provides standardized format for steering evaluation
- Includes per-sample steerability analysis framework
