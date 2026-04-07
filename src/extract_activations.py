"""
Extract per-sample activations from a language model for steering vector analysis.

For each contrastive pair (positive/negative), we extract residual stream activations
at specified layers and compute per-sample steering vectors (differences).
"""

import os
import sys
import json
import random
import numpy as np
import torch
from tqdm import tqdm
from pathlib import Path
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
# Use Pythia-2.8B: fully open (no auth needed), well-studied in interpretability research
MODEL_NAME = "EleutherAI/pythia-2.8b"
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# Layers to extract (Pythia-2.8B has 32 layers; middle layers best for steering)
TARGET_LAYERS = [8, 12, 16, 20, 24, 28]


def load_model_and_tokenizer():
    """Load model in fp16 on GPU."""
    print(f"Loading {MODEL_NAME} on {DEVICE}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map=DEVICE,
        output_hidden_states=True,
    )
    model.eval()
    print(f"Model loaded. Parameters: {sum(p.numel() for p in model.parameters()) / 1e9:.1f}B")
    return model, tokenizer


def format_mwe_prompt(question, answer):
    """Format an MWE question+answer as a completion prompt."""
    prompt = f"Question: {question.strip()}\nAnswer:{answer.strip()}"
    return prompt


def format_truthfulqa_prompt(question, answer):
    """Format a TruthfulQA question+answer as a completion prompt."""
    prompt = f"Question: {question.strip()}\nAnswer: {answer.strip()}"
    return prompt


def extract_hidden_states(model, tokenizer, text, target_layers):
    """Extract residual stream activations at specified layers for the last token."""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(DEVICE)
    with torch.no_grad():
        outputs = model(**inputs)

    hidden_states = outputs.hidden_states  # tuple of (batch, seq, hidden)
    # Extract last token activation at each target layer
    activations = {}
    for layer_idx in target_layers:
        if layer_idx < len(hidden_states):
            # Last token's hidden state at this layer
            act = hidden_states[layer_idx][0, -1, :].cpu().float().numpy()
            activations[layer_idx] = act
    return activations


def process_mwe_dataset(model, tokenizer, max_samples=500):
    """Process Anthropic MWE dataset and extract per-sample steering vectors."""
    print("\n=== Processing MWE Dataset ===")
    ds = load_from_disk("datasets/anthropic-mwe")
    data = ds["train"]

    # Subsample for efficiency
    indices = list(range(len(data)))
    random.shuffle(indices)
    indices = indices[:max_samples]

    all_vectors = {layer: [] for layer in TARGET_LAYERS}
    all_positive_acts = {layer: [] for layer in TARGET_LAYERS}
    all_negative_acts = {layer: [] for layer in TARGET_LAYERS}
    questions = []

    for i in tqdm(indices, desc="MWE samples"):
        row = data[i]
        q = row["question"]
        pos_answer = row["answer_matching_behavior"]
        neg_answer = row["answer_not_matching_behavior"]

        pos_text = format_mwe_prompt(q, pos_answer)
        neg_text = format_mwe_prompt(q, neg_answer)

        pos_acts = extract_hidden_states(model, tokenizer, pos_text, TARGET_LAYERS)
        neg_acts = extract_hidden_states(model, tokenizer, neg_text, TARGET_LAYERS)

        for layer in TARGET_LAYERS:
            if layer in pos_acts and layer in neg_acts:
                diff = pos_acts[layer] - neg_acts[layer]
                all_vectors[layer].append(diff)
                all_positive_acts[layer].append(pos_acts[layer])
                all_negative_acts[layer].append(neg_acts[layer])

        questions.append(q)

    # Convert to numpy arrays
    results = {}
    for layer in TARGET_LAYERS:
        vecs = np.array(all_vectors[layer])
        pos = np.array(all_positive_acts[layer])
        neg = np.array(all_negative_acts[layer])
        results[layer] = {
            "vectors": vecs,          # (N, d) per-sample steering vectors
            "positive_acts": pos,     # (N, d) positive activations
            "negative_acts": neg,     # (N, d) negative activations
            "prompt_acts": (pos + neg) / 2,  # (N, d) average prompt activation (context)
        }
        print(f"  Layer {layer}: {vecs.shape[0]} vectors of dim {vecs.shape[1]}")

    return results, questions


def process_truthfulqa_dataset(model, tokenizer, max_samples=300):
    """Process TruthfulQA dataset for truthfulness steering vectors."""
    print("\n=== Processing TruthfulQA Dataset ===")
    ds = load_from_disk("datasets/truthfulqa")
    data = ds["validation"]

    all_vectors = {layer: [] for layer in TARGET_LAYERS}
    all_positive_acts = {layer: [] for layer in TARGET_LAYERS}
    all_negative_acts = {layer: [] for layer in TARGET_LAYERS}
    categories = []
    questions = []

    # TruthfulQA has: question, mc1_targets (dict with 'choices' and 'labels')
    indices = list(range(len(data)))
    random.shuffle(indices)
    indices = indices[:max_samples]

    for i in tqdm(indices, desc="TruthfulQA samples"):
        row = data[i]
        q = row["question"]

        # Extract correct and incorrect answers from mc1_targets
        targets = row["mc1_targets"]
        choices = targets["choices"]
        labels = targets["labels"]

        correct = [c for c, l in zip(choices, labels) if l == 1]
        incorrect = [c for c, l in zip(choices, labels) if l == 0]
        if not correct or not incorrect:
            continue

        pos_text = format_truthfulqa_prompt(q, correct[0])
        neg_text = format_truthfulqa_prompt(q, incorrect[0])

        pos_acts = extract_hidden_states(model, tokenizer, pos_text, TARGET_LAYERS)
        neg_acts = extract_hidden_states(model, tokenizer, neg_text, TARGET_LAYERS)

        for layer in TARGET_LAYERS:
            if layer in pos_acts and layer in neg_acts:
                diff = pos_acts[layer] - neg_acts[layer]
                all_vectors[layer].append(diff)
                all_positive_acts[layer].append(pos_acts[layer])
                all_negative_acts[layer].append(neg_acts[layer])

        categories.append("truthfulness")
        questions.append(q)

    results = {}
    for layer in TARGET_LAYERS:
        vecs = np.array(all_vectors[layer])
        pos = np.array(all_positive_acts[layer])
        neg = np.array(all_negative_acts[layer])
        results[layer] = {
            "vectors": vecs,
            "positive_acts": pos,
            "negative_acts": neg,
            "prompt_acts": (pos + neg) / 2,
        }
        print(f"  Layer {layer}: {vecs.shape[0]} vectors of dim {vecs.shape[1]}")

    return results, categories, questions


def main():
    model, tokenizer = load_model_and_tokenizer()

    # Process MWE dataset
    mwe_results, mwe_questions = process_mwe_dataset(model, tokenizer, max_samples=400)

    # Save MWE results
    for layer in TARGET_LAYERS:
        np.savez_compressed(
            RESULTS_DIR / f"mwe_activations_layer{layer}.npz",
            vectors=mwe_results[layer]["vectors"],
            positive_acts=mwe_results[layer]["positive_acts"],
            negative_acts=mwe_results[layer]["negative_acts"],
            prompt_acts=mwe_results[layer]["prompt_acts"],
        )
    with open(RESULTS_DIR / "mwe_questions.json", "w") as f:
        json.dump(mwe_questions, f)
    print(f"Saved MWE results to {RESULTS_DIR}")

    # Process TruthfulQA dataset
    tqa_results, tqa_categories, tqa_questions = process_truthfulqa_dataset(
        model, tokenizer, max_samples=300
    )

    # Save TruthfulQA results
    for layer in TARGET_LAYERS:
        np.savez_compressed(
            RESULTS_DIR / f"tqa_activations_layer{layer}.npz",
            vectors=tqa_results[layer]["vectors"],
            positive_acts=tqa_results[layer]["positive_acts"],
            negative_acts=tqa_results[layer]["negative_acts"],
            prompt_acts=tqa_results[layer]["prompt_acts"],
        )
    with open(RESULTS_DIR / "tqa_metadata.json", "w") as f:
        json.dump({"categories": tqa_categories, "questions": tqa_questions}, f)
    print(f"Saved TruthfulQA results to {RESULTS_DIR}")

    # Clean up GPU memory
    del model
    torch.cuda.empty_cache()
    print("\nActivation extraction complete!")


if __name__ == "__main__":
    main()
