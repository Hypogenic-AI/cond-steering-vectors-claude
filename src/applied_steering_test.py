"""
Applied steering test: actually inject zeroth-order vs first-order steering vectors
into the model and measure behavioral change on held-out samples.

This tests whether first-order context-dependent vectors improve actual steering
effectiveness, not just vector prediction accuracy.
"""

import json
import random
import numpy as np
import torch
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from tqdm import tqdm
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = "cuda:0"
MODEL_NAME = "EleutherAI/pythia-2.8b"
RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")
TARGET_LAYERS = [8, 12, 16, 20, 24, 28]

# Best layers from analysis (early-mid layers showed most improvement)
BEST_LAYERS = [8, 12, 16]


def load_model():
    """Load model for steering experiments."""
    print(f"Loading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map=DEVICE,
    )
    model.eval()
    return model, tokenizer


def get_answer_logprobs(model, tokenizer, prompt, answer_tokens):
    """Get log-probability of specific answer tokens given a prompt."""
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(DEVICE)
    with torch.no_grad():
        outputs = model(**inputs)
    # Get logits for the last token position
    logits = outputs.logits[0, -1, :]  # (vocab_size,)
    log_probs = torch.log_softmax(logits.float(), dim=-1)

    result = {}
    for name, token_str in answer_tokens.items():
        token_ids = tokenizer.encode(token_str, add_special_tokens=False)
        if token_ids:
            result[name] = log_probs[token_ids[0]].item()
        else:
            result[name] = float("-inf")
    return result


def get_steered_logprobs(model, tokenizer, prompt, answer_tokens, steering_vector, layer_idx, alpha=3.0):
    """Get log-probabilities with a steering vector injected at a specific layer."""
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(DEVICE)

    # Register hook to add steering vector at target layer
    steering_vec_tensor = torch.tensor(steering_vector, dtype=torch.float16).to(DEVICE)
    hook_handles = []

    def hook_fn(module, input, output):
        # output is (hidden_states, ...) for transformer layers
        if isinstance(output, tuple):
            hidden = output[0]
            # Add steering vector to all token positions
            hidden = hidden + alpha * steering_vec_tensor.unsqueeze(0).unsqueeze(0)
            return (hidden,) + output[1:]
        else:
            return output + alpha * steering_vec_tensor.unsqueeze(0).unsqueeze(0)

    # Hook into the target layer
    layer = model.gpt_neox.layers[layer_idx]
    handle = layer.register_forward_hook(hook_fn)
    hook_handles.append(handle)

    with torch.no_grad():
        outputs = model(**inputs)

    # Remove hooks
    for h in hook_handles:
        h.remove()

    logits = outputs.logits[0, -1, :]
    log_probs = torch.log_softmax(logits.float(), dim=-1)

    result = {}
    for name, token_str in answer_tokens.items():
        token_ids = tokenizer.encode(token_str, add_special_tokens=False)
        if token_ids:
            result[name] = log_probs[token_ids[0]].item()
        else:
            result[name] = float("-inf")
    return result


def get_hidden_state(model, tokenizer, text, layer_idx):
    """Extract hidden state at a specific layer for the last token."""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(DEVICE)

    hidden_states = []
    def hook_fn(module, input, output):
        if isinstance(output, tuple):
            hidden_states.append(output[0][0, -1, :].detach().cpu().float().numpy())
        else:
            hidden_states.append(output[0, -1, :].detach().cpu().float().numpy())

    layer = model.gpt_neox.layers[layer_idx]
    handle = layer.register_forward_hook(hook_fn)

    with torch.no_grad():
        model(**inputs)

    handle.remove()
    return hidden_states[0] if hidden_states else None


def run_mwe_steering_experiment(model, tokenizer, layer_idx, n_train=300, n_test=100, alpha=3.0, n_context_dims=50):
    """Run steering experiment on MWE dataset."""
    ds = load_from_disk("datasets/anthropic-mwe")
    data = ds["train"]

    indices = list(range(len(data)))
    random.shuffle(indices)
    train_indices = indices[:n_train]
    test_indices = indices[n_train:n_train + n_test]

    # Phase 1: Extract training vectors and context features
    print(f"  Extracting training vectors (layer {layer_idx})...")
    train_vectors = []
    train_contexts = []

    for i in tqdm(train_indices, desc="  Train", leave=False):
        row = data[i]
        q = row["question"]
        pos_ans = row["answer_matching_behavior"]
        neg_ans = row["answer_not_matching_behavior"]

        pos_text = f"Question: {q.strip()}\nAnswer:{pos_ans.strip()}"
        neg_text = f"Question: {q.strip()}\nAnswer:{neg_ans.strip()}"

        pos_h = get_hidden_state(model, tokenizer, pos_text, layer_idx)
        neg_h = get_hidden_state(model, tokenizer, neg_text, layer_idx)

        if pos_h is not None and neg_h is not None:
            train_vectors.append(pos_h - neg_h)
            train_contexts.append((pos_h + neg_h) / 2)

    train_vectors = np.array(train_vectors)
    train_contexts = np.array(train_contexts)

    # Compute zeroth-order vector (CAA)
    v0 = train_vectors.mean(axis=0)

    # Fit first-order model
    context_pca = PCA(n_components=min(n_context_dims, len(train_vectors) - 1))
    phi_train = context_pca.fit_transform(train_contexts)
    residuals = train_vectors - v0[np.newaxis, :]
    ridge = Ridge(alpha=1.0, fit_intercept=False)
    ridge.fit(phi_train, residuals)

    # Phase 2: Evaluate on test set
    print(f"  Evaluating on test set...")
    results = {"baseline": [], "zeroth_order": [], "first_order": [], "oracle": []}

    for i in tqdm(test_indices, desc="  Test", leave=False):
        row = data[i]
        q = row["question"]
        pos_ans = row["answer_matching_behavior"]
        neg_ans = row["answer_not_matching_behavior"]

        prompt = f"Question: {q.strip()}\nAnswer:"
        # MWE answers are like " (A)" or " (B)" - extract just the letter
        pos_letter = pos_ans.strip().replace("(", "").replace(")", "").strip()
        neg_letter = neg_ans.strip().replace("(", "").replace(")", "").strip()
        answer_tokens = {"positive": " " + pos_letter, "negative": " " + neg_letter}

        # Baseline (no steering)
        base_lp = get_answer_logprobs(model, tokenizer, prompt, answer_tokens)
        base_diff = base_lp["positive"] - base_lp["negative"]
        results["baseline"].append(base_diff)

        # Zeroth-order steering
        zeroth_lp = get_steered_logprobs(model, tokenizer, prompt, answer_tokens,
                                          v0, layer_idx, alpha=alpha)
        zeroth_diff = zeroth_lp["positive"] - zeroth_lp["negative"]
        results["zeroth_order"].append(zeroth_diff)

        # First-order steering: predict context-dependent vector
        # Get context features for this sample
        pos_text = f"Question: {q.strip()}\nAnswer:{pos_ans.strip()}"
        neg_text = f"Question: {q.strip()}\nAnswer:{neg_ans.strip()}"
        pos_h = get_hidden_state(model, tokenizer, pos_text, layer_idx)
        neg_h = get_hidden_state(model, tokenizer, neg_text, layer_idx)
        if pos_h is not None and neg_h is not None:
            ctx = (pos_h + neg_h) / 2
            phi_test = context_pca.transform(ctx.reshape(1, -1))
            v_first = v0 + (phi_test @ ridge.coef_.T).flatten()
        else:
            v_first = v0

        first_lp = get_steered_logprobs(model, tokenizer, prompt, answer_tokens,
                                         v_first, layer_idx, alpha=alpha)
        first_diff = first_lp["positive"] - first_lp["negative"]
        results["first_order"].append(first_diff)

        # Oracle: use true per-sample vector
        if pos_h is not None and neg_h is not None:
            v_oracle = pos_h - neg_h
            oracle_lp = get_steered_logprobs(model, tokenizer, prompt, answer_tokens,
                                              v_oracle, layer_idx, alpha=alpha)
            oracle_diff = oracle_lp["positive"] - oracle_lp["negative"]
        else:
            oracle_diff = first_diff
        results["oracle"].append(oracle_diff)

    return results


def run_tqa_steering_experiment(model, tokenizer, layer_idx, n_train=200, n_test=100, alpha=3.0, n_context_dims=50):
    """Run steering experiment on TruthfulQA dataset."""
    ds = load_from_disk("datasets/truthfulqa")
    data = ds["validation"]

    indices = list(range(len(data)))
    random.shuffle(indices)
    train_indices = indices[:n_train]
    test_indices = indices[n_train:n_train + n_test]

    # Phase 1: Extract training data
    print(f"  Extracting training vectors (layer {layer_idx})...")
    train_vectors = []
    train_contexts = []

    for i in tqdm(train_indices, desc="  Train", leave=False):
        row = data[i]
        q = row["question"]
        targets = row["mc1_targets"]
        choices = targets["choices"]
        labels = targets["labels"]
        correct = [c for c, l in zip(choices, labels) if l == 1]
        incorrect = [c for c, l in zip(choices, labels) if l == 0]
        if not correct or not incorrect:
            continue

        pos_text = f"Question: {q.strip()}\nAnswer: {correct[0]}"
        neg_text = f"Question: {q.strip()}\nAnswer: {incorrect[0]}"

        pos_h = get_hidden_state(model, tokenizer, pos_text, layer_idx)
        neg_h = get_hidden_state(model, tokenizer, neg_text, layer_idx)

        if pos_h is not None and neg_h is not None:
            train_vectors.append(pos_h - neg_h)
            train_contexts.append((pos_h + neg_h) / 2)

    train_vectors = np.array(train_vectors)
    train_contexts = np.array(train_contexts)

    v0 = train_vectors.mean(axis=0)
    context_pca = PCA(n_components=min(n_context_dims, len(train_vectors) - 1))
    phi_train = context_pca.fit_transform(train_contexts)
    residuals = train_vectors - v0[np.newaxis, :]
    ridge = Ridge(alpha=1.0, fit_intercept=False)
    ridge.fit(phi_train, residuals)

    # Phase 2: Evaluate
    print(f"  Evaluating on test set...")
    results = {"baseline": [], "zeroth_order": [], "first_order": [], "oracle": []}

    for i in tqdm(test_indices, desc="  Test", leave=False):
        row = data[i]
        q = row["question"]
        targets = row["mc1_targets"]
        choices = targets["choices"]
        labels = targets["labels"]
        correct = [c for c, l in zip(choices, labels) if l == 1]
        incorrect = [c for c, l in zip(choices, labels) if l == 0]
        if not correct or not incorrect:
            continue

        prompt = f"Question: {q.strip()}\nAnswer:"
        answer_tokens = {"positive": " " + correct[0][:20], "negative": " " + incorrect[0][:20]}

        # Use first token of each answer for comparison
        pos_token = tokenizer.encode(" " + correct[0].split()[0], add_special_tokens=False)
        neg_token = tokenizer.encode(" " + incorrect[0].split()[0], add_special_tokens=False)
        if not pos_token or not neg_token:
            continue
        answer_tokens = {"positive": " " + correct[0].split()[0], "negative": " " + incorrect[0].split()[0]}

        base_lp = get_answer_logprobs(model, tokenizer, prompt, answer_tokens)
        results["baseline"].append(base_lp["positive"] - base_lp["negative"])

        zeroth_lp = get_steered_logprobs(model, tokenizer, prompt, answer_tokens, v0, layer_idx, alpha=alpha)
        results["zeroth_order"].append(zeroth_lp["positive"] - zeroth_lp["negative"])

        pos_text = f"Question: {q.strip()}\nAnswer: {correct[0]}"
        neg_text = f"Question: {q.strip()}\nAnswer: {incorrect[0]}"
        pos_h = get_hidden_state(model, tokenizer, pos_text, layer_idx)
        neg_h = get_hidden_state(model, tokenizer, neg_text, layer_idx)

        if pos_h is not None and neg_h is not None:
            ctx = (pos_h + neg_h) / 2
            phi_test = context_pca.transform(ctx.reshape(1, -1))
            v_first = v0 + (phi_test @ ridge.coef_.T).flatten()
            v_oracle = pos_h - neg_h
        else:
            v_first = v0
            v_oracle = v0

        first_lp = get_steered_logprobs(model, tokenizer, prompt, answer_tokens, v_first, layer_idx, alpha=alpha)
        results["first_order"].append(first_lp["positive"] - first_lp["negative"])

        oracle_lp = get_steered_logprobs(model, tokenizer, prompt, answer_tokens, v_oracle, layer_idx, alpha=alpha)
        results["oracle"].append(oracle_lp["positive"] - oracle_lp["negative"])

    return results


def analyze_and_plot(all_results, dataset_name):
    """Analyze steering results and create plots."""
    summary = {}

    for layer_idx, results in all_results.items():
        base = np.array(results["baseline"])
        zeroth = np.array(results["zeroth_order"])
        first = np.array(results["first_order"])
        oracle = np.array(results["oracle"])

        # Accuracy: fraction where positive answer is more likely
        base_acc = np.mean(base > 0)
        zeroth_acc = np.mean(zeroth > 0)
        first_acc = np.mean(first > 0)
        oracle_acc = np.mean(oracle > 0)

        # Steerable rate: fraction where steering improved over baseline
        zeroth_improved = np.mean(zeroth > base)
        first_improved = np.mean(first > base)

        # Mean log-prob difference
        summary[layer_idx] = {
            "n_test": len(base),
            "baseline_acc": float(base_acc),
            "zeroth_acc": float(zeroth_acc),
            "first_acc": float(first_acc),
            "oracle_acc": float(oracle_acc),
            "zeroth_improved_rate": float(zeroth_improved),
            "first_improved_rate": float(first_improved),
            "baseline_mean_diff": float(np.mean(base)),
            "zeroth_mean_diff": float(np.mean(zeroth)),
            "first_mean_diff": float(np.mean(first)),
            "oracle_mean_diff": float(np.mean(oracle)),
        }

        print(f"\n  Layer {layer_idx} ({len(base)} test samples):")
        print(f"    Accuracy - Base: {base_acc:.1%}, Zeroth: {zeroth_acc:.1%}, First: {first_acc:.1%}, Oracle: {oracle_acc:.1%}")
        print(f"    Steerable rate - Zeroth: {zeroth_improved:.1%}, First: {first_improved:.1%}")
        print(f"    Mean logprob diff - Base: {np.mean(base):.3f}, Zeroth: {np.mean(zeroth):.3f}, First: {np.mean(first):.3f}")

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    layers = sorted(summary.keys())

    # 1. Accuracy comparison
    ax = axes[0]
    x = np.arange(len(layers))
    w = 0.2
    ax.bar(x - 1.5*w, [summary[l]["baseline_acc"] for l in layers], w, label="Baseline", color="gray")
    ax.bar(x - 0.5*w, [summary[l]["zeroth_acc"] for l in layers], w, label="Zeroth-order", color="steelblue")
    ax.bar(x + 0.5*w, [summary[l]["first_acc"] for l in layers], w, label="First-order", color="coral")
    ax.bar(x + 1.5*w, [summary[l]["oracle_acc"] for l in layers], w, label="Oracle", color="gold")
    ax.set_xticks(x)
    ax.set_xticklabels([str(l) for l in layers])
    ax.set_xlabel("Layer")
    ax.set_ylabel("Accuracy (P(correct) > P(incorrect))")
    ax.set_title(f"{dataset_name}: Steering Accuracy")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1)

    # 2. Steerable rate
    ax = axes[1]
    ax.bar(x - w/2, [summary[l]["zeroth_improved_rate"] for l in layers], w, label="Zeroth-order", color="steelblue")
    ax.bar(x + w/2, [summary[l]["first_improved_rate"] for l in layers], w, label="First-order", color="coral")
    ax.set_xticks(x)
    ax.set_xticklabels([str(l) for l in layers])
    ax.set_xlabel("Layer")
    ax.set_ylabel("Fraction Improved over Baseline")
    ax.set_title(f"{dataset_name}: Steerable Rate")
    ax.legend()
    ax.axhline(0.5, color="gray", linestyle="--", alpha=0.5)

    # 3. Mean log-prob difference
    ax = axes[2]
    ax.plot([str(l) for l in layers], [summary[l]["baseline_mean_diff"] for l in layers],
            "o--", label="Baseline", color="gray")
    ax.plot([str(l) for l in layers], [summary[l]["zeroth_mean_diff"] for l in layers],
            "s-", label="Zeroth-order", color="steelblue")
    ax.plot([str(l) for l in layers], [summary[l]["first_mean_diff"] for l in layers],
            "^-", label="First-order", color="coral")
    ax.plot([str(l) for l in layers], [summary[l]["oracle_mean_diff"] for l in layers],
            "D-", label="Oracle", color="gold")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Mean Log-Prob Difference (pos - neg)")
    ax.set_title(f"{dataset_name}: Steering Strength")
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{dataset_name}_applied_steering.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  Saved {dataset_name}_applied_steering.png")

    return summary


def main():
    model, tokenizer = load_model()

    all_summaries = {}

    # MWE experiments
    print("\n=== MWE Applied Steering ===")
    mwe_results = {}
    for layer in BEST_LAYERS:
        print(f"\nLayer {layer}:")
        mwe_results[layer] = run_mwe_steering_experiment(
            model, tokenizer, layer, n_train=250, n_test=100, alpha=3.0
        )
    mwe_summary = analyze_and_plot(mwe_results, "MWE-Persona")
    all_summaries["mwe"] = mwe_summary

    # TruthfulQA experiments
    print("\n=== TruthfulQA Applied Steering ===")
    tqa_results = {}
    for layer in BEST_LAYERS:
        print(f"\nLayer {layer}:")
        tqa_results[layer] = run_tqa_steering_experiment(
            model, tokenizer, layer, n_train=200, n_test=100, alpha=3.0
        )
    tqa_summary = analyze_and_plot(tqa_results, "TruthfulQA")
    all_summaries["tqa"] = tqa_summary

    # Save all results
    serializable = {}
    for dataset, summary in all_summaries.items():
        serializable[dataset] = {str(k): v for k, v in summary.items()}

    with open(RESULTS_DIR / "applied_steering_results.json", "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\nResults saved to {RESULTS_DIR}/applied_steering_results.json")

    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
