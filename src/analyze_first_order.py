"""
Analyze steering vector variance and test the first-order hypothesis.

For each dataset and layer:
1. Compute zeroth-order (mean) steering vector
2. Measure per-sample variance not explained by the mean
3. Fit first-order model: v_eff(x) = v0 + J * phi(x)
4. Compare explained variance: zeroth-order vs. first-order
5. Evaluate steering effectiveness with both models
"""

import json
import random
import numpy as np
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")
FIGURES_DIR.mkdir(exist_ok=True)

TARGET_LAYERS = [8, 12, 16, 20, 24, 28]


def load_activations(dataset_prefix, layer):
    """Load saved activation data for a dataset and layer."""
    data = np.load(RESULTS_DIR / f"{dataset_prefix}_activations_layer{layer}.npz")
    return {
        "vectors": data["vectors"],           # (N, d) per-sample steering vectors
        "positive_acts": data["positive_acts"],
        "negative_acts": data["negative_acts"],
        "prompt_acts": data["prompt_acts"],    # (N, d) context activations
    }


def analyze_variance_structure(vectors, dataset_name, layer):
    """Analyze the variance structure of per-sample steering vectors."""
    N, d = vectors.shape
    mean_vec = vectors.mean(axis=0)  # CAA vector (zeroth-order)

    # Residuals from mean
    residuals = vectors - mean_vec[np.newaxis, :]

    # Total variance (sum of squared norms)
    total_var = np.sum(vectors ** 2)
    mean_var = N * np.sum(mean_vec ** 2)  # Variance explained by mean direction
    residual_var = np.sum(residuals ** 2)

    # Fraction of variance NOT explained by mean
    frac_unexplained = residual_var / total_var

    # Per-sample cosine similarity with mean
    norms = np.linalg.norm(vectors, axis=1)
    mean_norm = np.linalg.norm(mean_vec)
    if mean_norm > 0:
        cosines = vectors @ mean_vec / (norms * mean_norm + 1e-10)
    else:
        cosines = np.zeros(N)

    # PCA on steering vectors to see dimensionality of variation
    pca = PCA(n_components=min(50, N, d))
    pca.fit(vectors)
    explained_ratio = pca.explained_variance_ratio_

    return {
        "n_samples": N,
        "hidden_dim": d,
        "total_var": float(total_var),
        "mean_var": float(mean_var),
        "residual_var": float(residual_var),
        "frac_unexplained": float(frac_unexplained),
        "cosine_with_mean": {
            "mean": float(np.mean(cosines)),
            "std": float(np.std(cosines)),
            "min": float(np.min(cosines)),
            "max": float(np.max(cosines)),
            "median": float(np.median(cosines)),
        },
        "pca_explained_ratio": explained_ratio.tolist()[:20],
        "cosines": cosines,
    }


def fit_first_order_model(vectors, context_features, n_context_dims=50, alpha=1.0):
    """
    Fit first-order model: v_eff(x) = v0 + J * phi(x)

    Args:
        vectors: (N, d) per-sample steering vectors
        context_features: (N, d) raw context activations
        n_context_dims: Number of PCA dimensions for context
        alpha: Ridge regression regularization

    Returns:
        Dict with model parameters and R² scores
    """
    N, d = vectors.shape

    # Reduce context dimensionality via PCA
    context_pca = PCA(n_components=min(n_context_dims, N - 1, context_features.shape[1]))
    phi = context_pca.fit_transform(context_features)  # (N, k)
    k = phi.shape[1]

    mean_vec = vectors.mean(axis=0)
    residuals = vectors - mean_vec[np.newaxis, :]

    # Cross-validated R² for first-order model
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)

    zeroth_r2_scores = []
    first_r2_scores = []
    cosine_improvements = []

    for train_idx, test_idx in kf.split(phi):
        phi_train, phi_test = phi[train_idx], phi[test_idx]
        vec_train, vec_test = vectors[train_idx], vectors[test_idx]

        # Zeroth-order: just the mean of training set
        v0_train = vec_train.mean(axis=0)

        # First-order: fit J via ridge regression
        # v_i - v0 = J * phi_i => residuals = J * phi
        res_train = vec_train - v0_train[np.newaxis, :]
        ridge = Ridge(alpha=alpha, fit_intercept=False)
        ridge.fit(phi_train, res_train)
        J = ridge.coef_  # (d, k)

        # Predict on test set
        pred_zeroth = np.tile(v0_train, (len(test_idx), 1))
        pred_first = v0_train[np.newaxis, :] + phi_test @ J.T

        # R² on test set
        ss_total = np.sum((vec_test - vec_test.mean(axis=0)) ** 2)
        ss_res_zeroth = np.sum((vec_test - pred_zeroth) ** 2)
        ss_res_first = np.sum((vec_test - pred_first) ** 2)

        r2_zeroth = 1 - ss_res_zeroth / ss_total if ss_total > 0 else 0
        r2_first = 1 - ss_res_first / ss_total if ss_total > 0 else 0

        zeroth_r2_scores.append(r2_zeroth)
        first_r2_scores.append(r2_first)

        # Per-sample cosine similarity improvement
        for j, ti in enumerate(test_idx):
            true_vec = vec_test[j]
            norm_true = np.linalg.norm(true_vec)
            if norm_true < 1e-10:
                continue
            cos_zeroth = np.dot(true_vec, pred_zeroth[j]) / (norm_true * np.linalg.norm(pred_zeroth[j]) + 1e-10)
            cos_first = np.dot(true_vec, pred_first[j]) / (norm_true * np.linalg.norm(pred_first[j]) + 1e-10)
            cosine_improvements.append(cos_first - cos_zeroth)

    return {
        "n_context_dims": k,
        "context_pca_explained_var": float(sum(context_pca.explained_variance_ratio_)),
        "zeroth_order_r2": {
            "mean": float(np.mean(zeroth_r2_scores)),
            "std": float(np.std(zeroth_r2_scores)),
            "folds": [float(x) for x in zeroth_r2_scores],
        },
        "first_order_r2": {
            "mean": float(np.mean(first_r2_scores)),
            "std": float(np.std(first_r2_scores)),
            "folds": [float(x) for x in first_r2_scores],
        },
        "r2_improvement": float(np.mean(first_r2_scores) - np.mean(zeroth_r2_scores)),
        "cosine_improvement": {
            "mean": float(np.mean(cosine_improvements)),
            "std": float(np.std(cosine_improvements)),
            "median": float(np.median(cosine_improvements)),
            "frac_positive": float(np.mean(np.array(cosine_improvements) > 0)),
        },
    }


def evaluate_steering_effectiveness(vectors, context_features, n_context_dims=50, alpha=1.0):
    """
    Evaluate if first-order steering vectors are more effective than zeroth-order.

    Uses held-out data to predict steering vectors and measures how well
    the predicted vector aligns with the actual per-sample vector.
    """
    N, d = vectors.shape

    # PCA on context
    context_pca = PCA(n_components=min(n_context_dims, N - 1, context_features.shape[1]))
    phi = context_pca.fit_transform(context_features)

    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)

    results_zeroth = []
    results_first = []
    results_oracle = []

    for train_idx, test_idx in kf.split(phi):
        phi_train, phi_test = phi[train_idx], phi[test_idx]
        vec_train, vec_test = vectors[train_idx], vectors[test_idx]

        v0 = vec_train.mean(axis=0)
        res_train = vec_train - v0[np.newaxis, :]
        ridge = Ridge(alpha=alpha, fit_intercept=False)
        ridge.fit(phi_train, res_train)

        for j, ti in enumerate(test_idx):
            true_vec = vec_test[j]
            true_norm = np.linalg.norm(true_vec)
            if true_norm < 1e-10:
                continue

            # Zeroth-order prediction: just the mean
            pred_z = v0
            # First-order prediction
            pred_f = v0 + phi_test[j] @ ridge.coef_.T

            # Cosine similarity with true vector (direction accuracy)
            cos_z = np.dot(true_vec, pred_z) / (true_norm * np.linalg.norm(pred_z) + 1e-10)
            cos_f = np.dot(true_vec, pred_f) / (true_norm * np.linalg.norm(pred_f) + 1e-10)

            # Norm ratio (magnitude accuracy)
            norm_z = np.linalg.norm(pred_z) / true_norm
            norm_f = np.linalg.norm(pred_f) / true_norm

            results_zeroth.append({"cosine": cos_z, "norm_ratio": norm_z})
            results_first.append({"cosine": cos_f, "norm_ratio": norm_f})
            results_oracle.append({"cosine": 1.0, "norm_ratio": 1.0})

    def summarize(results):
        cosines = [r["cosine"] for r in results]
        norms = [r["norm_ratio"] for r in results]
        return {
            "cosine_mean": float(np.mean(cosines)),
            "cosine_std": float(np.std(cosines)),
            "cosine_median": float(np.median(cosines)),
            "norm_ratio_mean": float(np.mean(norms)),
            "norm_ratio_std": float(np.std(norms)),
        }

    return {
        "zeroth_order": summarize(results_zeroth),
        "first_order": summarize(results_first),
        "n_test_samples": len(results_zeroth),
    }


def sweep_context_dims(vectors, context_features, dims_to_try=[5, 10, 20, 50, 100]):
    """Sweep over number of context dimensions to find optimal."""
    results = {}
    for n_dims in dims_to_try:
        if n_dims >= vectors.shape[0] - 1:
            continue
        fo = fit_first_order_model(vectors, context_features, n_context_dims=n_dims)
        results[n_dims] = {
            "r2_first": fo["first_order_r2"]["mean"],
            "r2_zeroth": fo["zeroth_order_r2"]["mean"],
            "improvement": fo["r2_improvement"],
        }
    return results


def plot_variance_analysis(var_results, dataset_name):
    """Plot variance analysis results across layers."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    layers = sorted(var_results.keys())

    # 1. Fraction unexplained by mean
    ax = axes[0, 0]
    fracs = [var_results[l]["frac_unexplained"] for l in layers]
    ax.bar([str(l) for l in layers], fracs, color="steelblue")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Fraction Unexplained")
    ax.set_title(f"{dataset_name}: Variance NOT Explained by Mean Vector")
    ax.set_ylim(0, 1)
    for i, v in enumerate(fracs):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)

    # 2. Cosine similarity distribution with mean (pick best layer)
    ax = axes[0, 1]
    best_layer = layers[len(layers) // 2]  # middle layer
    cosines = var_results[best_layer]["cosines"]
    ax.hist(cosines, bins=40, color="steelblue", edgecolor="white", alpha=0.8)
    ax.axvline(np.mean(cosines), color="red", linestyle="--", label=f"Mean={np.mean(cosines):.3f}")
    ax.set_xlabel("Cosine Similarity with Mean Vector")
    ax.set_ylabel("Count")
    ax.set_title(f"{dataset_name}: Per-Sample Alignment with Mean (Layer {best_layer})")
    ax.legend()

    # 3. PCA explained variance
    ax = axes[1, 0]
    for l in layers:
        cumvar = np.cumsum(var_results[l]["pca_explained_ratio"])
        ax.plot(range(1, len(cumvar) + 1), cumvar, label=f"Layer {l}", marker="o", markersize=3)
    ax.set_xlabel("Number of PCA Components")
    ax.set_ylabel("Cumulative Explained Variance")
    ax.set_title(f"{dataset_name}: PCA of Steering Vectors")
    ax.legend(fontsize=8)
    ax.set_xlim(0, 20)

    # 4. Cosine stats across layers
    ax = axes[1, 1]
    means = [var_results[l]["cosine_with_mean"]["mean"] for l in layers]
    stds = [var_results[l]["cosine_with_mean"]["std"] for l in layers]
    ax.errorbar([str(l) for l in layers], means, yerr=stds, fmt="o-", capsize=5, color="steelblue")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Cosine Similarity")
    ax.set_title(f"{dataset_name}: Mean Cosine Similarity with CAA Vector")
    ax.set_ylim(-0.2, 1.0)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{dataset_name}_variance_analysis.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {dataset_name}_variance_analysis.png")


def plot_first_order_comparison(fo_results, dataset_name):
    """Plot first-order model R² comparison across layers."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    layers = sorted(fo_results.keys())

    # 1. R² comparison: zeroth vs first order
    ax = axes[0]
    r2_z = [fo_results[l]["zeroth_order_r2"]["mean"] for l in layers]
    r2_f = [fo_results[l]["first_order_r2"]["mean"] for l in layers]
    r2_z_std = [fo_results[l]["zeroth_order_r2"]["std"] for l in layers]
    r2_f_std = [fo_results[l]["first_order_r2"]["std"] for l in layers]

    x = np.arange(len(layers))
    w = 0.35
    ax.bar(x - w/2, r2_z, w, yerr=r2_z_std, label="Zeroth-order (CAA)", color="steelblue", capsize=3)
    ax.bar(x + w/2, r2_f, w, yerr=r2_f_std, label="First-order", color="coral", capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels([str(l) for l in layers])
    ax.set_xlabel("Layer")
    ax.set_ylabel("Cross-validated R²")
    ax.set_title(f"{dataset_name}: R² Comparison")
    ax.legend()

    # 2. R² improvement
    ax = axes[1]
    improvements = [fo_results[l]["r2_improvement"] for l in layers]
    colors = ["coral" if v > 0 else "steelblue" for v in improvements]
    ax.bar([str(l) for l in layers], improvements, color=colors)
    ax.set_xlabel("Layer")
    ax.set_ylabel("R² Improvement (First - Zeroth)")
    ax.set_title(f"{dataset_name}: First-Order Improvement")
    ax.axhline(0, color="black", linewidth=0.5)

    # 3. Cosine improvement distribution (best layer)
    ax = axes[2]
    cos_imp = [fo_results[l]["cosine_improvement"]["mean"] for l in layers]
    cos_std = [fo_results[l]["cosine_improvement"]["std"] for l in layers]
    frac_pos = [fo_results[l]["cosine_improvement"]["frac_positive"] for l in layers]

    ax.bar([str(l) for l in layers], cos_imp, yerr=cos_std, color="coral", capsize=3)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Mean Cosine Improvement")
    ax.set_title(f"{dataset_name}: Cosine Sim. Improvement")
    ax.axhline(0, color="black", linewidth=0.5)
    # Add fraction positive as text
    for i, (v, fp) in enumerate(zip(cos_imp, frac_pos)):
        ax.text(i, v + 0.005, f"{fp:.0%}", ha="center", fontsize=8, color="darkred")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{dataset_name}_first_order_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {dataset_name}_first_order_comparison.png")


def plot_steering_effectiveness(eff_results, dataset_name):
    """Plot steering effectiveness comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    layers = sorted(eff_results.keys())

    # Cosine accuracy
    ax = axes[0]
    cos_z = [eff_results[l]["zeroth_order"]["cosine_mean"] for l in layers]
    cos_f = [eff_results[l]["first_order"]["cosine_mean"] for l in layers]
    cos_z_std = [eff_results[l]["zeroth_order"]["cosine_std"] for l in layers]
    cos_f_std = [eff_results[l]["first_order"]["cosine_std"] for l in layers]

    x = np.arange(len(layers))
    w = 0.35
    ax.bar(x - w/2, cos_z, w, yerr=cos_z_std, label="Zeroth-order", color="steelblue", capsize=3)
    ax.bar(x + w/2, cos_f, w, yerr=cos_f_std, label="First-order", color="coral", capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels([str(l) for l in layers])
    ax.set_xlabel("Layer")
    ax.set_ylabel("Cosine Similarity with True Vector")
    ax.set_title(f"{dataset_name}: Direction Accuracy")
    ax.legend()

    # Norm ratio
    ax = axes[1]
    nr_z = [eff_results[l]["zeroth_order"]["norm_ratio_mean"] for l in layers]
    nr_f = [eff_results[l]["first_order"]["norm_ratio_mean"] for l in layers]

    ax.plot([str(l) for l in layers], nr_z, "o-", label="Zeroth-order", color="steelblue")
    ax.plot([str(l) for l in layers], nr_f, "s-", label="First-order", color="coral")
    ax.axhline(1.0, color="gray", linestyle="--", alpha=0.5, label="Ideal")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Predicted/True Norm Ratio")
    ax.set_title(f"{dataset_name}: Magnitude Accuracy")
    ax.legend()

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{dataset_name}_steering_effectiveness.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {dataset_name}_steering_effectiveness.png")


def plot_context_dim_sweep(sweep_results, dataset_name, layer):
    """Plot R² vs number of context dimensions."""
    fig, ax = plt.subplots(figsize=(8, 5))

    dims = sorted(sweep_results.keys())
    r2_z = [sweep_results[d]["r2_zeroth"] for d in dims]
    r2_f = [sweep_results[d]["r2_first"] for d in dims]

    ax.plot(dims, r2_z, "o--", label="Zeroth-order", color="steelblue")
    ax.plot(dims, r2_f, "s-", label="First-order", color="coral")
    ax.set_xlabel("Number of Context PCA Dimensions")
    ax.set_ylabel("Cross-validated R²")
    ax.set_title(f"{dataset_name} (Layer {layer}): R² vs Context Dimensionality")
    ax.legend()

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{dataset_name}_dim_sweep_layer{layer}.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {dataset_name}_dim_sweep_layer{layer}.png")


def run_analysis(dataset_prefix, dataset_name):
    """Run full analysis pipeline for a dataset."""
    print(f"\n{'='*60}")
    print(f"Analyzing: {dataset_name}")
    print(f"{'='*60}")

    all_results = {}
    var_results = {}
    fo_results = {}
    eff_results = {}

    for layer in TARGET_LAYERS:
        filepath = RESULTS_DIR / f"{dataset_prefix}_activations_layer{layer}.npz"
        if not filepath.exists():
            print(f"  Skipping layer {layer}: no data")
            continue

        data = load_activations(dataset_prefix, layer)
        vectors = data["vectors"]
        context = data["prompt_acts"]

        print(f"\n--- Layer {layer} ({vectors.shape[0]} samples, d={vectors.shape[1]}) ---")

        # 1. Variance structure
        var = analyze_variance_structure(vectors, dataset_name, layer)
        var_results[layer] = var
        print(f"  Unexplained variance: {var['frac_unexplained']:.4f}")
        print(f"  Mean cosine with CAA: {var['cosine_with_mean']['mean']:.4f} ± {var['cosine_with_mean']['std']:.4f}")

        # 2. First-order model
        fo = fit_first_order_model(vectors, context, n_context_dims=50)
        fo_results[layer] = fo
        print(f"  Zeroth-order R²: {fo['zeroth_order_r2']['mean']:.4f} ± {fo['zeroth_order_r2']['std']:.4f}")
        print(f"  First-order R²:  {fo['first_order_r2']['mean']:.4f} ± {fo['first_order_r2']['std']:.4f}")
        print(f"  R² improvement:  {fo['r2_improvement']:.4f}")
        print(f"  Cosine improvement: {fo['cosine_improvement']['mean']:.4f} ({fo['cosine_improvement']['frac_positive']:.0%} positive)")

        # 3. Steering effectiveness
        eff = evaluate_steering_effectiveness(vectors, context, n_context_dims=50)
        eff_results[layer] = eff
        print(f"  Direction accuracy (zeroth): {eff['zeroth_order']['cosine_mean']:.4f}")
        print(f"  Direction accuracy (first):  {eff['first_order']['cosine_mean']:.4f}")

    # Context dimension sweep on middle layer
    mid_layer = TARGET_LAYERS[len(TARGET_LAYERS) // 2]
    if mid_layer in var_results:
        data = load_activations(dataset_prefix, mid_layer)
        sweep = sweep_context_dims(data["vectors"], data["prompt_acts"],
                                    dims_to_try=[5, 10, 20, 50, 100, 200])
        plot_context_dim_sweep(sweep, dataset_name, mid_layer)
    else:
        sweep = {}

    # Generate plots
    if var_results:
        plot_variance_analysis(var_results, dataset_name)
    if fo_results:
        plot_first_order_comparison(fo_results, dataset_name)
    if eff_results:
        plot_steering_effectiveness(eff_results, dataset_name)

    # Statistical tests
    stat_results = {}
    for layer in fo_results:
        z_folds = fo_results[layer]["zeroth_order_r2"]["folds"]
        f_folds = fo_results[layer]["first_order_r2"]["folds"]
        if len(z_folds) >= 2 and len(f_folds) >= 2:
            t_stat, p_val = stats.ttest_rel(f_folds, z_folds)
            stat_results[layer] = {"t_stat": float(t_stat), "p_value": float(p_val)}

    all_results = {
        "dataset": dataset_name,
        "variance_analysis": {str(k): {kk: vv for kk, vv in v.items() if kk != "cosines"}
                              for k, v in var_results.items()},
        "first_order_model": {str(k): v for k, v in fo_results.items()},
        "steering_effectiveness": {str(k): v for k, v in eff_results.items()},
        "statistical_tests": {str(k): v for k, v in stat_results.items()},
        "context_dim_sweep": {str(k): v for k, v in sweep.items()} if sweep else {},
    }

    with open(RESULTS_DIR / f"{dataset_prefix}_analysis.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved analysis to {dataset_prefix}_analysis.json")

    return all_results


def main():
    print("=" * 60)
    print("First-Order Steering Vector Analysis")
    print("=" * 60)

    results = {}

    # Analyze MWE dataset (check for any target layer file)
    if (RESULTS_DIR / f"mwe_activations_layer{TARGET_LAYERS[0]}.npz").exists():
        results["mwe"] = run_analysis("mwe", "MWE-Persona")

    # Analyze TruthfulQA dataset
    if (RESULTS_DIR / f"tqa_activations_layer{TARGET_LAYERS[0]}.npz").exists():
        results["tqa"] = run_analysis("tqa", "TruthfulQA")

    # Summary comparison
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    for name, res in results.items():
        print(f"\n{res['dataset']}:")
        for layer_str, var in res["variance_analysis"].items():
            fo = res["first_order_model"].get(layer_str, {})
            eff = res["steering_effectiveness"].get(layer_str, {})
            stat = res["statistical_tests"].get(layer_str, {})

            print(f"  Layer {layer_str}:")
            print(f"    Unexplained by mean: {var['frac_unexplained']:.1%}")
            r2z = fo.get("zeroth_order_r2", {}).get("mean", 0)
            r2f = fo.get("first_order_r2", {}).get("mean", 0)
            print(f"    R² zeroth: {r2z:.4f}, first: {r2f:.4f} (Δ={r2f-r2z:+.4f})")
            if stat:
                print(f"    Paired t-test: t={stat['t_stat']:.3f}, p={stat['p_value']:.4f}")

    # Save summary
    with open(RESULTS_DIR / "full_analysis_summary.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nFull results saved to {RESULTS_DIR}/full_analysis_summary.json")


if __name__ == "__main__":
    main()
