# Research Plan: Conditional Steering Vectors

## Motivation & Novelty Assessment

### Why This Research Matters
Steering vectors are one of the most promising lightweight techniques for controlling LLM behavior at inference time. However, the standard approach (CAA) applies a fixed vector uniformly regardless of input context, and recent work (Tan et al., 2024; Braun et al., 2025) has shown this is unreliable — steering fails or even reverses on many inputs. Understanding *how* the effective steering direction varies with context is fundamental to both improving steering methods and understanding how LLMs represent concepts internally.

### Gap in Existing Work
The literature reveals a spectrum: static vectors (CAA), binary conditional steering (CAST), input-adaptive magnitude (IDS, DAC), input-adaptive direction (SADI), and fully nonlinear vector fields (SVF). However, **no work has tested whether a simple linear (first-order) model of context-dependence captures the majority of the variance**. This is the natural "Taylor expansion" between zeroth-order (static) and nonlinear (SVF). If a first-order model explains most of the variance, it would:
1. Provide a principled, interpretable middle ground
2. Reveal which contextual features drive steering variation
3. Be computationally cheap (linear projection vs. MLP)

### Our Novel Contribution
We propose and test the **first-order steering vector hypothesis**: that the effective steering direction for a concept varies approximately linearly with measurable contextual features. Formally:

```
v_effective(x) ≈ v₀ + J · φ(x)
```

Where v₀ is the static (zeroth-order) CAA vector, J is a Jacobian matrix, and φ(x) are contextual features extracted from the input's activations. We measure what fraction of per-sample steering vector variance is explained by this first-order term.

### Experiment Justification
- **Experiment 1 (Per-sample vector analysis)**: Extract per-sample steering vectors and measure their variance. This establishes whether there IS meaningful variation to explain.
- **Experiment 2 (First-order fit)**: Fit v_eff = v₀ + J·φ(x) and measure R² compared to zeroth-order. This directly tests the hypothesis.
- **Experiment 3 (Steering effectiveness)**: Apply zeroth-order vs first-order vectors and compare MCQ accuracy. This tests whether the theoretical improvement translates to practical gains.

## Research Question
Do effective steering vectors in language models vary linearly with contextual features, and does modeling this first-order dependence improve steering reliability?

## Hypothesis Decomposition
1. **H1**: Per-sample steering vectors (activation differences on contrastive pairs) exhibit significant variance across inputs within a behavioral category — they are NOT well-approximated by a single mean vector.
2. **H2**: A substantial fraction of this variance is explained by a linear function of the input's activation features (PCA components).
3. **H3**: Applying context-dependent (first-order) steering vectors improves per-sample steering accuracy compared to static (zeroth-order) vectors.

## Proposed Methodology

### Approach
1. Load Llama-2-7B-Chat on GPU
2. Use Anthropic MWE dataset (multiple behavioral categories)
3. For each category, extract per-sample activation differences at key layers
4. Analyze the structure of these differences: PCA, variance decomposition
5. Fit first-order model using input activations as contextual features
6. Compare steering effectiveness: zeroth-order vs. first-order

### Model Choice
Llama-2-7B-Chat: most widely benchmarked in steering literature, compatible with all baseline code, fits comfortably on one A6000 (13GB in fp16).

### Dataset
Anthropic MWE: 3,252 examples across multiple behavioral categories. Each has contrastive pairs (matching/not-matching behavior), which is exactly what we need for steering vector extraction.

### Experimental Steps

**Step 1: Activation Extraction**
- For each MWE category, run both answer choices through the model
- Record residual stream activations at layers 10-20 (sweep)
- Compute per-sample steering vectors: v_i = act(positive_i) - act(negative_i)

**Step 2: Variance Analysis**
- Compute mean vector v₀ = mean(v_i) (this is the CAA vector)
- Compute residuals: r_i = v_i - v₀
- Measure ||r_i||² / ||v_i||² — fraction of variance NOT explained by zeroth-order
- PCA on {v_i} to characterize the subspace of variation

**Step 3: First-Order Model**
- Extract contextual features φ(x_i) from input activations (PCA of prompt activations)
- Fit J via ridge regression: v_i ≈ v₀ + J · φ(x_i)
- Compute R² for zeroth-order vs. first-order
- Cross-validate to avoid overfitting

**Step 4: Steering Application**
- For held-out test samples, predict steering vector using first-order model
- Apply both zeroth-order and first-order steering
- Compare MCQ accuracy (probability of target answer)

### Baselines
1. **Zeroth-order (CAA)**: Static mean-difference vector
2. **Random direction control**: Random vectors of same norm (negative control)
3. **Oracle per-sample**: Using the actual per-sample difference (upper bound)

### Evaluation Metrics
1. **Explained variance (R²)**: Fraction of per-sample vector variance captured
2. **MCQ accuracy**: P(correct answer | steered) for target behavior
3. **Steerable rate**: Fraction of samples where steering moves probability in correct direction
4. **Cosine similarity**: Between predicted and actual per-sample vectors

### Statistical Analysis Plan
- Bootstrap confidence intervals (1000 resamples) for all metrics
- Paired t-test comparing zeroth vs first-order accuracy per-sample
- Significance level α = 0.05 with Bonferroni correction across categories

## Expected Outcomes
- **If H1 supported**: Per-sample vectors will show >30% variance not explained by mean
- **If H2 supported**: First-order model R² > 0.3 (explaining meaningful variance beyond mean)
- **If H3 supported**: First-order steering improves accuracy by >3% over CAA

Negative results are also valuable — if zeroth-order explains >90% of variance, it validates that static vectors are sufficient for these behavioral categories.

## Timeline
1. Environment + data setup: 15 min
2. Activation extraction: 30 min
3. Variance analysis + first-order fit: 30 min
4. Steering application experiments: 30 min
5. Analysis + visualization: 30 min
6. Documentation: 20 min

## Potential Challenges
- Memory constraints for storing all activations (mitigate: process in batches, use fp16)
- MWE categories may have too few samples for reliable regression (mitigate: use PCA to reduce φ dimensionality)
- First-order model may overfit (mitigate: ridge regression + cross-validation)

## Success Criteria
The research succeeds if we can:
1. Quantify how much per-sample steering vectors vary (establishing the problem)
2. Measure what fraction of that variation is linear in context (testing the hypothesis)
3. Show whether this translates to improved steering (practical impact)
Even null results are informative.
