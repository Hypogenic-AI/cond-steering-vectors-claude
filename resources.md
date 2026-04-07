# Resources Catalog

## Summary

This document catalogs all resources gathered for the Conditional Steering Vectors research project. The hypothesis is that linear representations in language models change over conversation context, and that first-order (linearly context-dependent) steering vectors exist as a natural extension of static (zeroth-order) steering vectors.

## Papers

Total papers downloaded: 19

| Title | Authors | Year | File | Key Info |
|-------|---------|------|------|----------|
| Activation Addition (ActAdd) | Turner et al. | 2023 | papers/2308.10248_activation_addition.pdf | Foundational static steering |
| Contrastive Activation Addition (CAA) | Rimsky et al. | 2023 | papers/2312.06681_contrastive_activation_addition.pdf | Standard baseline method |
| Inference-Time Intervention (ITI) | Li et al. | 2023 | papers/2306.03341_inference_time_intervention.pdf | Head-level truthfulness steering |
| Emergent Linear Representations | Nanda et al. | 2023 | papers/2309.00941_emergent_linear_representations.pdf | Linear representation hypothesis |
| Mean-Centring Steering | Jorgensen et al. | 2023 | papers/2312.03813_mean_centring_steering.pdf | Improved vector extraction |
| Refusal Single Direction | Arditi et al. | 2024 | papers/2406.11717_refusal_single_direction.pdf | 1D refusal subspace |
| Steering Vector Reliability | Tan et al. | 2024 | papers/2407.12404_steering_vectors_reliability.pdf | Per-sample reliability analysis |
| CAST: Conditional Steering | Lee et al. | 2024 | papers/2409.05907_conditional_activation_steering.pdf | Binary conditional steering |
| SADI: Dynamic Intervention | Wang et al. | 2024 | papers/2410.12299_sadi_dynamic_steering.pdf | Input-adaptive steering |
| Dynamic Activation Composition | Scalena et al. | 2024 | papers/2406.17563_dynamic_activation_composition.pdf | Per-step intensity modulation |
| BiPO: Personalized Steering | Cao et al. | 2024 | papers/2406.00045_bipo_personalized_steering.pdf | Preference-optimized vectors |
| Instruction-Following Steering | Stolfo et al. | 2024 | papers/2410.12877_instruction_following_steering.pdf | Instruction-specific vectors |
| SAE-Targeted Steering | Chalnev et al. | 2024 | papers/2411.02193_sae_targeted_steering.pdf | SAE-based targeted steering |
| RE-Control | Kong et al. | 2024 | papers/2406.05954_re_control.pdf | Control-theoretic steering |
| (Un)Reliability of Steering | Braun et al. | 2025 | papers/2505.22637_unreliability_steering_vectors.pdf | Why steering fails |
| In-Distribution Steering (IDS) | Vogels et al. | 2025 | papers/2510.13285_in_distribution_steering.pdf | Distribution-constrained adaptive |
| MERA | Hedstrom et al. | 2025 | papers/2510.13290_mera_steer_or_not.pdf | Selective steering with abstention |
| Linear Rep. Transferability | Bello et al. | 2025 | papers/2506.00653_linear_representation_transfer.pdf | Cross-model steering transfer |
| Steering Vector Fields (SVF) | Li et al. | 2026 | papers/2602.01654_steering_vector_fields.pdf | **Most relevant**: context-dependent vector fields |

See [papers/README.md](papers/README.md) for detailed descriptions.

## Datasets

Total datasets downloaded: 6

| Name | Source | Size | Task | Location | Notes |
|------|--------|------|------|----------|-------|
| TruthfulQA | HuggingFace | 817 examples | Truthfulness MCQ | datasets/truthfulqa/ | Standard benchmark |
| Anthropic MWE | HuggingFace | 3,252 examples | AI behavioral eval | datasets/anthropic-mwe/ | 40+ behavioral categories |
| Sorry-Bench | HuggingFace | 9,450 examples | Harmful prompt classification | datasets/sorry-bench/ | 45 harm categories |
| Alpaca | HuggingFace | 52,002 examples | Instruction following | datasets/alpaca/ | Harmless baseline |
| RealToxicityPrompts | HuggingFace | 99,442 examples | Toxicity evaluation | datasets/real-toxicity-prompts/ | Prompt toxicity scores |
| steering-bench | GitHub | 156,389 examples | Steering evaluation | datasets/steering-bench/ | 155 sub-datasets |

See [datasets/README.md](datasets/README.md) for detailed descriptions and download instructions.

## Code Repositories

Total repositories cloned: 6

| Name | URL | Purpose | Location | Notes |
|------|-----|---------|----------|-------|
| CAST (IBM) | github.com/IBM/activation-steering | Conditional activation steering | code/cast-activation-steering/ | ICLR 2025, installable library |
| steering-bench | github.com/dtch1997/steering-bench | Reliability evaluation framework | code/steering-bench/ | Per-sample steerability metrics |
| RE-Control | github.com/Lingkai-Kong/RE-Control | Control-theoretic representation editing | code/re-control/ | NeurIPS 2024 |
| llm-steer-instruct | github.com/microsoft/llm-steer-instruct | Instruction-following steering | code/llm-steer-instruct/ | ICLR 2025, compositionality |
| conceptorsteering | github.com/jorispos/conceptorsteering | Matrix-based conceptor steering | code/conceptor-steering/ | Boolean operations on steering |
| honest_llama (ITI) | github.com/likenneth/honest_llama | Head-level truthfulness intervention | code/honest-llama-iti/ | pyvene integration |

See [code/README.md](code/README.md) for detailed descriptions.

---

## Resource Gathering Notes

### Search Strategy
1. Used paper-finder service in diligent mode with queries: "steering vectors language models activation engineering" (56 results) and "linear representations language models context dependent features probing" (135 results)
2. Identified 19 most relevant papers based on relevance scores and direct connection to conditional steering hypothesis
3. Datasets selected based on usage across multiple key papers
4. Code repos selected to cover main baseline methods and the most relevant conditional steering implementations

### Selection Criteria
- Papers: Prioritized (a) directly relevant conditional/adaptive steering methods, (b) reliability/failure analysis that motivates our work, (c) foundational methods that serve as baselines
- Datasets: Selected those used by 2+ papers to enable cross-method comparison
- Code: Focused on implementations with clear APIs and active maintenance

### Challenges Encountered
- Sorry-Bench official dataset is gated; used ungated mirror
- Steering Vector Fields (SVF) paper has no public code repository yet
- Some paper-finder results were peripherally relevant (VLM steering, multilingual steering); filtered to core LLM text steering

### Gaps and Workarounds
- **SVF code unavailable**: Will need to reimplement the boundary MLP approach based on paper description
- **No existing first-order steering implementation**: Our hypothesis is novel; need to implement from scratch
- **Limited multi-turn conversation datasets**: Most steering evaluation uses single-turn; may need to construct multi-turn evaluation sets

---

## Recommendations for Experiment Design

Based on gathered resources, we recommend:

1. **Primary dataset(s)**:
   - **Anthropic MWE** for multi-category behavioral steering evaluation (most comprehensive)
   - **TruthfulQA** for truthfulness experiments and comparison with ITI/CAA baselines
   - **Sorry-Bench + Alpaca** for conditional steering experiments

2. **Baseline methods**:
   - CAA (zeroth-order static vector) -- from steering-bench codebase
   - CAST (binary conditional) -- from IBM/activation-steering
   - SADI (input-adaptive) -- reimplement from paper
   - SVF (nonlinear vector field) -- reimplement as upper bound

3. **Evaluation metrics**:
   - MCQ accuracy + per-sample steerable rate (following Tan et al.)
   - Variance explained by zeroth-order vs. first-order context model (novel metric)
   - MMLU for capability preservation
   - LLM-as-judge for open-ended quality

4. **Code to adapt/reuse**:
   - **steering-bench** for evaluation pipeline, layer sweeps, and steerability metrics
   - **CAST library** for condition vector extraction and composition
   - **honest_llama** for head-level intervention patterns

5. **Experimental approach**:
   - Extract steering vectors across diverse inputs; analyze how the effective direction varies with contextual features
   - Fit linear model: v_effective(context) = v0 + J * context_features
   - Compare explained variance of zeroth-order (v0 only) vs. first-order (v0 + J*context) vs. nonlinear (SVF) models
   - Primary model: Llama-2-7B-Chat (most widely benchmarked, compatible with all codebases)
