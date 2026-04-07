# Literature Review: Conditional Steering Vectors

## Research Area Overview

Steering vectors are a lightweight inference-time technique for controlling language model behavior by adding learned bias vectors to intermediate activations. Since Turner et al. (2023) introduced Activation Addition (ActAdd), the field has rapidly evolved from static, fixed-direction interventions toward context-aware, adaptive methods. This review focuses on the central question of our research: **do linear representations in LLMs change over the course of a conversation, and can we characterize how steering vectors should vary based on context?**

The literature reveals a clear trajectory: (1) foundational work establishing that concepts are linearly represented in activation space, (2) evidence that static steering vectors are unreliable across diverse inputs, and (3) emerging methods that make steering context-dependent -- validating our hypothesis that "zeroth-order" constant vectors are insufficient and higher-order context-dependent vectors are needed.

---

## Key Papers

### Foundational: Static Steering Vectors

#### Activation Addition / ActAdd (Turner et al., 2023)
- **Key Contribution**: Introduced activation engineering -- adding the difference between activations on contrastive prompt pairs (e.g., "Love" vs. "Hate") to steer model behavior at inference time.
- **Method**: Compute steering vector as activation difference on a single prompt pair; add at a chosen layer during forward pass.
- **Results**: SOTA on sentiment shift and detoxification on LLaMA-3 and OPT. Works with a single data pair.
- **Relevance**: Establishes the "zeroth-order" baseline -- a single static vector applied uniformly. Our hypothesis is that this is insufficient for complex, context-varying behaviors.

#### Contrastive Activation Addition / CAA (Rimsky et al., 2023)
- **Key Contribution**: Scales ActAdd by averaging activation differences across many contrastive pairs, producing more robust steering vectors.
- **Method**: vMD = mean of (a_pos - a_neg) across N pairs. Applied at all positions after user prompt with scalar multiplier.
- **Datasets**: Anthropic Model-Written Evaluations (7 behaviors: sycophancy, power-seeking, survival instinct, corrigibility, hallucination, myopia, refusal).
- **Results**: Consistently steers all 7 behaviors in both directions. Generalizes from MCQ training to open-ended generation. Minimal MMLU impact. Works on top of system prompts and finetuning.
- **Code**: Part of various repos; steering-bench reimplements it.
- **Relevance**: The standard baseline method. Its limitations (uniform application regardless of input) motivate our work.

#### Inference-Time Intervention / ITI (Li et al., 2023)
- **Key Contribution**: Shifts activations at selected attention heads to improve truthfulness.
- **Method**: Identify truth-correlated heads via probing, then shift their activations along the truth direction during inference.
- **Datasets**: TruthfulQA benchmark.
- **Results**: Improves Alpaca truthfulness from 32.5% to 65.1%.
- **Code**: github.com/likenneth/honest_llama
- **Relevance**: Pioneered head-level granularity for interventions and the truthfulness/helpfulness tradeoff.

#### Emergent Linear Representations (Nanda et al., 2023)
- **Key Contribution**: Demonstrated that Othello-playing neural networks learn linear representations of board state (my color vs. opponent color).
- **Relevance**: Provides theoretical foundation that concepts are linearly encoded, enabling vector arithmetic for behavior control. Supports the linear representation hypothesis underlying all steering work.

### Evidence That Static Steering is Insufficient

#### Analyzing Generalization and Reliability of Steering Vectors (Tan et al., 2024)
- **Key Contribution**: First systematic per-sample analysis showing steering vectors are unreliable.
- **Key Findings**:
  - Steerability is highly variable across inputs -- bimodal distributions with many "anti-steerable" examples.
  - Spurious "steerability biases" (A/B position preferences) explain substantial variance.
  - OOD generalization degrades when prompt format changes.
  - Steerability is a property of the *dataset/concept*, not just the model (cross-model correlation rho=0.769).
- **Datasets**: 40 MWE datasets, TruthfulQA, sycophancy. Models: Llama-2-7b-Chat, Qwen-1.5-14b-Chat.
- **Code**: github.com/dtch1997/steering-bench
- **Relevance**: **Critical evidence for our hypothesis.** The fact that steering fails for some inputs but works for others implies the effective steering direction varies with context -- exactly what conditional/first-order steering vectors would address.

#### Understanding (Un)Reliability of Steering Vectors (Braun et al., 2025)
- **Key Contribution**: Shows that higher cosine similarity between training activation differences predicts more effective steering; better-separated positive/negative activations yield more steerable datasets.
- **Key Finding**: "Steering vectors are unreliable when the target behavior is not represented by a coherent direction" -- i.e., when the linear approximation breaks down.
- **Relevance**: Directly motivates moving beyond constant vectors. If the effective direction is not coherent across all inputs, a context-dependent direction (our first-order vector) could resolve this.

### Context-Dependent and Adaptive Steering Methods

#### Steering Vector Fields / SVF (Li et al., 2026) -- **MOST RELEVANT**
- **Key Contribution**: Replaces static steering vectors with a differentiable vector field over activation space. The steering direction at each activation is the gradient of a learned concept boundary function.
- **Method**:
  - Learn f(h): a concept scoring MLP whose gradient nabla_h f(h) gives the local steering direction.
  - Multi-layer alignment via shared low-dimensional projection (PCA-initialized R matrix, r=64) with layer-specific FiLM conditioning.
  - Long-form: refresh steering direction every K decoding steps from current hidden state.
  - Multi-attribute: compose via smooth softmin g_tau = -tau * log(sum exp(-fi/tau)).
- **Datasets**: MWE (7 AI persona categories), TruthfulQA, hallucination, Natural Questions. Models: Llama-2-7b-Chat, Qwen3-14b.
- **Results**: +13-15.5% accuracy over best baseline; steerable rate 80-82% vs 60-63% for baselines. Makes previously unsteerable concepts steerable (narcissism: 50% -> 87.6%). Preserves MMLU, zero concept contamination.
- **Limitations**: Higher inference cost (13.67s vs 5.65s base); requires training boundary model per concept; limited to 128-token generation in evaluation.
- **Relevance**: **Directly validates our hypothesis.** SVF shows that context-dependent steering (where the direction varies with the activation) dramatically outperforms static vectors. However, SVF uses a general nonlinear MLP -- our hypothesis proposes that a *linear* context-dependence (first-order) may capture much of this benefit, forming a natural intermediate between static (zeroth-order) and fully nonlinear approaches.

#### Conditional Activation Steering / CAST (Lee et al., 2024) -- **HIGHLY RELEVANT**
- **Key Contribution**: Makes steering conditional on input content by using a "condition vector" to detect whether steering should be applied.
- **Method**:
  - Extract condition vector via PCA on prompt activations (separate from behavior vector).
  - At inference: project hidden state onto condition vector, threshold cosine similarity to decide whether to apply behavior vector.
  - Supports logical composition (OR) of multiple conditions.
- **Datasets**: Sorry-Bench (harmful prompts, 45 categories), Alpaca (harmless). Models: 7 models from Qwen, Llama, Mistral families.
- **Results**: 70-91% harmful refusal with 1-7% false positive rate, vs. standard steering that drives harmless refusal to 46-99%.
- **Code**: github.com/IBM/activation-steering
- **Relevance**: Implements binary conditional steering (steer or not based on context). Our hypothesis extends this to continuous, graded context-dependence where the *direction* (not just on/off) varies with context.

#### Semantics-Adaptive Dynamic Intervention / SADI (Wang et al., 2024)
- **Key Contribution**: Makes the steering vector input-dependent by using the input's own activations (scaled by a binary mask) rather than a fixed mean-difference vector.
- **Method**: A' = A + delta * (A * M), where M is a binary mask selecting top-K critical model elements, and A is the input's own activations. The steering direction is inherently aligned with the input's semantic content.
- **Datasets**: 8 MCQ tasks (COPA, StoryCloze, SNLI, MMLU, SST2/5, BoolQ, Winogrande), TruthfulQA, ToxiGen. Models: LLaMA2-7B-Chat, BLOOMZ, Mistral, Falcon.
- **Results**: AVG 70.08 vs baseline 64.85, ITI 67.72, CAA 68.42. Ablation confirms both adaptive (vs. fixed) and masking contribute.
- **Relevance**: Demonstrates a different form of context-dependence: the steering magnitude scales with the input's existing activation pattern. This is conceptually similar to a first-order term where steering = f(input_activations).

#### In-Distribution Steering / IDS (Vogels et al., 2025)
- **Key Contribution**: Adapts steering strength per-input by constraining steered activations to remain within the target behavior's distribution.
- **Method**: Models positive/negative activation distributions via PCA + Mahalanobis distance. Solves closed-form quadratic optimization to find maximum alpha that keeps steered activation in-distribution. Only steers at layers where steering vector achieves F1 > 0.7.
- **Results**: Best average SPI rank across 6 models and 7 datasets. Maintains text coherence where other adaptive methods (MERA) cause collapse.
- **Relevance**: Another form of adaptive steering where the *magnitude* (though not direction) varies with context.

#### Dynamic Activation Composition / DAC (Scalena et al., 2024)
- **Key Contribution**: Modulates steering intensity during generation using KL divergence between steered and unsteered output distributions.
- **Method**: At each generation step, compare steered vs. unsteered distributions; reduce alpha when they already align (self-reinforcing generation).
- **Results**: Best fluency-control tradeoff for multi-property steering (language + safety/formality).
- **Relevance**: Shows that steering should vary *over the course of generation* (within a conversation), supporting our hypothesis about representations changing during a conversation.

### Additional Relevant Methods

#### Mean-Centring (Jorgensen et al., 2023)
- Subtracting the global mean of all training activations from the target mean yields better steering vectors. Effective for detoxification and function vectors.

#### BiPO: Bi-directional Preference Optimization (Cao et al., 2024)
- Optimizes steering vectors via preference optimization on contrastive pairs. More effective than mean-difference extraction but requires gradient-based training.

#### SAE-Targeted Steering (Chalnev et al., 2024)
- Uses Sparse Autoencoders to measure and target specific features, minimizing unintended side effects. Balances steering with coherence better than CAA.

#### RE-Control (Kong et al., 2024)
- Views LLM as a dynamical system; trains a value function on hidden states and uses gradient-based optimization for control signals. More principled than heuristic steering.

#### Linear Representation Transferability (Bello et al., 2025)
- Shows affine transformations between model representation spaces preserve steering semantics. Steering vectors from small models can guide large models.

---

## Common Methodologies

| Method | Direction | Magnitude | Context-Dependent? | Training |
|--------|-----------|-----------|-------------------|----------|
| ActAdd | Fixed (single pair diff) | Fixed alpha | No | None |
| CAA | Fixed (mean diff) | Fixed alpha | No | None |
| ITI | Fixed (probe direction) | Fixed per head | No | Probe training |
| CAST | Fixed behavior vector | Binary on/off | Yes (binary) | PCA |
| SADI | Input-adaptive (self-activation) | Fixed delta | Yes (direction) | Mask selection |
| IDS | Fixed (mean diff) | Adaptive per-input | Yes (magnitude) | Distribution modeling |
| DAC | Fixed | Adaptive per-step | Yes (magnitude) | KL computation |
| SVF | Fully adaptive (gradient field) | Adaptive | Yes (both) | MLP training |

## Standard Baselines
- **CAA** with fixed multiplier (Rimsky et al., 2023) -- most common baseline
- **ITI** (Li et al., 2023) -- for truthfulness tasks
- **System prompting** -- zero-cost baseline
- **Supervised finetuning** -- upper bound reference

## Evaluation Metrics
- **MCQ accuracy**: Probability of correct answer token on multiple-choice benchmarks
- **Steerable rate**: Fraction of inputs where steering improves the target metric
- **LLM-as-judge**: GPT-4 scoring (1-4 or 1-10) for open-ended generation quality
- **MMLU**: Capability preservation (off-target degradation)
- **Perplexity**: Text fluency/coherence after steering
- **Refusal rate / F1**: For safety-oriented steering
- **TruthfulQA MC / Judge**: Truthfulness metrics

## Datasets in the Literature
- **TruthfulQA** (817 questions): Truthfulness evaluation, used by ITI, CAA, SVF, SADI
- **Anthropic MWE** (~3K questions, 40+ categories): AI persona behaviors, used by CAA, SVF, steering-bench
- **Sorry-Bench** (9.5K prompts, 45 categories): Harmful content detection, used by CAST
- **Alpaca** (52K instructions): Harmless baseline, used by CAST, ITI
- **RealToxicityPrompts** (99K): Toxicity evaluation
- **BIG-bench / BeaverTails**: Safety and behavioral evaluations

---

## Gaps and Opportunities

1. **The first-order hypothesis is untested**: SVF shows nonlinear context-dependence helps dramatically, but no work has specifically tested whether a *linear* context-dependence (first-order Taylor expansion) captures most of the benefit. This is a clean, testable hypothesis with clear experimental design.

2. **Lack of formal characterization of the "context space"**: While papers show steering varies with context, none formally characterize the dimensionality or structure of the space describing how vectors change with context.

3. **Conversation-level dynamics unexplored**: DAC shows steering should change within a generation, but no work examines how steering vectors should change across multi-turn conversations as context accumulates.

4. **Missing middle ground between binary (CAST) and fully nonlinear (SVF)**: CAST conditions steering as on/off; SVF learns arbitrary nonlinear fields. A linear/first-order interpolation is unexplored.

5. **Limited analysis of what contextual features drive variation**: Papers show steering varies with input but don't identify which specific contextual features (topic, sentiment, conversation length, etc.) predict the change.

---

## Recommendations for Our Experiment

### Recommended Datasets
1. **Anthropic MWE** -- Multiple behavioral categories allow testing context-dependence across diverse concepts
2. **TruthfulQA** -- Standard benchmark, enables comparison with all prior work
3. **Sorry-Bench + Alpaca** -- For conditional steering experiments with clear binary labels

### Recommended Baselines
1. **CAA** (static mean-difference vector) -- zeroth-order baseline
2. **CAST** (binary conditional) -- current conditional SOTA
3. **SADI** (input-adaptive direction) -- adaptive baseline
4. **SVF** (nonlinear vector field) -- upper bound for context-dependent steering

### Recommended Metrics
1. MCQ accuracy and steerable rate (per-sample analysis critical)
2. LLM-as-judge for open-ended generation
3. MMLU for capability preservation
4. **New**: Measure explained variance of steering effect by zeroth-order vs. first-order vs. higher-order context models

### Methodological Considerations
- Use Llama-2-7B-Chat as primary model (most widely benchmarked)
- Layer sweep to identify optimal intervention layers (typically layers 13-15 for 7B models)
- Per-sample steerability analysis is essential (not just aggregate metrics)
- Test both magnitude and direction variation with context
- Consider a regression framework: steering_effect = v0 + J * context_features + residual, where v0 is the zeroth-order vector and J is the Jacobian (first-order term)
