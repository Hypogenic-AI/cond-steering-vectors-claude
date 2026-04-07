# Downloaded Papers

## Foundational Steering Methods

1. **Steering Language Models With Activation Engineering** (Turner et al., 2023)
   - File: [2308.10248_activation_addition.pdf](2308.10248_activation_addition.pdf)
   - arXiv: 2308.10248
   - Why relevant: Introduces ActAdd, the foundational static steering method (zeroth-order baseline)

2. **Steering Llama 2 via Contrastive Activation Addition** (Rimsky et al., 2023)
   - File: [2312.06681_contrastive_activation_addition.pdf](2312.06681_contrastive_activation_addition.pdf)
   - arXiv: 2312.06681
   - Why relevant: Standard CAA baseline; mean-difference steering vectors on 7 behavioral categories

3. **Inference-Time Intervention** (Li et al., 2023)
   - File: [2306.03341_inference_time_intervention.pdf](2306.03341_inference_time_intervention.pdf)
   - arXiv: 2306.03341
   - Why relevant: Head-level activation intervention for truthfulness; ITI baseline

4. **Emergent Linear Representations in World Models** (Nanda et al., 2023)
   - File: [2309.00941_emergent_linear_representations.pdf](2309.00941_emergent_linear_representations.pdf)
   - arXiv: 2309.00941
   - Why relevant: Foundational evidence for linear representation hypothesis

5. **Improving Activation Steering with Mean-Centring** (Jorgensen et al., 2023)
   - File: [2312.03813_mean_centring_steering.pdf](2312.03813_mean_centring_steering.pdf)
   - arXiv: 2312.03813
   - Why relevant: Mean-centring technique improves steering effectiveness

## Reliability and Failure Analysis

6. **Analyzing Generalization and Reliability of Steering Vectors** (Tan et al., 2024)
   - File: [2407.12404_steering_vectors_reliability.pdf](2407.12404_steering_vectors_reliability.pdf)
   - arXiv: 2407.12404
   - Why relevant: Critical evidence that static steering is unreliable per-sample; motivates context-dependent steering

7. **Understanding (Un)Reliability of Steering Vectors** (Braun et al., 2025)
   - File: [2505.22637_unreliability_steering_vectors.pdf](2505.22637_unreliability_steering_vectors.pdf)
   - arXiv: 2505.22637
   - Why relevant: Shows steering fails when target behavior lacks coherent linear direction

8. **Refusal in Language Models Is Mediated by a Single Direction** (Arditi et al., 2024)
   - File: [2406.11717_refusal_single_direction.pdf](2406.11717_refusal_single_direction.pdf)
   - arXiv: 2406.11717
   - Why relevant: Shows refusal is a 1D subspace; example of successful static steering

## Context-Dependent / Adaptive Steering

9. **Steering Vector Fields for Context-Aware Inference-Time Control** (Li et al., 2026)
   - File: [2602.01654_steering_vector_fields.pdf](2602.01654_steering_vector_fields.pdf)
   - arXiv: 2602.01654
   - Why relevant: **MOST RELEVANT** -- replaces static vectors with context-dependent vector fields

10. **Programming Refusal with Conditional Activation Steering (CAST)** (Lee et al., 2024)
    - File: [2409.05907_conditional_activation_steering.pdf](2409.05907_conditional_activation_steering.pdf)
    - arXiv: 2409.05907
    - Why relevant: Binary conditional steering; apply/withhold based on input context

11. **Semantics-Adaptive Dynamic Intervention (SADI)** (Wang et al., 2024)
    - File: [2410.12299_sadi_dynamic_steering.pdf](2410.12299_sadi_dynamic_steering.pdf)
    - arXiv: 2410.12299
    - Why relevant: Input-adaptive steering using self-activations rather than fixed vectors

12. **In-Distribution Steering (IDS)** (Vogels et al., 2025)
    - File: [2510.13285_in_distribution_steering.pdf](2510.13285_in_distribution_steering.pdf)
    - arXiv: 2510.13285
    - Why relevant: Adaptive magnitude based on activation distribution constraints

13. **Multi-property Steering with Dynamic Activation Composition** (Scalena et al., 2024)
    - File: [2406.17563_dynamic_activation_composition.pdf](2406.17563_dynamic_activation_composition.pdf)
    - arXiv: 2406.17563
    - Why relevant: Dynamic per-step steering intensity; multi-property composition

## Advanced Steering Techniques

14. **Personalized Steering via Bi-directional Preference Optimization (BiPO)** (Cao et al., 2024)
    - File: [2406.00045_bipo_personalized_steering.pdf](2406.00045_bipo_personalized_steering.pdf)
    - arXiv: 2406.00045
    - Why relevant: Optimized steering vectors via preference training

15. **Improving Instruction-Following through Activation Steering** (Stolfo et al., 2024)
    - File: [2410.12877_instruction_following_steering.pdf](2410.12877_instruction_following_steering.pdf)
    - arXiv: 2410.12877
    - Why relevant: Instruction-specific vectors; compositionality experiments

16. **Improving Steering Vectors by Targeting SAE Features** (Chalnev et al., 2024)
    - File: [2411.02193_sae_targeted_steering.pdf](2411.02193_sae_targeted_steering.pdf)
    - arXiv: 2411.02193
    - Why relevant: SAE-based steering for targeted, interpretable control

17. **Aligning LLMs with Representation Editing (RE-Control)** (Kong et al., 2024)
    - File: [2406.05954_re_control.pdf](2406.05954_re_control.pdf)
    - arXiv: 2406.05954
    - Why relevant: Control-theoretic approach to representation editing

18. **Linear Representation Transferability Hypothesis** (Bello et al., 2025)
    - File: [2506.00653_linear_representation_transfer.pdf](2506.00653_linear_representation_transfer.pdf)
    - arXiv: 2506.00653
    - Why relevant: Affine transformations preserve steering semantics across model scales

19. **To Steer or Not to Steer? MERA** (Hedstrom et al., 2025)
    - File: [2510.13290_mera_steer_or_not.pdf](2510.13290_mera_steer_or_not.pdf)
    - arXiv: 2510.13290
    - Why relevant: Selective adaptive steering with abstention mechanism
