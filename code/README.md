# Cloned Repositories

## Repo 1: CAST - Conditional Activation Steering (IBM)
- **URL**: https://github.com/IBM/activation-steering
- **Location**: code/cast-activation-steering/
- **Paper**: Lee et al. (2024) "Programming Refusal with Conditional Activation Steering" (ICLR 2025)
- **Purpose**: Library for conditional activation steering -- apply/withhold steering based on input context using condition vectors with logical composition.
- **Key files**: Installable library (`pip install -e .`); Colab demos for refusal, CoT, conditional steering.
- **How to use**: Extract condition vectors and behavior vectors; compose conditions with OR logic; grid search for optimal layer/threshold.
- **Dependencies**: PyTorch 2.3.0, Transformers 4.43.3, NVIDIA A100-80GB

## Repo 2: steering-bench (Tan et al.)
- **URL**: https://github.com/dtch1997/steering-bench
- **Location**: code/steering-bench/
- **Paper**: Tan et al. (2024) "Analyzing Generalization and Reliability of Steering Vectors"
- **Purpose**: Evaluation framework for steering vector reliability with per-sample steerability metrics, layer sweeps, and OOD generalization tests.
- **Key files**: `experiments/layer_sweep/`, `experiments/steering_generalization/`, reusable Pipeline/SteeringHook components.
- **How to use**: Run layer sweeps to find optimal layers; compute steerability metric per sample; test generalization across prompt variations.

## Repo 3: RE-Control (Kong et al.)
- **URL**: https://github.com/Lingkai-Kong/RE-Control
- **Location**: code/re-control/
- **Paper**: Kong et al. (2024) "Aligning LLMs with Representation Editing: A Control Perspective" (NeurIPS 2024)
- **Purpose**: Control-theoretic approach: train value function on hidden states, use gradient-based optimization for optimal control signals.
- **Key files**: `get_activations_only.py`, `train_value_model.py`, `inference_intervention.py`
- **How to use**: Extract activations, train value model, then apply learned control signals at inference.

## Repo 4: llm-steer-instruct (Microsoft)
- **URL**: https://github.com/microsoft/llm-steer-instruct
- **Location**: code/llm-steer-instruct/
- **Paper**: Stolfo et al. (2024) "Improving Instruction-Following through Activation Steering" (ICLR 2025)
- **Purpose**: Instruction-specific steering vectors; compositionality experiments for multi-instruction steering.
- **Key files**: `format/`, `length/`, `keywords/`, `composition/` experiment directories with Hydra configs.
- **How to use**: Compute instruction-specific representations, evaluate steering on IFEval benchmark.

## Repo 5: conceptorsteering (Postmus & Abreu)
- **URL**: https://github.com/jorispos/conceptorsteering
- **Location**: code/conceptor-steering/
- **Paper**: Postmus & Abreu (2024) "Steering LLMs using Conceptors"
- **Purpose**: Matrix-based steering using conceptors (soft projection matrices) instead of simple vectors. Supports Boolean operations on conceptors for combined steering.
- **Key files**: `src/colabs/` (notebooks), `src/functionvectors/run_experiment.py`
- **How to use**: Compute conceptors from activation sets; apply as matrix multiplication during forward pass.

## Repo 6: honest_llama (ITI reference)
- **URL**: https://github.com/likenneth/honest_llama
- **Location**: code/honest-llama-iti/
- **Paper**: Li et al. (2023) "Inference-Time Intervention"
- **Purpose**: Reference implementation for head-level truthfulness intervention. Identifies truth-correlated attention heads and shifts their activations.
- **Key files**: Integration with pyvene library; baked-in intervention models on HuggingFace.
- **How to use**: Load pre-trained intervention models; apply ITI during inference on LLaMA-2/3 models.
