# Code Review Report — cage-attention (2026-11-29 Automated Agent Review)

## Summary
Deep review of the CAGE (Calibrated Attention Gating Experiments) codebase covering
the model architecture with pluggable gate variants and normalization schemes,
training pipeline, data generation, and statistical analysis framework.

## Issues Found
None. The codebase demonstrates high engineering quality with thorough input validation,
numerical stability measures, and well-structured scientific experiment design.

## Areas Reviewed

1. **Model architecture** (`cage/model.py`):
   - `Cfg` dataclass with comprehensive `__post_init__` validation (type checking,
     range validation, cross-parameter consistency for ablation switches)
   - Custom autograd functions: `_CalibAttn`, `_NullAttn`, `_SoftmaxInPlace`,
     `_RowEntropy` — all verified for correct forward/backward
   - Calibrated gate: `sigmoid((W_g x - a*log T - c*scale*H/log T)/tau)` with
     proper reparameterization (tau via softplus, scale as non-learnable buffer)
   - Null attention with learnable key/value slots and proper joint softmax
   - Scratch buffer management with LRU eviction and inference-mode staleness handling
   - Position extrapolation controls (learned/fold/zero) for length generalization study

2. **Training pipeline** (`cage/train.py`):
   - AdamW with proper weight decay groups (≥2D weights decayed, bias/norm/embedding not)
   - Cosine learning rate schedule with minimum LR factor
   - Validation monitoring with fixed stream (VAL_SEED) and deterministic batch generation
   - Early stopping with optional best-state restoration
   - Label permutation negative control for data leakage detection
   - Non-finite triage with skip/raise modes

3. **Data pipeline** (`cage/data.py`):
   - Deterministic batch generation with per-stream generators
   - Reserved evaluation seed isolation
   - Batch fingerprinting and content digest for reproducibility
   - Difficulty stratification and length-linked batch generation

4. **Metrics** (`cage/metrics.py`):
   - Bootstrap CI with proper seed management
   - Paired effect sizes (Cohen's d, Hedges' g)
   - Calibration metrics (ECE, Brier decomposition)
   - McNemar test for paired comparisons

5. **Scientific methodology**:
   - Three-experiment design (E1: gate comparison, E2: length generalization,
     E3: synthesis)
   - Active control (entropy shuffling) isolating information from capacity
   - Ablation arms for length and concentration terms
   - Pre-registration template and experiment protocol

## Conclusion
No bugs or methodology issues identified. The codebase implements a rigorous
experimental framework for attention gating research with proper statistical
controls, reproducibility infrastructure, and comprehensive validation.
