# Code Review Report — cage-attention
**Date:** 2026-11-29 03:00 UTC+8  
**Reviewer:** Automated Agent  
**Branch:** local_main (db1ac1d)  
**Scope:** Full codebase audit (model, train, data, metrics, experiments modules)

## Summary

Comprehensive review of the cage-attention codebase found **no unfixed bugs or scientific methodology issues**. All previously identified issues have been properly addressed in recent commits.

## Previously Fixed Issues (Verified)

1. **Erroneous model.train() after model.eval()** (commit e84813c): In `eval_accuracy`, `model.train()` was incorrectly called after `model.eval()`, potentially affecting dropout and batch normalization behavior during evaluation. Fixed correctly.

2. **torch version pin** (commit 355725a): Changed from exact version pin to allow CI environment compatibility.

## Code Quality Assessment

### Model Module (`cage/model.py`)
- **Calibrated attention (`_CalibAttn`)**: Custom autograd function with proper entropy computation via `_RowEntropy`. Backward gradient formula verified correct: `d = -(log(p) + 1)` for entropy, with proper clamping at `eps`.
- **Softmax in-place (`_SoftmaxInPlace`)**: Backward gradient `gy·y - y·sum(gy·y)` correctly implemented via `gy.addcmul_(y, rowsum, value=-1.0)`.
- **Gate variants**: All four gate types (none, query, calib, null) properly implemented with correct ablation switches.
- **Normalization schemes**: Pre-LN, Post-LN, Mix-LN, and SeeDNorm all correctly implemented with proper gradient flow.

### Training Module (`cage/train.py`)
- **AdamW optimizer**: Proper parameter group splitting (decay for ≥2D weights, no-decay for bias/norm/embedding/scalars).
- **Label permutation control**: Dedicated generator (seeded from main seed) ensures identical data streams between permuted and non-permuted runs.
- **Non-finite handling**: Staged triage with diagnosis, skip-or-raise policy, and gradient norm monitoring.
- **Early stopping**: Properly restores best model state and tracks `steps_run` (only counting successful optimizer steps).

### Metrics Module (`cage/metrics.py`)
- **Bootstrap CIs**: Paired bootstrap with proper seed management.
- **Calibration metrics**: Brier decomposition and expected calibration error correctly implemented.
- **Effect sizes**: Cohen's d and Hedges' g with paired variants.

### Data Module (`cage/data.py`)
- **Batch validation**: Data-cleaning gate before every gradient step.
- **Seed isolation**: Training data generator separate from evaluation streams.
- **Difficulty stratification**: Proper binning and stratified sampling.

## Scientific Methodology Assessment

- **Controlled comparison**: Design pin D5 ensures identical optimizer hyperparameters across all gate variants.
- **Active control**: `calib_shuffle_ent` properly isolates entropy information from capacity effects by using position-permuted entropy.
- **Ablation design**: E1 (factorial with active control) and E2 (normalization ablation) properly structured.
- **Reproducibility**: Comprehensive seed management (Python/NumPy/Torch/CUDA), PYTHONHASHSEED bootstrapping, and deterministic kernel selection.

## Verdict

**No action required.** The codebase demonstrates rigorous scientific methodology with proper controls, ablations, and reproducibility measures.
