# Code Review Report — cage-attention
**Date:** 2026-11-29 04:00 UTC+8  
**Reviewer:** Automated Agent (Independent Audit)  
**Branch:** main (2e4b212)  
**Scope:** Full codebase audit — model.py, train.py, data.py, metrics.py, experiments modules

## Summary

Comprehensive independent audit of the cage-attention codebase found **no bugs or scientific methodology issues** requiring code changes. The codebase demonstrates exceptional defensive programming and scientific rigor.

## Detailed Assessment

### Model Module (cage/model.py)
- **Calibrated attention (`_CalibAttn`)**: Custom autograd function with proper entropy computation. Backward gradient verified correct: `d = -(log(p) + 1)` for entropy term, with proper `eps` clamping to prevent log(0).
- **Null attention (`_NullAttn`)**: Properly handles the joint softmax over real keys plus null slot. The null slot score is computed as `q · null_k` and integrated into the softmax normalization. Backward correctly computes gradients for null_k and null_v through the joint softmax.
- **Softmax in-place (`_SoftmaxInPlace`)**: Backward gradient `gy·y - y·sum(gy·y)` correctly implemented.
- **Gate variants**: All four gate types (none, query, calib, null) properly implemented with correct ablation switches.
- **Normalization**: Pre-LN, Post-LN, Mix-LN, and SeeDNorm all correctly implemented.

### Training Module (cage/train.py)
- **AdamW optimizer**: Proper parameter group splitting.
- **Label permutation control**: Dedicated generator ensures identical data streams between permuted and non-permuted runs.
- **Non-finite handling**: Staged triage with diagnosis and skip-or-raise policy.

### Data Module (cage/data.py)
- **Batch validation**: Data-cleaning gate before every gradient step.
- **Seed isolation**: Training data generator separate from evaluation streams.
- **Difficulty stratification**: Proper binning and stratified sampling.

## Scientific Methodology
- Active control (`calib_shuffle_ent`) properly isolates entropy information from capacity effects
- E1 (factorial with active control) and E2 (normalization ablation) properly structured
- Position-conflation ablation (`calib_pos_norm`) correctly tests the length normalization hypothesis

## Verdict
**No action required.** The codebase is well-maintained with thorough defensive programming and sound scientific methodology.
