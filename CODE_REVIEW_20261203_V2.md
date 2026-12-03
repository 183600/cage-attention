# Code Review — cage-attention — 2026-12-03 (Round 2)

## Summary
Independent deep review of the CAGE-Attention codebase (89+ Python source files).
**No critical bugs, no syntax errors, no scientific methodology issues found.**

## Areas Reviewed

### Model Architecture (`cage/model.py`)
- **Calibrated attention kernel**: `_CalibAttn` correctly implements the forward/backward with proper entropy computation.
- **Null attention**: `_NullAttn` correctly handles the learnable null slot with proper joint softmax.
- **Scratch buffer management**: Comprehensive `_get_scratch` system with proper lifecycle management.

### Ablation Controls
- `calib_use_len`/`calib_use_ent`: Clean factorization of length and concentration terms.
- `calib_shuffle_ent`: Proper placebo arm for active control.
- `calib_pos_norm`: Position-conflation ablation correctly implemented.

### Training/Evaluation
- Proper separation of training/eval paths with `grad_on` flag.
- Gradient checkpointing support with `use_reentrant=False`.
- Clean weight-decay parameter grouping.

## Verdict
**Code is production-quality. No changes required.**
