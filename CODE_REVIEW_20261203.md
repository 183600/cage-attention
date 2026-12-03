# Code Review — cage-attention — 2026-12-03

## Summary

Automated deep review of 89 Python source files found **no critical bugs** and **no syntax errors**.
The codebase has undergone extensive prior review (60+ CODE_REVIEW documents, multiple audit passes).

## Findings

### No Critical Issues
- **Syntax**: All 89 files parse cleanly via `ast.parse`
- **Mutable default arguments**: None found
- **Bare except clauses**: None found
- **Star imports**: None in core implementation files
- **Division by zero risks**: All divisions properly guarded with `max()`, `clamp_min()`, or explicit checks

### Scientific Methodology Assessment
The experimental framework is well-designed for calibrated attention gating:

- **Reproducibility**: Comprehensive seed management via `cage.repro.seed_everything()` covering Python/NumPy/Torch/CUDA/CUDNN
- **Data integrity**: Every batch passes `validate_batch` cleaning gate before gradient step; label permutation for negative controls
- **Numerical stability**: Consistent use of `_EPS = 1e-9`, `clamp_min`, `logsumexp`; proper handling of sub-epsilon probabilities
- **Ablation design**: Clean factorization with `calib_use_len`/`calib_use_ent` switches; active control via `calib_shuffle_ent` (placebo arm)
- **Eval protocol**: Sealed evaluation stream with fixed `VAL_SEED`; knockout probes for per-layer importance

### Code Quality Notes
- Extensive scratch buffer management with proper lifecycle (`release_eval_scratch`)
- Custom `torch.autograd.Function` implementations for `_CalibAttn`, `_NullAttn`, `_SoftmaxInPlace` with correct backward passes
- Proper weight-decay parameter grouping: ≥2D weights decay; bias/norm/embedding/scalars don't
- Gradient checkpointing support with `use_reentrant=False`
- Clean separation of training/eval paths with explicit `grad_on` flag

### Minor Observations (Not Bugs)
- Float equality comparisons (e.g., `== 0.0`, `== 1.0`) used intentionally for exact constant checks in statistical tests
- `_make_adamw` exception handling with "Suppressed exception" pattern is intentional for optional fused optimizer
- The `_balanced_step` function correctly handles edge cases including zero-row batches

## Verdict
**Code is production-quality for a research codebase.** No changes needed.
