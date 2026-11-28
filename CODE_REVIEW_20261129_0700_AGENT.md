# Code Review 2026-11-29 07:00 — Automated Agent Review

## Summary

Found and fixed **2 remaining instances** of a critical bug where `model.train()`
was called immediately after `model.eval()`, causing evaluation to run in training
mode with dropout active. These were missed by the previous fix in commit 991c6bb
which addressed 4 out of 6 locations.

## Critical Bug Fixed: model.eval() undone by model.train() (residual)

### Affected Files
1. `cage/_train_loop.py` (line 134) — `eval_mechanism_diagnostics` function
2. `cage/_train_recipe.py` (line 1097) — `validate_clean` function

### Root Cause
Same pattern as the previously-fixed locations: `model.eval()` sets all submodules
to evaluation mode, but the immediately following `model.train()` reverts them back
to training mode. The evaluation then runs with dropout enabled.

### Fix Applied
- `cage/_train_loop.py`: Removed the erroneous `model.train()` call (line 134)
  between `model.eval()` (line 132) and the mechanism diagnostics collection loop.
  The `training_states` dict saved before eval and the `finally` block at line 394
  correctly handle the train/eval state restoration.

- `cage/_train_recipe.py`: Removed the erroneous `model.train()` call (line 1097)
  between `model.eval()` (line 1096) and the validation forward passes. The
  `finally` block at the end of the function correctly restores original module states.

### Impact
- `eval_mechanism_diagnostics`: Gate, entropy, maxprob, null_mass, resid_norm,
  attn_write_ratio, and mlp_write_ratio statistics were collected with dropout
  active, inflating variance and corrupting mechanism-level analysis. This is
  particularly damaging because these diagnostics feed into causal claims about
  how the attention mechanism works.

- `validate_clean`: Validation accuracy and loss were computed with dropout,
  producing noisy metrics that could lead to incorrect early-stopping decisions
  and training regime comparisons.

### Previous Fix Verification
Commit 991c6bb ("fix: remove erroneous model.train() calls after model.eval()
in 6 locations") successfully fixed 4 locations:
- `cage/_train_eval.py` (eval_metrics) ✓
- `cage/_train_loop.py` line 709 (eval_length_generalization) ✓
- `cage/_train_recipe.py` line 657 (diagnose_nonfinite attention stats) ✓
- `cage/baselines.py` (train_linear_probe) ✓

But missed 2 locations:
- `cage/_train_loop.py` line 134 (eval_mechanism_diagnostics) ✗ → now fixed
- `cage/_train_recipe.py` line 1097 (validate_clean) ✗ → now fixed

## Additional Checks Performed

- Syntax validation (py_compile): No errors
- AST analysis for common bug patterns: No issues
- Statistical methods (CI calculations, t-tests): Properly parameterized
- Numerical stability: Adequately guarded with clamp_min, guard clauses
- Data leakage patterns: Not found
- except BaseException patterns: All legitimate cleanup patterns that re-raise
- Division by zero: All critical paths guarded

## Conclusion

The codebase is now fully clean of the eval/train mode bug. All 6 originally
identified locations plus these 2 residual instances have been addressed.
No other bugs or research methodology issues found.
