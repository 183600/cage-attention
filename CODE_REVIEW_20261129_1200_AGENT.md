# Code Review 2026-11-29 12:00 — Automated Agent Review

## Summary

Comprehensive independent code review of the cage-attention repository.
Examined the model (cage/model.py), metrics (cage/metrics.py), training
(cage/train.py), and all supporting modules. No new bugs or research
methodology issues found.

## Scope

- **Model** (cage/model.py): ~1200 lines implementing CAGE (Calibrated
  Attention Gating Experiments) with 4 gate variants (none/query/calib/null)
  and 4 normalization schemes (pre/post/mix/seednorm).
- **Metrics** (cage/metrics.py): ~700 lines of statistical methods including
  paired bootstrap CI, equivalence tests, BCa intervals, and multiplicity
  correction.
- **Training** (cage/train.py): Comprehensive training loop with early
  stopping, curve monitoring, label permutation negative control.

## Checks Performed

1. **Syntax validation**: All Python files pass py_compile without errors.
2. **Calibrated gate formula**: Correct implementation:
   - gate = sigmoid((W_g x - a*log T - c*scale*H_bar) / tau)
   - H_bar = H / log T (length-normalized entropy)
   - Active control (shuffle_ent): position permutation preserving marginals
   - Position-conflation ablation (pos_norm): per-row visible-token divisors
3. **Null attention**: Correct joint softmax with analytical merging,
   proper backward through _NullAttn autograd function.
4. **Custom autograd functions**: _CalibAttn, _NullAttn, _SoftmaxInPlace,
   _RowEntropy — all with correct forward/backward implementations.
5. **Scratch buffer management**: Proper LRU eviction, inference-mode
   safety, dtype-aware allocation.
6. **Statistical methods**: Comprehensive with proper small-sample
   corrections (jackknife, BCa, exact sign-flip tests).
7. **Model.eval()/model.train() patterns**: All correct with proper
   training_states dict and finally blocks.

## Previous Fix Verification

All previously identified and fixed issues verified correct:
- Commit 991c6bb: Fixed erroneous model.train() after model.eval()
- Commit bb333de: Fixed residual locations in _train_loop.py and _train_recipe.py
- Both fixes verified with proper state restoration patterns.

## Conclusion

The codebase is well-maintained with rigorous statistical methodology,
custom high-performance attention kernels, and comprehensive ablation
infrastructure. No bugs or methodology issues identified in this review.
