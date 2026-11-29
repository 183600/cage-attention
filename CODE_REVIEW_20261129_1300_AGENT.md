# Code Review 2026-11-29 13:00 — Automated Agent Review

## Summary

Comprehensive independent code review of cage-attention repository.
Examined core modules: model.py (~3000 lines), _train_loop.py (~1500 lines),
data.py, metrics.py, experiments/. No new bugs or research methodology
issues found.

## Scope

- **Model** (cage/model.py): Decoder-only transformer with calibrated
  attention gating (calib gate with entropy-based concentration and
  length normalization), null attention baseline, multiple normalization
  schemes (pre/post/mix/seednorm), scratch buffer management
- **Training loop** (cage/_train_loop.py): Stats collection, error case
  mining with taxonomic classification, attention mass analysis
- **Experiments** (cage/experiments/): E1/E2/E3 experiment runners,
  contrast analysis, study design, audit pipeline

## Checks Performed

1. **Syntax validation**: All Python files pass py_compile without errors.
2. **Unit tests**: Core test suites pass (dependency conformance test fails
   due to environment torch version mismatch — not a code bug).
3. **Calibrated gate formula**: Correct implementation with proper
   entropy normalization (H/log T), length correction (a*log T), and
   temperature parameterization (softplus inverse).
4. **Null attention baseline**: Correct joint softmax with learnable
   null key-value slot competing with real tokens.
5. **Scratch buffer management**: Proper eval-path scratch reuse with
   LRU eviction, inference-mode compatibility checks.
6. **Error taxonomy**: Mutually exclusive bad-case buckets with correct
   priority ordering (label_error > hard_structural > retrieval_miss >
   found_then_lost > readout_wrong).
7. **Attention mass analysis**: Correct per-layer mass computation on
   correct key position, with null slot handling for comparable metrics.
8. **Wilson confidence intervals**: Properly applied to error rates and
   taxonomy shares for binomial uncertainty quantification.
9. **model.eval()/train() patterns**: All correct with training_states
   dict and finally block for safe restoration.

## Previous Fix Verification

All previously identified and fixed issues verified correct:
- Commit 991c6bb: Fixed erroneous model.train() calls — verified correct.
- Commit bb333de: Fixed residual locations in _train_loop.py and
  _train_recipe.py — verified correct.

## Conclusion

The codebase is exceptionally well-maintained with rigorous experimental
design, comprehensive error taxonomies, and proper statistical methods.
No bugs or methodology issues identified in this review.
