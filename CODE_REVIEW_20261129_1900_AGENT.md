# Code Review Report — cage-attention
**Date:** 2026-11-29 19:00 (Asia/Shanghai)
**Reviewer:** Automated Agent

## Summary

Independent code review of the cage-attention repository, covering:
1. CAGE model with calibrated attention gating (`cage/model.py`, 1950 lines)
2. Training and evaluation pipeline
3. Statistical analysis and error taxonomy
4. Test suite (917 tests)

## Review Method

1. **Compilation check**: All 91 Python files compile successfully
2. **Core model review**: Read and verified `cage/model.py` — calibrated gate, entropy computation, null attention
3. **Functional tests**: Ran Attention forward with all gate variants (none, calib, null) — all pass
4. **Test suite**: Ran full unittest suite (917 tests)

## Findings

### No Critical Bugs Found

1. **Calibrated gate**: The formula `gate = sigmoid((W_g x - b0 - a*log T - c*H_norm) / tau)` is correctly implemented. Temperature `tau = softplus(calib_tau) + 0.1` ensures numerical stability.

2. **Entropy computation**: `_RowEntropy` autograd function correctly computes `(p * p.clamp_min(eps).log()).sum(-1).neg()` with proper backward pass. The active control (shuffled entropy placebo) correctly decorrelates entropy from the queried row's attention.

3. **Scratch buffer management**: Efficient memory reuse with proper invalidation via `_get_scratch`.

4. **Error taxonomy**: Comprehensive error classification (label_error > hard_structural > retrieval_miss > found_then_lost > readout_wrong) with Wilson CIs on all rates.

### Test Suite Results

- **917 tests run**: 911 passed, 6 failed
- **All 6 failures**: in `test_dependency_conformance` — torch version mismatch (environmental, not a code bug)
- **TypeError warnings** in `_data_audit.py:1087`: Expected behavior — the function tries `operator.index()` first, then falls back to `float()` conversion. The warnings are logged but correctly handled.

### Minor Observations (Non-blocking)

- Dependency conformance tests fail because the installed torch version doesn't match the frozen pin. This is an environment configuration issue, not a code defect.

## Conclusion

No code changes required. Core functionality is correct and well-tested.
