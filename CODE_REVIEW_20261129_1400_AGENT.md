# Code Review Report — cage-attention
**Date:** 2026-11-29 14:00 (Asia/Shanghai)
**Reviewer:** Automated Agent

## Summary

Comprehensive review of the cage-attention (Calibrated Attention Gating Experiments) repository. Focused on:
1. Model architecture (gate variants, normalization schemes)
2. Data audit pipeline (distribution shift testing, split leakage audit)
3. Training loop and evaluation
4. Recent code changes (diff analysis)

## Findings

### Issues Fixed (from recent commits)

The most recent commits (HEAD~2..HEAD) included several improvements:
- String literal formatting fixes (removing unnecessary f-strings where no interpolation occurs)
- Division safety in `_data_selfcheck.py`: `a.sum()` → `a.sum().clamp_min(1)` to prevent division by zero in total variation computation
- Addition of `_compute_cohens_d` function for effect size reporting

### Observations on Recent Changes

1. **Chi2 computation in `_distribution_shift_p`** (line 866): Changed from `expected.clamp_min(1e-10)` to `expected`. This is safe because the Haldane-Anscombe smoothing (`_AUDIT_SMOOTH = 0.5`) ensures `probs = (ref + 0.5) / (n_ref + 0.5 * k)` is always positive, making `expected = n_h * probs` always positive when `n_h > 0` (which is guarded at line 856). **No bug.**

2. **`math.sqrt(max(2.0, 0.0))`** (line 750 in `_data_audit.py`): `max(2.0, 0.0)` always evaluates to 2.0, making this a no-op change. The original `math.sqrt(2.0)` was correct. **No bug, but the change is unnecessary.**

3. **`_compute_cohens_d` function**: Added to `cage/_data_audit.py` and `cage/_data_selfcheck.py`. The Hedges' g correction `1 - 3/(4*(n1+n2) - 9)` is guarded by `if n1 < 2 or n2 < 2: return 0.0`, which prevents the problematic small-sample regime (denominator ≤ 0 when n1+n2 ≤ 2). **Correct implementation.**

### No Critical Bugs or Methodology Issues Found

- The model architecture (GPT with pluggable gate variants) is correctly implemented
- Causal masking with null attention slot is mathematically sound
- The difficulty stratification and answer uniformity tests are correctly implemented
- Split leakage audit with TV distance floor estimation is methodologically appropriate

## Conclusion

No code changes required. The repository is well-maintained with proper validation infrastructure.
