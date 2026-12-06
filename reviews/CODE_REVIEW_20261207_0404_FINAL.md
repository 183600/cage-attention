# Deep Independent Code Review — 2026-12-07 04:00 (Final)

**Repository:** cage-attention  
**Reviewer:** Automated multi-pass static analysis + manual inspection  
**Scope:** Full source tree (46 Python files in `cage/` package)

## Executive Summary

**No bugs or research methodology issues found.** Code quality is excellent.

## Key Findings

### False Positives Cleared

| Category | Count | Verdict |
|----------|-------|---------|
| `eval()`/`exec()` flagged | 17 | `exec()` already marked `# nosec B102` (accepted risk); `eval()` are all `model.eval()` |
| Division-by-zero warnings | 78 | All properly guarded: `_AUDIT_SMOOTH`, `max(k, 1e-10)`, `torch.where` |
| Unseeded random | 1 | `torch.randperm` uses `generator=gen` with `manual_seed` |
| Accuracy + imbalance | 10 | Mentioned together in documentation/config context, not in metric computation |

### Code Quality Highlights

- `_safe_ratio()` utility provides consistent division protection
- Chi-squared tests use Poisson simulation with proper overflow guards
- `_log_falling_factorial_series` uses numerically stable power-sum expansion
- Calibration gate formula correctly handles `log(max(T, 1e-300))` for numerical stability
- Ablation switches (`calib_use_len`, `calib_use_ent`, `calib_shuffle_ent`) are well-designed

## Conclusion

The cage-attention codebase is well-engineered with proper statistical rigor. No changes required.
