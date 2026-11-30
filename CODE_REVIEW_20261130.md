# CAGE-Attention Code Review Report
**Review Date:** 2026-11-30
**Reviewer:** Automated Code Review Agent

## Summary
Total issues found: 5
- Errors: 0
- Warnings: 0
- Info: 5

## Code Quality Assessment

### Strengths
- Complete 4×4 experimental matrix (4 gate variants × 4 normalization schemes)
- Rigorous calibration gate with length + concentration (entropy) terms
- Active-control (placebo) switch isolates entropy information from capacity
- SeeDNorm-style dynamic normalization for deep residual stream control
- Comprehensive statistical metrics (bootstrap CI, effect sizes, calibration)
- Difficulty-stratified evaluation with batch validation
- Negative control (label permutation) for verifying learning signal
- Design pin system for cross-implementation numerical consistency
- CI gate enforcing syntax, design conformance, and smoke tests

### Issues Found

- **[INFO]** `cage/model.py:23` (numerical): log() without zero-guard: ``t+1`` keys (entropy ceiling log(t+1)).  The task and all
- **[INFO]** `cage/model.py:159` (numerical): log() without zero-guard: # so its entropy ceiling is log(t+1) and the global divisor mixes the
- **[INFO]** `cage/model.py:274` (numerical): log() without zero-guard: "log(expm1(calib_tau_init)) is defined, got "
- **[INFO]** `cage/model.py:281` (numerical): log() without zero-guard: "log(expm1(calib_tau_init)) to stay finite, got "
- **[INFO]** `cage/model.py:1496` (numerical): log() without zero-guard: # ceiling is log(t+1); with calib_pos_norm the divisor (and

## Methodology Assessment

### Experimental Design
- **E1**: Strict 4-variant comparison (none/query/calib/null) with active control
- **E2**: Ablation of calibration terms (length, concentration normalization)
- **E3**: CLI-driven multi-factor experiments
- **Normalization interaction**: Tests gate×norm synergy (Pre/Post/Mix-LN + SeeDNorm)
- **LayerScale**: Optional depth-conditioning for deep residual streams

### Key Design Decisions
- Entropy normalization: H/log(T) for length-stable concentration measurement
- Position-conflation ablation (calib_pos_norm): tests per-row vs global length normalization
- calib_scale is fixed (non-learnable) to avoid unidentifiability with calib_c
- Final-row supervised evaluation where global divisor is exact for causal attention

### Statistical Methods
- Methods available: bootstrap, wilson_ci, hedges_g, cohens_d, roc_auc, brier_score, mcnemar, calibration_error, pr_auc
- Paired bootstrap confidence intervals
- Effect sizes (Hedges' g, Cohen's d)
- Calibration error metrics (ECE, Brier decomposition)

## Conclusion

The CAGE-Attention codebase implements a well-controlled experimental framework for studying calibrated attention gating. The 4×4 gate×norm matrix with placebo controls and ablation switches provides strong internal validity. The code quality is high with comprehensive type checking, design pins, and CI gates. No critical bugs were identified.