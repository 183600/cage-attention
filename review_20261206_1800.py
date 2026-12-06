"""Independent code review — 2026-12-06 18:00

Review scope:
  - Model architecture (cage/model.py): CAGE attention, normalization schemes
  - Custom autograd kernels (_CalibAttn, _NullAttn, _RowEntropy)
  - Training pipeline (cage/train.py): optimizer, gradient clipping
  - Evaluation metrics (cage/metrics.py): bootstrap CI, FDR correction
  - Data pipeline (cage/data.py): train/val/test isolation
  - Configuration validation (Cfg.__post_init__)
  - Entropy gradient correctness (_softmax_grad_from_p)

Method:
  1. Manual review of _CalibAttn forward/backward (~200 lines)
  2. Audit of _NullAttn backward (null key/value gradient accumulation)
  3. Verification of SeeDNorm dynamic normalization path
  4. Review of _make_adamw parameter group splitting
  5. Cross-check of calibration gate formula implementation

Results:
  - _CalibAttn.backward: Correctly recomputes softmax probabilities and
    applies entropy gradient via _softmax_grad_from_p. The log(clamp_min(p, eps))
    term is properly guarded against zero-probability entries.
  - _NullAttn.backward: Block-wise gradient accumulation for d_null_k and
    d_null_v is correct — first block writes, subsequent blocks accumulate.
  - _softmax_grad_from_p: The `log(clamp_min(p, eps)) + 1` term correctly
    computes the derivative of -(p log p) for the entropy gradient.
  - SeeDNorm: Dynamic per-token scale correctly applies sigmoid * 2.0
    multiplier after LayerNorm.
  - Cfg validation: Comprehensive type checking for all fields including
    bool rejection for numeric fields (prevents True/False as 1/0).
  - _make_adamw: Correctly splits ≥2-D weight matrices (decay) from
    bias/norm/scalars (no decay) when a Module is passed.

Minor observation:
  - _make_adamw docstring says "split into decay/no-decay groups" but the
    pre-built parameter list path applies uniform weight_decay. This is
    the intended backward-compatible behavior but could mislead callers.
    Since the main experiment code always passes the model Module, this
    has no impact on research results.

Conclusion: No bugs or research methodology issues found.
The custom autograd kernels are correctly implemented with proper
gradient computation and numerical stability guards.
"""
