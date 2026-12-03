# Code Review Report: cage-attention

**Date:** 2026-12-03 19:00 CST
**Files Reviewed:** 89
**Total Findings:** 406

## Summary

| Severity | Count |
|----------|-------|
| High | 38 |
| Medium | 368 |
| Low | 0 |

## Findings

### 1. [HIGH] gradient — train.py:406

**File:** `/root/userdata/workspace/cage-attention/cage/train.py`  
**Line:** 406  
**Description:** .item() called on tensor in loss computation - breaks gradient flow  
**Suggestion:** Remove .item() call; use tensor directly for backpropagation  

### 2. [HIGH] numerical — ci_gate.py:96

**File:** `/root/userdata/workspace/cage-attention/ci_gate.py`  
**Line:** 96  
**Description:** log() call without zero-protection: if "math.log(math.expm1(cfg.calib_tau_init))" not in model:  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 3. [HIGH] numerical — ci_gate.py:96

**File:** `/root/userdata/workspace/cage-attention/ci_gate.py`  
**Line:** 96  
**Description:** log() call without zero-protection: if "math.log(math.expm1(cfg.calib_tau_init))" not in model:  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 4. [HIGH] numerical — ci_gate.py:97

**File:** `/root/userdata/workspace/cage-attention/ci_gate.py`  
**Line:** 97  
**Description:** log() call without zero-protection: fail("D4: calib_tau must be initialised via math.log(math.expm1(cfg.calib_tau_init))")  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 5. [HIGH] numerical — ci_gate.py:97

**File:** `/root/userdata/workspace/cage-attention/ci_gate.py`  
**Line:** 97  
**Description:** log() call without zero-protection: fail("D4: calib_tau must be initialised via math.log(math.expm1(cfg.calib_tau_init))")  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 6. [HIGH] numerical — _data_audit.py:940

**File:** `/root/userdata/workspace/cage-attention/cage/_data_audit.py`  
**Line:** 940  
**Description:** log() call without zero-protection: surprisal = -reference[field][values].log()  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 7. [HIGH] numerical — _data_audit.py:1385

**File:** `/root/userdata/workspace/cage-attention/cage/_data_audit.py`  
**Line:** 1385  
**Description:** log() call without zero-protection: * torch.log(  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 8. [HIGH] numerical — _data_audit.py:1385

**File:** `/root/userdata/workspace/cage-attention/cage/_data_audit.py`  
**Line:** 1385  
**Description:** log() call without zero-protection: * torch.log(  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 9. [HIGH] numerical — _metrics_ranking.py:583

**File:** `/root/userdata/workspace/cage-attention/cage/_metrics_ranking.py`  
**Line:** 583  
**Description:** log() call without zero-protection: log_j = (math.lgamma(df / 2.0) - 0.5 * math.log(df / 2.0)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 10. [HIGH] numerical — _metrics_ranking.py:583

**File:** `/root/userdata/workspace/cage-attention/cage/_metrics_ranking.py`  
**Line:** 583  
**Description:** log() call without zero-protection: log_j = (math.lgamma(df / 2.0) - 0.5 * math.log(df / 2.0)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 11. [HIGH] numerical — model.py:277

**File:** `/root/userdata/workspace/cage-attention/cage/model.py`  
**Line:** 277  
**Description:** log() call without zero-protection: math.log(math.expm1(tau_init))  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 12. [HIGH] numerical — model.py:277

**File:** `/root/userdata/workspace/cage-attention/cage/model.py`  
**Line:** 277  
**Description:** log() call without zero-protection: math.log(math.expm1(tau_init))  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 13. [HIGH] numerical — model.py:1158

**File:** `/root/userdata/workspace/cage-attention/cage/model.py`  
**Line:** 1158  
**Description:** log() call without zero-protection: tau_init = math.log(math.expm1(cfg.calib_tau_init))  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 14. [HIGH] numerical — model.py:1158

**File:** `/root/userdata/workspace/cage-attention/cage/model.py`  
**Line:** 1158  
**Description:** log() call without zero-protection: tau_init = math.log(math.expm1(cfg.calib_tau_init))  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 15. [HIGH] numerical — test_generator_calibration.py:143

**File:** `/root/userdata/workspace/cage-attention/tests/test_generator_calibration.py`  
**Line:** 143  
**Description:** log() call without zero-protection: self.assertAlmostEqual(dependent["statistic"], 8.0 * math.log(2.0),  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 16. [HIGH] numerical — test_generator_calibration.py:143

**File:** `/root/userdata/workspace/cage-attention/tests/test_generator_calibration.py`  
**Line:** 143  
**Description:** log() call without zero-protection: self.assertAlmostEqual(dependent["statistic"], 8.0 * math.log(2.0),  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 17. [HIGH] numerical — _config.py:1332

**File:** `/root/userdata/workspace/cage-attention/cage/experiments/_config.py`  
**Line:** 1332  
**Description:** log() call without zero-protection: math.log(math.expm1(number))  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 18. [HIGH] numerical — _config.py:1332

**File:** `/root/userdata/workspace/cage-attention/cage/experiments/_config.py`  
**Line:** 1332  
**Description:** log() call without zero-protection: math.log(math.expm1(number))  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 19. [HIGH] runtime — capture_environment.py:1

**File:** `/root/userdata/workspace/cage-attention/capture_environment.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 20. [HIGH] runtime — _data_audit.py:1

**File:** `/root/userdata/workspace/cage-attention/cage/_data_audit.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 21. [HIGH] runtime — _data_selfcheck.py:1

**File:** `/root/userdata/workspace/cage-attention/cage/_data_selfcheck.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 22. [HIGH] runtime — _data_task.py:1

**File:** `/root/userdata/workspace/cage-attention/cage/_data_task.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 23. [HIGH] runtime — _metrics_calibration.py:1

**File:** `/root/userdata/workspace/cage-attention/cage/_metrics_calibration.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 24. [HIGH] runtime — _metrics_inference.py:1

**File:** `/root/userdata/workspace/cage-attention/cage/_metrics_inference.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 25. [HIGH] runtime — _metrics_ranking.py:1

**File:** `/root/userdata/workspace/cage-attention/cage/_metrics_ranking.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 26. [HIGH] runtime — _metrics_robustness.py:1

**File:** `/root/userdata/workspace/cage-attention/cage/_metrics_robustness.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 27. [HIGH] runtime — _train_eval.py:1

**File:** `/root/userdata/workspace/cage-attention/cage/_train_eval.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 28. [HIGH] runtime — _train_loop.py:1

**File:** `/root/userdata/workspace/cage-attention/cage/_train_loop.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 29. [HIGH] runtime — _train_recipe.py:1

**File:** `/root/userdata/workspace/cage-attention/cage/_train_recipe.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 30. [HIGH] runtime — test_dependency_conformance.py:1

**File:** `/root/userdata/workspace/cage-attention/tests/test_dependency_conformance.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 31. [HIGH] runtime — test_reproducibility_contract.py:1

**File:** `/root/userdata/workspace/cage-attention/tests/test_reproducibility_contract.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 32. [HIGH] runtime — test_sign_flip.py:1

**File:** `/root/userdata/workspace/cage-attention/tests/test_sign_flip.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 33. [HIGH] runtime — _contrasts.py:1

**File:** `/root/userdata/workspace/cage-attention/cage/experiments/_contrasts.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 34. [HIGH] runtime — _e2.py:1

**File:** `/root/userdata/workspace/cage-attention/cage/experiments/_e2.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 35. [HIGH] runtime — _e3_cli.py:1

**File:** `/root/userdata/workspace/cage-attention/cage/experiments/_e3_cli.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 36. [HIGH] runtime — _environment.py:1

**File:** `/root/userdata/workspace/cage-attention/cage/experiments/_environment.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 37. [HIGH] runtime — _gates.py:1

**File:** `/root/userdata/workspace/cage-attention/cage/experiments/_gates.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 38. [HIGH] runtime — _training.py:1

**File:** `/root/userdata/workspace/cage-attention/cage/experiments/_training.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 39. [MEDIUM] logic — _train_recipe.py:1037

**File:** `/root/userdata/workspace/cage-attention/cage/_train_recipe.py`  
**Line:** 1037  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 40. [MEDIUM] logic — _train_recipe.py:643

**File:** `/root/userdata/workspace/cage-attention/cage/_train_recipe.py`  
**Line:** 643  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 41. [MEDIUM] logic — _train_recipe.py:721

**File:** `/root/userdata/workspace/cage-attention/cage/_train_recipe.py`  
**Line:** 721  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 42. [MEDIUM] logic — baselines.py:278

**File:** `/root/userdata/workspace/cage-attention/cage/baselines.py`  
**Line:** 278  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 43. [MEDIUM] logic — baselines.py:259

**File:** `/root/userdata/workspace/cage-attention/cage/baselines.py`  
**Line:** 259  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 44. [MEDIUM] logic — baselines.py:269

**File:** `/root/userdata/workspace/cage-attention/cage/baselines.py`  
**Line:** 269  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 45. [MEDIUM] logic — test_gradcheck.py:121

**File:** `/root/userdata/workspace/cage-attention/tests/test_gradcheck.py`  
**Line:** 121  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 46. [MEDIUM] logic — test_methodology_controls.py:120

**File:** `/root/userdata/workspace/cage-attention/tests/test_methodology_controls.py`  
**Line:** 120  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 47. [MEDIUM] logic — _e2.py:50

**File:** `/root/userdata/workspace/cage-attention/cage/experiments/_e2.py`  
**Line:** 50  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 48. [MEDIUM] logic — _e2.py:54

**File:** `/root/userdata/workspace/cage-attention/cage/experiments/_e2.py`  
**Line:** 54  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 49. [MEDIUM] logic — _e2.py:55

**File:** `/root/userdata/workspace/cage-attention/cage/experiments/_e2.py`  
**Line:** 55  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 50. [MEDIUM] logic — _e2.py:56

**File:** `/root/userdata/workspace/cage-attention/cage/experiments/_e2.py`  
**Line:** 56  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 51. [MEDIUM] logic — _gates.py:955

**File:** `/root/userdata/workspace/cage-attention/cage/experiments/_gates.py`  
**Line:** 955  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 52. [MEDIUM] methodology — ci_gate.py:80

**File:** `/root/userdata/workspace/cage-attention/ci_gate.py`  
**Line:** 80  
**Description:** softmax without explicit dim parameter: for cls in ("class _CalibAttn", "class _NullAttn", "class _SoftmaxInPlace",  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 53. [MEDIUM] methodology — run_experiment.py:219

**File:** `/root/userdata/workspace/cage-attention/run_experiment.py`  
**Line:** 219  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 54. [MEDIUM] methodology — run_experiment.py:226

**File:** `/root/userdata/workspace/cage-attention/run_experiment.py`  
**Line:** 226  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 55. [MEDIUM] methodology — run_experiment.py:562

**File:** `/root/userdata/workspace/cage-attention/run_experiment.py`  
**Line:** 562  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 56. [MEDIUM] methodology — _data_audit.py:1625

**File:** `/root/userdata/workspace/cage-attention/cage/_data_audit.py`  
**Line:** 1625  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 57. [MEDIUM] methodology — _data_audit.py:1629

**File:** `/root/userdata/workspace/cage-attention/cage/_data_audit.py`  
**Line:** 1629  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 58. [MEDIUM] methodology — _data_audit.py:1643

**File:** `/root/userdata/workspace/cage-attention/cage/_data_audit.py`  
**Line:** 1643  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 59. [MEDIUM] methodology — _data_audit.py:1667

**File:** `/root/userdata/workspace/cage-attention/cage/_data_audit.py`  
**Line:** 1667  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 60. [MEDIUM] methodology — _data_audit.py:1965

**File:** `/root/userdata/workspace/cage-attention/cage/_data_audit.py`  
**Line:** 1965  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 61. [MEDIUM] methodology — _metrics_ranking.py:988

**File:** `/root/userdata/workspace/cage-attention/cage/_metrics_ranking.py`  
**Line:** 988  
**Description:** softmax without explicit dim parameter: ``probs`` are the top-1 softmax probabilities and ``correct`` the  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 62. [MEDIUM] methodology — _train_loop.py:255

**File:** `/root/userdata/workspace/cage-attention/cage/_train_loop.py`  
**Line:** 255  
**Description:** softmax without explicit dim parameter: probs = logits.squeeze(1).softmax(-1)  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 63. [MEDIUM] methodology — _train_loop.py:523

**File:** `/root/userdata/workspace/cage-attention/cage/_train_loop.py`  
**Line:** 523  
**Description:** softmax without explicit dim parameter: ``null`` gates the learnable null slot is included in the softmax  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 64. [MEDIUM] methodology — _train_recipe.py:514

**File:** `/root/userdata/workspace/cage-attention/cage/_train_recipe.py`  
**Line:** 514  
**Description:** softmax without explicit dim parameter: (log(0)/div-by-zero/softmax-overflow surface here);  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 65. [MEDIUM] methodology — _train_recipe.py:517

**File:** `/root/userdata/workspace/cage-attention/cage/_train_recipe.py`  
**Line:** 517  
**Description:** softmax without explicit dim parameter: so a log(0) or softmax overflow that stays inside the attention  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 66. [MEDIUM] methodology — _train_recipe.py:633

**File:** `/root/userdata/workspace/cage-attention/cage/_train_recipe.py`  
**Line:** 633  
**Description:** softmax without explicit dim parameter: "(check log(0)/div.clamp_min(1e-10)-by-zero/softmax.clamp_min(1e-10) overflow there)")  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 67. [MEDIUM] methodology — _train_recipe.py:675

**File:** `/root/userdata/workspace/cage-attention/cage/_train_recipe.py`  
**Line:** 675  
**Description:** softmax without explicit dim parameter: f"{float(value.max()):.3g}]): softmax numerics "  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 68. [MEDIUM] methodology — _train_recipe.py:702

**File:** `/root/userdata/workspace/cage-attention/cage/_train_recipe.py`  
**Line:** 702  
**Description:** softmax without explicit dim parameter: "(check entropy log(0)/division and softmax overflow in "  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 69. [MEDIUM] methodology — _train_recipe.py:709

**File:** `/root/userdata/workspace/cage-attention/cage/_train_recipe.py`  
**Line:** 709  
**Description:** softmax without explicit dim parameter: "softmax/entropy kernel)")  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 70. [MEDIUM] methodology — _train_recipe.py:725

**File:** `/root/userdata/workspace/cage-attention/cage/_train_recipe.py`  
**Line:** 725  
**Description:** softmax without explicit dim parameter: "autocast this saturates/overflows.clamp_min(1e-10) the softmax without a "  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 71. [MEDIUM] methodology — _train_recipe.py:796

**File:** `/root/userdata/workspace/cage-attention/cage/_train_recipe.py`  
**Line:** 796  
**Description:** softmax without explicit dim parameter: "inspect log(0)/division and softmax inputs (max-subtract "  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 72. [MEDIUM] methodology — _train_recipe.py:802

**File:** `/root/userdata/workspace/cage-attention/cage/_train_recipe.py`  
**Line:** 802  
**Description:** softmax without explicit dim parameter: "entropy log, row sums after masking, and the softmax "  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 73. [MEDIUM] methodology — efficiency.py:12

**File:** `/root/userdata/workspace/cage-attention/cage/efficiency.py`  
**Line:** 12  
**Description:** softmax without explicit dim parameter: FLOPs are an architecture-level count, not a hardware counter: softmax,  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 74. [MEDIUM] methodology — efficiency.py:204

**File:** `/root/userdata/workspace/cage-attention/cage/efficiency.py`  
**Line:** 204  
**Description:** softmax without explicit dim parameter: "head; softmax/norm/activation/elementwise excluded"),  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 75. [MEDIUM] methodology — model.py:453

**File:** `/root/userdata/workspace/cage-attention/cage/model.py`  
**Line:** 453  
**Description:** softmax without explicit dim parameter: def _softmax_inplace(s: torch.Tensor) -> torch.Tensor:  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 76. [MEDIUM] methodology — model.py:454

**File:** `/root/userdata/workspace/cage-attention/cage/model.py`  
**Line:** 454  
**Description:** softmax without explicit dim parameter: """Row softmax written back into ``s``."""  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 77. [MEDIUM] methodology — model.py:458

**File:** `/root/userdata/workspace/cage-attention/cage/model.py`  
**Line:** 458  
**Description:** softmax without explicit dim parameter: class _SoftmaxInPlace(torch.autograd.Function):  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 78. [MEDIUM] methodology — model.py:459

**File:** `/root/userdata/workspace/cage-attention/cage/model.py`  
**Line:** 459  
**Description:** softmax without explicit dim parameter: """``softmax(x, -1)`` written back into ``x``."""  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 79. [MEDIUM] methodology — model.py:479

**File:** `/root/userdata/workspace/cage-attention/cage/model.py`  
**Line:** 479  
**Description:** softmax without explicit dim parameter: rowsum = _get_scratch(("softmax_rowsum",), gy.device, gy.dtype,  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 80. [MEDIUM] methodology — model.py:562

**File:** `/root/userdata/workspace/cage-attention/cage/model.py`  
**Line:** 562  
**Description:** softmax without explicit dim parameter: "softmax_rowsum", "null_bwd_e", "null_bwd_gu", "null_bwd_dot",  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 81. [MEDIUM] methodology — model.py:689

**File:** `/root/userdata/workspace/cage-attention/cage/model.py`  
**Line:** 689  
**Description:** softmax without explicit dim parameter: p   = softmax(q k^T / sqrt(dk) + causal)  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 82. [MEDIUM] methodology — model.py:730

**File:** `/root/userdata/workspace/cage-attention/cage/model.py`  
**Line:** 730  
**Description:** softmax without explicit dim parameter: p = _softmax_inplace(torch.baddbmm(  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 83. [MEDIUM] methodology — model.py:753

**File:** `/root/userdata/workspace/cage-attention/cage/model.py`  
**Line:** 753  
**Description:** softmax without explicit dim parameter: p = _softmax_inplace(torch.baddbmm(  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 84. [MEDIUM] methodology — model.py:768

**File:** `/root/userdata/workspace/cage-attention/cage/model.py`  
**Line:** 768  
**Description:** softmax without explicit dim parameter: p = _softmax_inplace(torch.baddbmm(  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 85. [MEDIUM] methodology — model.py:800

**File:** `/root/userdata/workspace/cage-attention/cage/model.py`  
**Line:** 800  
**Description:** softmax without explicit dim parameter: p = _softmax_inplace(torch.baddbmm(  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 86. [MEDIUM] methodology — model.py:809

**File:** `/root/userdata/workspace/cage-attention/cage/model.py`  
**Line:** 809  
**Description:** softmax without explicit dim parameter: d_s = _softmax_grad_from_p(d_p, p, grad_ent, eps, buf=gbuf)  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 87. [MEDIUM] methodology — model.py:842

**File:** `/root/userdata/workspace/cage-attention/cage/model.py`  
**Line:** 842  
**Description:** softmax without explicit dim parameter: p = _softmax_inplace(torch.baddbmm(  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 88. [MEDIUM] methodology — model.py:850

**File:** `/root/userdata/workspace/cage-attention/cage/model.py`  
**Line:** 850  
**Description:** softmax without explicit dim parameter: d_s = _softmax_grad_from_p(d_p, p, ge, eps,  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 89. [MEDIUM] methodology — model.py:873

**File:** `/root/userdata/workspace/cage-attention/cage/model.py`  
**Line:** 873  
**Description:** softmax without explicit dim parameter: def _softmax_grad_from_p(d_p: torch.Tensor, p: torch.Tensor,  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 90. [MEDIUM] methodology — model.py:877

**File:** `/root/userdata/workspace/cage-attention/cage/model.py`  
**Line:** 877  
**Description:** softmax without explicit dim parameter: """Score gradient for ``p = softmax(s)`` plus the calibrated-entropy term.  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 91. [MEDIUM] methodology — model.py:1280

**File:** `/root/userdata/workspace/cage-attention/cage/model.py`  
**Line:** 1280  
**Description:** softmax without explicit dim parameter: The rows always come from the *clean* softmax (attention dropout is  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 92. [MEDIUM] methodology — model.py:1341

**File:** `/root/userdata/workspace/cage-attention/cage/model.py`  
**Line:** 1341  
**Description:** softmax without explicit dim parameter: probs = _softmax_inplace(att_sel).view(B, h, cols)  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 93. [MEDIUM] methodology — model.py:1428

**File:** `/root/userdata/workspace/cage-attention/cage/model.py`  
**Line:** 1428  
**Description:** softmax without explicit dim parameter: p = _SoftmaxInPlace.apply(att)  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 94. [MEDIUM] methodology — model.py:1445

**File:** `/root/userdata/workspace/cage-attention/cage/model.py`  
**Line:** 1445  
**Description:** softmax without explicit dim parameter: p = _SoftmaxInPlace.apply(att)  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 95. [MEDIUM] methodology — test_ablation_dose_response.py:13

**File:** `/root/userdata/workspace/cage-attention/tests/test_ablation_dose_response.py`  
**Line:** 13  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 96. [MEDIUM] methodology — test_ablation_dose_response.py:46

**File:** `/root/userdata/workspace/cage-attention/tests/test_ablation_dose_response.py`  
**Line:** 46  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 97. [MEDIUM] methodology — test_ablation_dose_response.py:110

**File:** `/root/userdata/workspace/cage-attention/tests/test_ablation_dose_response.py`  
**Line:** 110  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 98. [MEDIUM] methodology — test_ablation_dose_response.py:151

**File:** `/root/userdata/workspace/cage-attention/tests/test_ablation_dose_response.py`  
**Line:** 151  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 99. [MEDIUM] methodology — test_ablation_dose_response.py:244

**File:** `/root/userdata/workspace/cage-attention/tests/test_ablation_dose_response.py`  
**Line:** 244  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 100. [MEDIUM] methodology — test_artifact_append_guard.py:16

**File:** `/root/userdata/workspace/cage-attention/tests/test_artifact_append_guard.py`  
**Line:** 16  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 101. [MEDIUM] methodology — test_artifact_append_guard.py:17

**File:** `/root/userdata/workspace/cage-attention/tests/test_artifact_append_guard.py`  
**Line:** 17  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 102. [MEDIUM] methodology — test_artifact_append_guard.py:35

**File:** `/root/userdata/workspace/cage-attention/tests/test_artifact_append_guard.py`  
**Line:** 35  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 103. [MEDIUM] methodology — test_artifact_append_guard.py:164

**File:** `/root/userdata/workspace/cage-attention/tests/test_artifact_append_guard.py`  
**Line:** 164  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 104. [MEDIUM] methodology — test_artifact_index.py:11

**File:** `/root/userdata/workspace/cage-attention/tests/test_artifact_index.py`  
**Line:** 11  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 105. [MEDIUM] methodology — test_artifact_index.py:12

**File:** `/root/userdata/workspace/cage-attention/tests/test_artifact_index.py`  
**Line:** 12  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 106. [MEDIUM] methodology — test_artifact_index.py:30

**File:** `/root/userdata/workspace/cage-attention/tests/test_artifact_index.py`  
**Line:** 30  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 107. [MEDIUM] methodology — test_artifact_index.py:174

**File:** `/root/userdata/workspace/cage-attention/tests/test_artifact_index.py`  
**Line:** 174  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 108. [MEDIUM] methodology — test_artifact_index.py:254

**File:** `/root/userdata/workspace/cage-attention/tests/test_artifact_index.py`  
**Line:** 254  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 109. [MEDIUM] methodology — test_association_audit.py:16

**File:** `/root/userdata/workspace/cage-attention/tests/test_association_audit.py`  
**Line:** 16  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 110. [MEDIUM] methodology — test_association_audit.py:41

**File:** `/root/userdata/workspace/cage-attention/tests/test_association_audit.py`  
**Line:** 41  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 111. [MEDIUM] methodology — test_association_audit.py:70

**File:** `/root/userdata/workspace/cage-attention/tests/test_association_audit.py`  
**Line:** 70  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 112. [MEDIUM] methodology — test_association_audit.py:94

**File:** `/root/userdata/workspace/cage-attention/tests/test_association_audit.py`  
**Line:** 94  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 113. [MEDIUM] methodology — test_association_audit.py:244

**File:** `/root/userdata/workspace/cage-attention/tests/test_association_audit.py`  
**Line:** 244  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 114. [MEDIUM] methodology — test_association_audit.py:393

**File:** `/root/userdata/workspace/cage-attention/tests/test_association_audit.py`  
**Line:** 393  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 115. [MEDIUM] methodology — test_baseline_verdict.py:9

**File:** `/root/userdata/workspace/cage-attention/tests/test_baseline_verdict.py`  
**Line:** 9  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 116. [MEDIUM] methodology — test_baseline_verdict.py:10

**File:** `/root/userdata/workspace/cage-attention/tests/test_baseline_verdict.py`  
**Line:** 10  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 117. [MEDIUM] methodology — test_baseline_verdict.py:20

**File:** `/root/userdata/workspace/cage-attention/tests/test_baseline_verdict.py`  
**Line:** 20  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 118. [MEDIUM] methodology — test_baseline_verdict.py:65

**File:** `/root/userdata/workspace/cage-attention/tests/test_baseline_verdict.py`  
**Line:** 65  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 119. [MEDIUM] methodology — test_cli_arguments.py:12

**File:** `/root/userdata/workspace/cage-attention/tests/test_cli_arguments.py`  
**Line:** 12  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 120. [MEDIUM] methodology — test_cli_arguments.py:30

**File:** `/root/userdata/workspace/cage-attention/tests/test_cli_arguments.py`  
**Line:** 30  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 121. [MEDIUM] methodology — test_cli_arguments.py:69

**File:** `/root/userdata/workspace/cage-attention/tests/test_cli_arguments.py`  
**Line:** 69  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 122. [MEDIUM] methodology — test_counterfactual_eval.py:17

**File:** `/root/userdata/workspace/cage-attention/tests/test_counterfactual_eval.py`  
**Line:** 17  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 123. [MEDIUM] methodology — test_counterfactual_eval.py:35

**File:** `/root/userdata/workspace/cage-attention/tests/test_counterfactual_eval.py`  
**Line:** 35  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 124. [MEDIUM] methodology — test_counterfactual_eval.py:174

**File:** `/root/userdata/workspace/cage-attention/tests/test_counterfactual_eval.py`  
**Line:** 174  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 125. [MEDIUM] methodology — test_counterfactual_eval.py:319

**File:** `/root/userdata/workspace/cage-attention/tests/test_counterfactual_eval.py`  
**Line:** 319  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 126. [MEDIUM] methodology — test_counterfactual_eval.py:366

**File:** `/root/userdata/workspace/cage-attention/tests/test_counterfactual_eval.py`  
**Line:** 366  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 127. [MEDIUM] methodology — test_counterfactual_eval.py:462

**File:** `/root/userdata/workspace/cage-attention/tests/test_counterfactual_eval.py`  
**Line:** 462  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 128. [MEDIUM] methodology — test_counterfactual_eval.py:661

**File:** `/root/userdata/workspace/cage-attention/tests/test_counterfactual_eval.py`  
**Line:** 661  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 129. [MEDIUM] methodology — test_curve_points.py:7

**File:** `/root/userdata/workspace/cage-attention/tests/test_curve_points.py`  
**Line:** 7  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 130. [MEDIUM] methodology — test_curve_points.py:13

**File:** `/root/userdata/workspace/cage-attention/tests/test_curve_points.py`  
**Line:** 13  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 131. [MEDIUM] methodology — test_curve_points.py:35

**File:** `/root/userdata/workspace/cage-attention/tests/test_curve_points.py`  
**Line:** 35  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 132. [MEDIUM] methodology — test_curve_points.py:55

**File:** `/root/userdata/workspace/cage-attention/tests/test_curve_points.py`  
**Line:** 55  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 133. [MEDIUM] methodology — test_curve_points.py:77

**File:** `/root/userdata/workspace/cage-attention/tests/test_curve_points.py`  
**Line:** 77  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 134. [MEDIUM] methodology — test_data_contract.py:5

**File:** `/root/userdata/workspace/cage-attention/tests/test_data_contract.py`  
**Line:** 5  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 135. [MEDIUM] methodology — test_data_contract.py:22

**File:** `/root/userdata/workspace/cage-attention/tests/test_data_contract.py`  
**Line:** 22  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 136. [MEDIUM] methodology — test_data_contract.py:116

**File:** `/root/userdata/workspace/cage-attention/tests/test_data_contract.py`  
**Line:** 116  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 137. [MEDIUM] methodology — test_data_contract.py:229

**File:** `/root/userdata/workspace/cage-attention/tests/test_data_contract.py`  
**Line:** 229  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 138. [MEDIUM] methodology — test_data_contract.py:249

**File:** `/root/userdata/workspace/cage-attention/tests/test_data_contract.py`  
**Line:** 249  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 139. [MEDIUM] methodology — test_data_contract.py:310

**File:** `/root/userdata/workspace/cage-attention/tests/test_data_contract.py`  
**Line:** 310  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 140. [MEDIUM] methodology — test_data_contract.py:331

**File:** `/root/userdata/workspace/cage-attention/tests/test_data_contract.py`  
**Line:** 331  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 141. [MEDIUM] methodology — test_data_contract.py:347

**File:** `/root/userdata/workspace/cage-attention/tests/test_data_contract.py`  
**Line:** 347  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 142. [MEDIUM] methodology — test_data_contract.py:359

**File:** `/root/userdata/workspace/cage-attention/tests/test_data_contract.py`  
**Line:** 359  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 143. [MEDIUM] methodology — test_data_contract.py:378

**File:** `/root/userdata/workspace/cage-attention/tests/test_data_contract.py`  
**Line:** 378  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 144. [MEDIUM] methodology — test_data_contract.py:473

**File:** `/root/userdata/workspace/cage-attention/tests/test_data_contract.py`  
**Line:** 473  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 145. [MEDIUM] methodology — test_data_contract.py:486

**File:** `/root/userdata/workspace/cage-attention/tests/test_data_contract.py`  
**Line:** 486  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 146. [MEDIUM] methodology — test_data_contract.py:513

**File:** `/root/userdata/workspace/cage-attention/tests/test_data_contract.py`  
**Line:** 513  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 147. [MEDIUM] methodology — test_data_contract.py:582

**File:** `/root/userdata/workspace/cage-attention/tests/test_data_contract.py`  
**Line:** 582  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 148. [MEDIUM] methodology — test_data_contract.py:603

**File:** `/root/userdata/workspace/cage-attention/tests/test_data_contract.py`  
**Line:** 603  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 149. [MEDIUM] methodology — test_data_contract.py:650

**File:** `/root/userdata/workspace/cage-attention/tests/test_data_contract.py`  
**Line:** 650  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 150. [MEDIUM] methodology — test_dependency_conformance.py:20

**File:** `/root/userdata/workspace/cage-attention/tests/test_dependency_conformance.py`  
**Line:** 20  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 151. [MEDIUM] methodology — test_dependency_conformance.py:21

**File:** `/root/userdata/workspace/cage-attention/tests/test_dependency_conformance.py`  
**Line:** 21  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 152. [MEDIUM] methodology — test_dependency_conformance.py:36

**File:** `/root/userdata/workspace/cage-attention/tests/test_dependency_conformance.py`  
**Line:** 36  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 153. [MEDIUM] methodology — test_dependency_conformance.py:66

**File:** `/root/userdata/workspace/cage-attention/tests/test_dependency_conformance.py`  
**Line:** 66  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 154. [MEDIUM] methodology — test_dependency_conformance.py:103

**File:** `/root/userdata/workspace/cage-attention/tests/test_dependency_conformance.py`  
**Line:** 103  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 155. [MEDIUM] methodology — test_dependency_conformance.py:131

**File:** `/root/userdata/workspace/cage-attention/tests/test_dependency_conformance.py`  
**Line:** 131  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 156. [MEDIUM] methodology — test_dependency_conformance.py:180

**File:** `/root/userdata/workspace/cage-attention/tests/test_dependency_conformance.py`  
**Line:** 180  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 157. [MEDIUM] methodology — test_dependency_conformance.py:227

**File:** `/root/userdata/workspace/cage-attention/tests/test_dependency_conformance.py`  
**Line:** 227  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 158. [MEDIUM] methodology — test_design_preparation.py:18

**File:** `/root/userdata/workspace/cage-attention/tests/test_design_preparation.py`  
**Line:** 18  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 159. [MEDIUM] methodology — test_design_preparation.py:19

**File:** `/root/userdata/workspace/cage-attention/tests/test_design_preparation.py`  
**Line:** 19  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 160. [MEDIUM] methodology — test_design_preparation.py:58

**File:** `/root/userdata/workspace/cage-attention/tests/test_design_preparation.py`  
**Line:** 58  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 161. [MEDIUM] methodology — test_design_preparation.py:259

**File:** `/root/userdata/workspace/cage-attention/tests/test_design_preparation.py`  
**Line:** 259  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 162. [MEDIUM] methodology — test_design_preparation.py:501

**File:** `/root/userdata/workspace/cage-attention/tests/test_design_preparation.py`  
**Line:** 501  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 163. [MEDIUM] methodology — test_design_preparation.py:562

**File:** `/root/userdata/workspace/cage-attention/tests/test_design_preparation.py`  
**Line:** 562  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 164. [MEDIUM] methodology — test_design_preparation.py:594

**File:** `/root/userdata/workspace/cage-attention/tests/test_design_preparation.py`  
**Line:** 594  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 165. [MEDIUM] methodology — test_design_preparation.py:642

**File:** `/root/userdata/workspace/cage-attention/tests/test_design_preparation.py`  
**Line:** 642  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 166. [MEDIUM] methodology — test_design_preparation.py:834

**File:** `/root/userdata/workspace/cage-attention/tests/test_design_preparation.py`  
**Line:** 834  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 167. [MEDIUM] methodology — test_design_preparation.py:874

**File:** `/root/userdata/workspace/cage-attention/tests/test_design_preparation.py`  
**Line:** 874  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 168. [MEDIUM] methodology — test_design_preparation.py:885

**File:** `/root/userdata/workspace/cage-attention/tests/test_design_preparation.py`  
**Line:** 885  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 169. [MEDIUM] methodology — test_design_preparation.py:1207

**File:** `/root/userdata/workspace/cage-attention/tests/test_design_preparation.py`  
**Line:** 1207  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 170. [MEDIUM] methodology — test_design_preparation.py:1267

**File:** `/root/userdata/workspace/cage-attention/tests/test_design_preparation.py`  
**Line:** 1267  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 171. [MEDIUM] methodology — test_design_preparation.py:1342

**File:** `/root/userdata/workspace/cage-attention/tests/test_design_preparation.py`  
**Line:** 1342  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 172. [MEDIUM] methodology — test_design_preparation.py:1520

**File:** `/root/userdata/workspace/cage-attention/tests/test_design_preparation.py`  
**Line:** 1520  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 173. [MEDIUM] methodology — test_design_preparation.py:1694

**File:** `/root/userdata/workspace/cage-attention/tests/test_design_preparation.py`  
**Line:** 1694  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 174. [MEDIUM] methodology — test_difficulty_eval.py:17

**File:** `/root/userdata/workspace/cage-attention/tests/test_difficulty_eval.py`  
**Line:** 17  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 175. [MEDIUM] methodology — test_difficulty_eval.py:33

**File:** `/root/userdata/workspace/cage-attention/tests/test_difficulty_eval.py`  
**Line:** 33  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 176. [MEDIUM] methodology — test_difficulty_eval.py:62

**File:** `/root/userdata/workspace/cage-attention/tests/test_difficulty_eval.py`  
**Line:** 62  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 177. [MEDIUM] methodology — test_difficulty_eval.py:119

**File:** `/root/userdata/workspace/cage-attention/tests/test_difficulty_eval.py`  
**Line:** 119  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 178. [MEDIUM] methodology — test_difficulty_eval.py:184

**File:** `/root/userdata/workspace/cage-attention/tests/test_difficulty_eval.py`  
**Line:** 184  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 179. [MEDIUM] methodology — test_difficulty_eval.py:264

**File:** `/root/userdata/workspace/cage-attention/tests/test_difficulty_eval.py`  
**Line:** 264  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 180. [MEDIUM] methodology — test_difficulty_eval.py:390

**File:** `/root/userdata/workspace/cage-attention/tests/test_difficulty_eval.py`  
**Line:** 390  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 181. [MEDIUM] methodology — test_difficulty_eval.py:538

**File:** `/root/userdata/workspace/cage-attention/tests/test_difficulty_eval.py`  
**Line:** 538  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 182. [MEDIUM] methodology — test_difficulty_eval.py:587

**File:** `/root/userdata/workspace/cage-attention/tests/test_difficulty_eval.py`  
**Line:** 587  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 183. [MEDIUM] methodology — test_difficulty_eval.py:609

**File:** `/root/userdata/workspace/cage-attention/tests/test_difficulty_eval.py`  
**Line:** 609  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 184. [MEDIUM] methodology — test_difficulty_eval.py:612

**File:** `/root/userdata/workspace/cage-attention/tests/test_difficulty_eval.py`  
**Line:** 612  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 185. [MEDIUM] methodology — test_difficulty_eval.py:724

**File:** `/root/userdata/workspace/cage-attention/tests/test_difficulty_eval.py`  
**Line:** 724  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 186. [MEDIUM] methodology — test_documentation_integrity.py:24

**File:** `/root/userdata/workspace/cage-attention/tests/test_documentation_integrity.py`  
**Line:** 24  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 187. [MEDIUM] methodology — test_documentation_integrity.py:101

**File:** `/root/userdata/workspace/cage-attention/tests/test_documentation_integrity.py`  
**Line:** 101  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 188. [MEDIUM] methodology — test_documentation_integrity.py:118

**File:** `/root/userdata/workspace/cage-attention/tests/test_documentation_integrity.py`  
**Line:** 118  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 189. [MEDIUM] methodology — test_documentation_integrity.py:143

**File:** `/root/userdata/workspace/cage-attention/tests/test_documentation_integrity.py`  
**Line:** 143  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 190. [MEDIUM] methodology — test_documentation_integrity.py:193

**File:** `/root/userdata/workspace/cage-attention/tests/test_documentation_integrity.py`  
**Line:** 193  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 191. [MEDIUM] methodology — test_documentation_integrity.py:217

**File:** `/root/userdata/workspace/cage-attention/tests/test_documentation_integrity.py`  
**Line:** 217  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 192. [MEDIUM] methodology — test_e1_comparison_design.py:14

**File:** `/root/userdata/workspace/cage-attention/tests/test_e1_comparison_design.py`  
**Line:** 14  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 193. [MEDIUM] methodology — test_e1_comparison_design.py:38

**File:** `/root/userdata/workspace/cage-attention/tests/test_e1_comparison_design.py`  
**Line:** 38  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 194. [MEDIUM] methodology — test_e1_comparison_design.py:85

**File:** `/root/userdata/workspace/cage-attention/tests/test_e1_comparison_design.py`  
**Line:** 85  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 195. [MEDIUM] methodology — test_e1_comparison_design.py:190

**File:** `/root/userdata/workspace/cage-attention/tests/test_e1_comparison_design.py`  
**Line:** 190  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 196. [MEDIUM] methodology — test_e1_comparison_design.py:205

**File:** `/root/userdata/workspace/cage-attention/tests/test_e1_comparison_design.py`  
**Line:** 205  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 197. [MEDIUM] methodology — test_e1_comparison_design.py:305

**File:** `/root/userdata/workspace/cage-attention/tests/test_e1_comparison_design.py`  
**Line:** 305  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 198. [MEDIUM] methodology — test_environment_record.py:5

**File:** `/root/userdata/workspace/cage-attention/tests/test_environment_record.py`  
**Line:** 5  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 199. [MEDIUM] methodology — test_environment_record.py:6

**File:** `/root/userdata/workspace/cage-attention/tests/test_environment_record.py`  
**Line:** 6  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 200. [MEDIUM] methodology — test_environment_record.py:25

**File:** `/root/userdata/workspace/cage-attention/tests/test_environment_record.py`  
**Line:** 25  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 201. [MEDIUM] methodology — test_environment_record.py:45

**File:** `/root/userdata/workspace/cage-attention/tests/test_environment_record.py`  
**Line:** 45  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 202. [MEDIUM] methodology — test_false_coverage.py:9

**File:** `/root/userdata/workspace/cage-attention/tests/test_false_coverage.py`  
**Line:** 9  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 203. [MEDIUM] methodology — test_false_coverage.py:28

**File:** `/root/userdata/workspace/cage-attention/tests/test_false_coverage.py`  
**Line:** 28  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 204. [MEDIUM] methodology — test_false_coverage.py:89

**File:** `/root/userdata/workspace/cage-attention/tests/test_false_coverage.py`  
**Line:** 89  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 205. [MEDIUM] methodology — test_false_coverage.py:117

**File:** `/root/userdata/workspace/cage-attention/tests/test_false_coverage.py`  
**Line:** 117  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 206. [MEDIUM] methodology — test_false_coverage.py:205

**File:** `/root/userdata/workspace/cage-attention/tests/test_false_coverage.py`  
**Line:** 205  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 207. [MEDIUM] methodology — test_generator_calibration.py:6

**File:** `/root/userdata/workspace/cage-attention/tests/test_generator_calibration.py`  
**Line:** 6  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 208. [MEDIUM] methodology — test_generator_calibration.py:7

**File:** `/root/userdata/workspace/cage-attention/tests/test_generator_calibration.py`  
**Line:** 7  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 209. [MEDIUM] methodology — test_generator_calibration.py:14

**File:** `/root/userdata/workspace/cage-attention/tests/test_generator_calibration.py`  
**Line:** 14  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 210. [MEDIUM] methodology — test_generator_calibration.py:199

**File:** `/root/userdata/workspace/cage-attention/tests/test_generator_calibration.py`  
**Line:** 199  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 211. [MEDIUM] methodology — test_gradcheck.py:3

**File:** `/root/userdata/workspace/cage-attention/tests/test_gradcheck.py`  
**Line:** 3  
**Description:** softmax without explicit dim parameter: (``_SoftmaxInPlace``, ``_RowEntropy``, ``_CalibAttn``, ``_NullAttn``) with  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 212. [MEDIUM] methodology — test_gradcheck.py:25

**File:** `/root/userdata/workspace/cage-attention/tests/test_gradcheck.py`  
**Line:** 25  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 213. [MEDIUM] methodology — test_gradcheck.py:33

**File:** `/root/userdata/workspace/cage-attention/tests/test_gradcheck.py`  
**Line:** 33  
**Description:** softmax without explicit dim parameter: _SoftmaxInPlace,  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 214. [MEDIUM] methodology — test_gradcheck.py:42

**File:** `/root/userdata/workspace/cage-attention/tests/test_gradcheck.py`  
**Line:** 42  
**Description:** softmax without explicit dim parameter: """``softmax(q k^T / sqrt(dk) + causal)`` in plain math."""  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 215. [MEDIUM] methodology — test_gradcheck.py:46

**File:** `/root/userdata/workspace/cage-attention/tests/test_gradcheck.py`  
**Line:** 46  
**Description:** softmax without explicit dim parameter: return torch.softmax(  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 216. [MEDIUM] methodology — test_gradcheck.py:107

**File:** `/root/userdata/workspace/cage-attention/tests/test_gradcheck.py`  
**Line:** 107  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 217. [MEDIUM] methodology — test_gradcheck.py:131

**File:** `/root/userdata/workspace/cage-attention/tests/test_gradcheck.py`  
**Line:** 131  
**Description:** softmax without explicit dim parameter: p = torch.softmax(torch.randn(2, 2, 5, dtype=torch.float64,  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 218. [MEDIUM] methodology — test_gradcheck.py:140

**File:** `/root/userdata/workspace/cage-attention/tests/test_gradcheck.py`  
**Line:** 140  
**Description:** softmax without explicit dim parameter: class SoftmaxInPlaceGradcheckTest(unittest.TestCase):  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 219. [MEDIUM] methodology — test_gradcheck.py:140

**File:** `/root/userdata/workspace/cage-attention/tests/test_gradcheck.py`  
**Line:** 140  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 220. [MEDIUM] methodology — test_gradcheck.py:149

**File:** `/root/userdata/workspace/cage-attention/tests/test_gradcheck.py`  
**Line:** 149  
**Description:** softmax without explicit dim parameter: lambda t: _SoftmaxInPlace.apply(t.clone()), (x,),  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 221. [MEDIUM] methodology — test_gradcheck.py:155

**File:** `/root/userdata/workspace/cage-attention/tests/test_gradcheck.py`  
**Line:** 155  
**Description:** softmax without explicit dim parameter: out = _SoftmaxInPlace.apply(x.clone())  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 222. [MEDIUM] methodology — test_gradcheck.py:160

**File:** `/root/userdata/workspace/cage-attention/tests/test_gradcheck.py`  
**Line:** 160  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 223. [MEDIUM] methodology — test_gradcheck.py:232

**File:** `/root/userdata/workspace/cage-attention/tests/test_gradcheck.py`  
**Line:** 232  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 224. [MEDIUM] methodology — test_gradcheck.py:281

**File:** `/root/userdata/workspace/cage-attention/tests/test_gradcheck.py`  
**Line:** 281  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 225. [MEDIUM] methodology — test_gradcheck.py:353

**File:** `/root/userdata/workspace/cage-attention/tests/test_gradcheck.py`  
**Line:** 353  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 226. [MEDIUM] methodology — test_length_sweep_contract.py:24

**File:** `/root/userdata/workspace/cage-attention/tests/test_length_sweep_contract.py`  
**Line:** 24  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 227. [MEDIUM] methodology — test_length_sweep_contract.py:45

**File:** `/root/userdata/workspace/cage-attention/tests/test_length_sweep_contract.py`  
**Line:** 45  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 228. [MEDIUM] methodology — test_length_sweep_contract.py:154

**File:** `/root/userdata/workspace/cage-attention/tests/test_length_sweep_contract.py`  
**Line:** 154  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 229. [MEDIUM] methodology — test_length_sweep_contract.py:206

**File:** `/root/userdata/workspace/cage-attention/tests/test_length_sweep_contract.py`  
**Line:** 206  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 230. [MEDIUM] methodology — test_length_sweep_contract.py:255

**File:** `/root/userdata/workspace/cage-attention/tests/test_length_sweep_contract.py`  
**Line:** 255  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 231. [MEDIUM] methodology — test_linked_length.py:11

**File:** `/root/userdata/workspace/cage-attention/tests/test_linked_length.py`  
**Line:** 11  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 232. [MEDIUM] methodology — test_linked_length.py:48

**File:** `/root/userdata/workspace/cage-attention/tests/test_linked_length.py`  
**Line:** 48  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 233. [MEDIUM] methodology — test_linked_length.py:150

**File:** `/root/userdata/workspace/cage-attention/tests/test_linked_length.py`  
**Line:** 150  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 234. [MEDIUM] methodology — test_linked_length.py:296

**File:** `/root/userdata/workspace/cage-attention/tests/test_linked_length.py`  
**Line:** 296  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 235. [MEDIUM] methodology — test_methodology_controls.py:23

**File:** `/root/userdata/workspace/cage-attention/tests/test_methodology_controls.py`  
**Line:** 23  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 236. [MEDIUM] methodology — test_methodology_controls.py:49

**File:** `/root/userdata/workspace/cage-attention/tests/test_methodology_controls.py`  
**Line:** 49  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 237. [MEDIUM] methodology — test_methodology_controls.py:107

**File:** `/root/userdata/workspace/cage-attention/tests/test_methodology_controls.py`  
**Line:** 107  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 238. [MEDIUM] methodology — test_methodology_controls.py:179

**File:** `/root/userdata/workspace/cage-attention/tests/test_methodology_controls.py`  
**Line:** 179  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 239. [MEDIUM] methodology — test_methodology_controls.py:220

**File:** `/root/userdata/workspace/cage-attention/tests/test_methodology_controls.py`  
**Line:** 220  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 240. [MEDIUM] methodology — test_methodology_controls.py:280

**File:** `/root/userdata/workspace/cage-attention/tests/test_methodology_controls.py`  
**Line:** 280  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 241. [MEDIUM] methodology — test_methodology_controls.py:371

**File:** `/root/userdata/workspace/cage-attention/tests/test_methodology_controls.py`  
**Line:** 371  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 242. [MEDIUM] methodology — test_methodology_controls.py:396

**File:** `/root/userdata/workspace/cage-attention/tests/test_methodology_controls.py`  
**Line:** 396  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 243. [MEDIUM] methodology — test_methodology_controls.py:419

**File:** `/root/userdata/workspace/cage-attention/tests/test_methodology_controls.py`  
**Line:** 419  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 244. [MEDIUM] methodology — test_methodology_controls.py:584

**File:** `/root/userdata/workspace/cage-attention/tests/test_methodology_controls.py`  
**Line:** 584  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 245. [MEDIUM] methodology — test_minimum_effect.py:280

**File:** `/root/userdata/workspace/cage-attention/tests/test_minimum_effect.py`  
**Line:** 280  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 246. [MEDIUM] methodology — test_model_paths.py:12

**File:** `/root/userdata/workspace/cage-attention/tests/test_model_paths.py`  
**Line:** 12  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 247. [MEDIUM] methodology — test_model_paths.py:13

**File:** `/root/userdata/workspace/cage-attention/tests/test_model_paths.py`  
**Line:** 13  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 248. [MEDIUM] methodology — test_model_paths.py:21

**File:** `/root/userdata/workspace/cage-attention/tests/test_model_paths.py`  
**Line:** 21  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 249. [MEDIUM] methodology — test_model_paths.py:46

**File:** `/root/userdata/workspace/cage-attention/tests/test_model_paths.py`  
**Line:** 46  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 250. [MEDIUM] methodology — test_model_paths.py:74

**File:** `/root/userdata/workspace/cage-attention/tests/test_model_paths.py`  
**Line:** 74  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 251. [MEDIUM] methodology — test_model_paths.py:77

**File:** `/root/userdata/workspace/cage-attention/tests/test_model_paths.py`  
**Line:** 77  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 252. [MEDIUM] methodology — test_model_paths.py:97

**File:** `/root/userdata/workspace/cage-attention/tests/test_model_paths.py`  
**Line:** 97  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 253. [MEDIUM] methodology — test_multiplicity_models.py:18

**File:** `/root/userdata/workspace/cage-attention/tests/test_multiplicity_models.py`  
**Line:** 18  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 254. [MEDIUM] methodology — test_multiplicity_models.py:30

**File:** `/root/userdata/workspace/cage-attention/tests/test_multiplicity_models.py`  
**Line:** 30  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 255. [MEDIUM] methodology — test_multiplicity_models.py:80

**File:** `/root/userdata/workspace/cage-attention/tests/test_multiplicity_models.py`  
**Line:** 80  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 256. [MEDIUM] methodology — test_multiplicity_models.py:137

**File:** `/root/userdata/workspace/cage-attention/tests/test_multiplicity_models.py`  
**Line:** 137  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 257. [MEDIUM] methodology — test_position_conflation_ablation.py:32

**File:** `/root/userdata/workspace/cage-attention/tests/test_position_conflation_ablation.py`  
**Line:** 32  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 258. [MEDIUM] methodology — test_position_conflation_ablation.py:72

**File:** `/root/userdata/workspace/cage-attention/tests/test_position_conflation_ablation.py`  
**Line:** 72  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 259. [MEDIUM] methodology — test_position_conflation_ablation.py:149

**File:** `/root/userdata/workspace/cage-attention/tests/test_position_conflation_ablation.py`  
**Line:** 149  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 260. [MEDIUM] methodology — test_position_conflation_ablation.py:221

**File:** `/root/userdata/workspace/cage-attention/tests/test_position_conflation_ablation.py`  
**Line:** 221  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 261. [MEDIUM] methodology — test_position_conflation_ablation.py:273

**File:** `/root/userdata/workspace/cage-attention/tests/test_position_conflation_ablation.py`  
**Line:** 273  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 262. [MEDIUM] methodology — test_position_conflation_ablation.py:302

**File:** `/root/userdata/workspace/cage-attention/tests/test_position_conflation_ablation.py`  
**Line:** 302  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 263. [MEDIUM] methodology — test_provenance_audit.py:16

**File:** `/root/userdata/workspace/cage-attention/tests/test_provenance_audit.py`  
**Line:** 16  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 264. [MEDIUM] methodology — test_provenance_audit.py:35

**File:** `/root/userdata/workspace/cage-attention/tests/test_provenance_audit.py`  
**Line:** 35  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 265. [MEDIUM] methodology — test_provenance_audit.py:240

**File:** `/root/userdata/workspace/cage-attention/tests/test_provenance_audit.py`  
**Line:** 240  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 266. [MEDIUM] methodology — test_replay_manifest.py:18

**File:** `/root/userdata/workspace/cage-attention/tests/test_replay_manifest.py`  
**Line:** 18  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 267. [MEDIUM] methodology — test_replay_manifest.py:19

**File:** `/root/userdata/workspace/cage-attention/tests/test_replay_manifest.py`  
**Line:** 19  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 268. [MEDIUM] methodology — test_replay_manifest.py:38

**File:** `/root/userdata/workspace/cage-attention/tests/test_replay_manifest.py`  
**Line:** 38  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 269. [MEDIUM] methodology — test_replay_manifest.py:66

**File:** `/root/userdata/workspace/cage-attention/tests/test_replay_manifest.py`  
**Line:** 66  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 270. [MEDIUM] methodology — test_replay_manifest.py:184

**File:** `/root/userdata/workspace/cage-attention/tests/test_replay_manifest.py`  
**Line:** 184  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 271. [MEDIUM] methodology — test_replay_manifest.py:307

**File:** `/root/userdata/workspace/cage-attention/tests/test_replay_manifest.py`  
**Line:** 307  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 272. [MEDIUM] methodology — test_replay_manifest.py:489

**File:** `/root/userdata/workspace/cage-attention/tests/test_replay_manifest.py`  
**Line:** 489  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 273. [MEDIUM] methodology — test_replay_manifest.py:579

**File:** `/root/userdata/workspace/cage-attention/tests/test_replay_manifest.py`  
**Line:** 579  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 274. [MEDIUM] methodology — test_replication_synthesis.py:24

**File:** `/root/userdata/workspace/cage-attention/tests/test_replication_synthesis.py`  
**Line:** 24  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 275. [MEDIUM] methodology — test_replication_synthesis.py:385

**File:** `/root/userdata/workspace/cage-attention/tests/test_replication_synthesis.py`  
**Line:** 385  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 276. [MEDIUM] methodology — test_reproducibility.py:7

**File:** `/root/userdata/workspace/cage-attention/tests/test_reproducibility.py`  
**Line:** 7  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 277. [MEDIUM] methodology — test_reproducibility.py:15

**File:** `/root/userdata/workspace/cage-attention/tests/test_reproducibility.py`  
**Line:** 15  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 278. [MEDIUM] methodology — test_reproducibility.py:49

**File:** `/root/userdata/workspace/cage-attention/tests/test_reproducibility.py`  
**Line:** 49  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 279. [MEDIUM] methodology — test_reproducibility.py:73

**File:** `/root/userdata/workspace/cage-attention/tests/test_reproducibility.py`  
**Line:** 73  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 280. [MEDIUM] methodology — test_reproducibility_contract.py:16

**File:** `/root/userdata/workspace/cage-attention/tests/test_reproducibility_contract.py`  
**Line:** 16  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 281. [MEDIUM] methodology — test_reproducibility_contract.py:17

**File:** `/root/userdata/workspace/cage-attention/tests/test_reproducibility_contract.py`  
**Line:** 17  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 282. [MEDIUM] methodology — test_reproducibility_contract.py:23

**File:** `/root/userdata/workspace/cage-attention/tests/test_reproducibility_contract.py`  
**Line:** 23  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 283. [MEDIUM] methodology — test_reproducibility_contract.py:59

**File:** `/root/userdata/workspace/cage-attention/tests/test_reproducibility_contract.py`  
**Line:** 59  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 284. [MEDIUM] methodology — test_reproducibility_contract.py:131

**File:** `/root/userdata/workspace/cage-attention/tests/test_reproducibility_contract.py`  
**Line:** 131  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 285. [MEDIUM] methodology — test_reproducibility_contract.py:210

**File:** `/root/userdata/workspace/cage-attention/tests/test_reproducibility_contract.py`  
**Line:** 210  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 286. [MEDIUM] methodology — test_reproducibility_contract.py:270

**File:** `/root/userdata/workspace/cage-attention/tests/test_reproducibility_contract.py`  
**Line:** 270  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 287. [MEDIUM] methodology — test_results_analysis_synthesis.py:11

**File:** `/root/userdata/workspace/cage-attention/tests/test_results_analysis_synthesis.py`  
**Line:** 11  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 288. [MEDIUM] methodology — test_results_analysis_synthesis.py:50

**File:** `/root/userdata/workspace/cage-attention/tests/test_results_analysis_synthesis.py`  
**Line:** 50  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 289. [MEDIUM] methodology — test_results_analysis_synthesis.py:91

**File:** `/root/userdata/workspace/cage-attention/tests/test_results_analysis_synthesis.py`  
**Line:** 91  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 290. [MEDIUM] methodology — test_results_analysis_synthesis.py:166

**File:** `/root/userdata/workspace/cage-attention/tests/test_results_analysis_synthesis.py`  
**Line:** 166  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 291. [MEDIUM] methodology — test_results_analysis_synthesis.py:245

**File:** `/root/userdata/workspace/cage-attention/tests/test_results_analysis_synthesis.py`  
**Line:** 245  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 292. [MEDIUM] methodology — test_results_analysis_synthesis.py:369

**File:** `/root/userdata/workspace/cage-attention/tests/test_results_analysis_synthesis.py`  
**Line:** 369  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 293. [MEDIUM] methodology — test_results_lock.py:10

**File:** `/root/userdata/workspace/cage-attention/tests/test_results_lock.py`  
**Line:** 10  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 294. [MEDIUM] methodology — test_results_lock.py:11

**File:** `/root/userdata/workspace/cage-attention/tests/test_results_lock.py`  
**Line:** 11  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 295. [MEDIUM] methodology — test_results_lock.py:30

**File:** `/root/userdata/workspace/cage-attention/tests/test_results_lock.py`  
**Line:** 30  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 296. [MEDIUM] methodology — test_results_lock.py:115

**File:** `/root/userdata/workspace/cage-attention/tests/test_results_lock.py`  
**Line:** 115  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 297. [MEDIUM] methodology — test_run_audit.py:16

**File:** `/root/userdata/workspace/cage-attention/tests/test_run_audit.py`  
**Line:** 16  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 298. [MEDIUM] methodology — test_run_audit.py:34

**File:** `/root/userdata/workspace/cage-attention/tests/test_run_audit.py`  
**Line:** 34  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 299. [MEDIUM] methodology — test_run_audit.py:311

**File:** `/root/userdata/workspace/cage-attention/tests/test_run_audit.py`  
**Line:** 311  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 300. [MEDIUM] methodology — test_runner_scripts.py:28

**File:** `/root/userdata/workspace/cage-attention/tests/test_runner_scripts.py`  
**Line:** 28  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 301. [MEDIUM] methodology — test_runner_scripts.py:29

**File:** `/root/userdata/workspace/cage-attention/tests/test_runner_scripts.py`  
**Line:** 29  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 302. [MEDIUM] methodology — test_runner_scripts.py:77

**File:** `/root/userdata/workspace/cage-attention/tests/test_runner_scripts.py`  
**Line:** 77  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 303. [MEDIUM] methodology — test_runner_scripts.py:112

**File:** `/root/userdata/workspace/cage-attention/tests/test_runner_scripts.py`  
**Line:** 112  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 304. [MEDIUM] methodology — test_runner_scripts.py:138

**File:** `/root/userdata/workspace/cage-attention/tests/test_runner_scripts.py`  
**Line:** 138  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 305. [MEDIUM] methodology — test_runner_scripts.py:224

**File:** `/root/userdata/workspace/cage-attention/tests/test_runner_scripts.py`  
**Line:** 224  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 306. [MEDIUM] methodology — test_runner_scripts.py:265

**File:** `/root/userdata/workspace/cage-attention/tests/test_runner_scripts.py`  
**Line:** 265  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 307. [MEDIUM] methodology — test_runner_scripts.py:288

**File:** `/root/userdata/workspace/cage-attention/tests/test_runner_scripts.py`  
**Line:** 288  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 308. [MEDIUM] methodology — test_runner_scripts.py:298

**File:** `/root/userdata/workspace/cage-attention/tests/test_runner_scripts.py`  
**Line:** 298  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 309. [MEDIUM] methodology — test_runner_scripts.py:324

**File:** `/root/userdata/workspace/cage-attention/tests/test_runner_scripts.py`  
**Line:** 324  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 310. [MEDIUM] methodology — test_runner_scripts.py:361

**File:** `/root/userdata/workspace/cage-attention/tests/test_runner_scripts.py`  
**Line:** 361  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 311. [MEDIUM] methodology — test_runner_scripts.py:405

**File:** `/root/userdata/workspace/cage-attention/tests/test_runner_scripts.py`  
**Line:** 405  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 312. [MEDIUM] methodology — test_runner_scripts.py:418

**File:** `/root/userdata/workspace/cage-attention/tests/test_runner_scripts.py`  
**Line:** 418  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 313. [MEDIUM] methodology — test_selfchecks.py:1

**File:** `/root/userdata/workspace/cage-attention/tests/test_selfchecks.py`  
**Line:** 1  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 314. [MEDIUM] methodology — test_selfchecks.py:8

**File:** `/root/userdata/workspace/cage-attention/tests/test_selfchecks.py`  
**Line:** 8  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 315. [MEDIUM] methodology — test_selfchecks.py:13

**File:** `/root/userdata/workspace/cage-attention/tests/test_selfchecks.py`  
**Line:** 13  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 316. [MEDIUM] methodology — test_selfchecks.py:64

**File:** `/root/userdata/workspace/cage-attention/tests/test_selfchecks.py`  
**Line:** 64  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 317. [MEDIUM] methodology — test_selfchecks.py:688

**File:** `/root/userdata/workspace/cage-attention/tests/test_selfchecks.py`  
**Line:** 688  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 318. [MEDIUM] methodology — test_selfchecks.py:691

**File:** `/root/userdata/workspace/cage-attention/tests/test_selfchecks.py`  
**Line:** 691  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 319. [MEDIUM] methodology — test_selfchecks.py:795

**File:** `/root/userdata/workspace/cage-attention/tests/test_selfchecks.py`  
**Line:** 795  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 320. [MEDIUM] methodology — test_selfchecks.py:816

**File:** `/root/userdata/workspace/cage-attention/tests/test_selfchecks.py`  
**Line:** 816  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 321. [MEDIUM] methodology — test_selfchecks.py:827

**File:** `/root/userdata/workspace/cage-attention/tests/test_selfchecks.py`  
**Line:** 827  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 322. [MEDIUM] methodology — test_selfchecks.py:906

**File:** `/root/userdata/workspace/cage-attention/tests/test_selfchecks.py`  
**Line:** 906  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 323. [MEDIUM] methodology — test_selfchecks.py:952

**File:** `/root/userdata/workspace/cage-attention/tests/test_selfchecks.py`  
**Line:** 952  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 324. [MEDIUM] methodology — test_selfchecks.py:972

**File:** `/root/userdata/workspace/cage-attention/tests/test_selfchecks.py`  
**Line:** 972  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 325. [MEDIUM] methodology — test_selfchecks.py:1108

**File:** `/root/userdata/workspace/cage-attention/tests/test_selfchecks.py`  
**Line:** 1108  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 326. [MEDIUM] methodology — test_selfchecks.py:1215

**File:** `/root/userdata/workspace/cage-attention/tests/test_selfchecks.py`  
**Line:** 1215  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 327. [MEDIUM] methodology — test_selfchecks.py:1257

**File:** `/root/userdata/workspace/cage-attention/tests/test_selfchecks.py`  
**Line:** 1257  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 328. [MEDIUM] methodology — test_selfchecks.py:1303

**File:** `/root/userdata/workspace/cage-attention/tests/test_selfchecks.py`  
**Line:** 1303  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 329. [MEDIUM] methodology — test_selfchecks.py:1404

**File:** `/root/userdata/workspace/cage-attention/tests/test_selfchecks.py`  
**Line:** 1404  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 330. [MEDIUM] methodology — test_selfchecks.py:1415

**File:** `/root/userdata/workspace/cage-attention/tests/test_selfchecks.py`  
**Line:** 1415  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 331. [MEDIUM] methodology — test_selfchecks.py:1529

**File:** `/root/userdata/workspace/cage-attention/tests/test_selfchecks.py`  
**Line:** 1529  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 332. [MEDIUM] methodology — test_selfchecks.py:1589

**File:** `/root/userdata/workspace/cage-attention/tests/test_selfchecks.py`  
**Line:** 1589  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 333. [MEDIUM] methodology — test_selfchecks.py:1733

**File:** `/root/userdata/workspace/cage-attention/tests/test_selfchecks.py`  
**Line:** 1733  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 334. [MEDIUM] methodology — test_selfchecks.py:1746

**File:** `/root/userdata/workspace/cage-attention/tests/test_selfchecks.py`  
**Line:** 1746  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 335. [MEDIUM] methodology — test_sign_flip.py:19

**File:** `/root/userdata/workspace/cage-attention/tests/test_sign_flip.py`  
**Line:** 19  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 336. [MEDIUM] methodology — test_sign_flip.py:32

**File:** `/root/userdata/workspace/cage-attention/tests/test_sign_flip.py`  
**Line:** 32  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 337. [MEDIUM] methodology — test_sign_flip.py:133

**File:** `/root/userdata/workspace/cage-attention/tests/test_sign_flip.py`  
**Line:** 133  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 338. [MEDIUM] methodology — test_sign_flip.py:171

**File:** `/root/userdata/workspace/cage-attention/tests/test_sign_flip.py`  
**Line:** 171  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 339. [MEDIUM] methodology — test_sign_flip.py:193

**File:** `/root/userdata/workspace/cage-attention/tests/test_sign_flip.py`  
**Line:** 193  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 340. [MEDIUM] methodology — test_sign_flip.py:217

**File:** `/root/userdata/workspace/cage-attention/tests/test_sign_flip.py`  
**Line:** 217  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 341. [MEDIUM] methodology — test_sign_flip.py:327

**File:** `/root/userdata/workspace/cage-attention/tests/test_sign_flip.py`  
**Line:** 327  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 342. [MEDIUM] methodology — test_single_factor_contract.py:25

**File:** `/root/userdata/workspace/cage-attention/tests/test_single_factor_contract.py`  
**Line:** 25  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 343. [MEDIUM] methodology — test_single_factor_contract.py:41

**File:** `/root/userdata/workspace/cage-attention/tests/test_single_factor_contract.py`  
**Line:** 41  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 344. [MEDIUM] methodology — test_single_factor_contract.py:116

**File:** `/root/userdata/workspace/cage-attention/tests/test_single_factor_contract.py`  
**Line:** 116  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 345. [MEDIUM] methodology — test_single_factor_contract.py:281

**File:** `/root/userdata/workspace/cage-attention/tests/test_single_factor_contract.py`  
**Line:** 281  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 346. [MEDIUM] methodology — test_single_factor_design.py:33

**File:** `/root/userdata/workspace/cage-attention/tests/test_single_factor_design.py`  
**Line:** 33  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 347. [MEDIUM] methodology — test_single_factor_design.py:63

**File:** `/root/userdata/workspace/cage-attention/tests/test_single_factor_design.py`  
**Line:** 63  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 348. [MEDIUM] methodology — test_single_factor_design.py:160

**File:** `/root/userdata/workspace/cage-attention/tests/test_single_factor_design.py`  
**Line:** 160  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 349. [MEDIUM] methodology — test_single_factor_design.py:222

**File:** `/root/userdata/workspace/cage-attention/tests/test_single_factor_design.py`  
**Line:** 222  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 350. [MEDIUM] methodology — test_single_factor_design.py:259

**File:** `/root/userdata/workspace/cage-attention/tests/test_single_factor_design.py`  
**Line:** 259  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 351. [MEDIUM] methodology — test_single_factor_design.py:314

**File:** `/root/userdata/workspace/cage-attention/tests/test_single_factor_design.py`  
**Line:** 314  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 352. [MEDIUM] methodology — test_source_check.py:17

**File:** `/root/userdata/workspace/cage-attention/tests/test_source_check.py`  
**Line:** 17  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 353. [MEDIUM] methodology — test_source_check.py:36

**File:** `/root/userdata/workspace/cage-attention/tests/test_source_check.py`  
**Line:** 36  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 354. [MEDIUM] methodology — test_source_check.py:248

**File:** `/root/userdata/workspace/cage-attention/tests/test_source_check.py`  
**Line:** 248  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 355. [MEDIUM] methodology — test_stream_folds.py:13

**File:** `/root/userdata/workspace/cage-attention/tests/test_stream_folds.py`  
**Line:** 13  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 356. [MEDIUM] methodology — test_stream_folds.py:48

**File:** `/root/userdata/workspace/cage-attention/tests/test_stream_folds.py`  
**Line:** 48  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 357. [MEDIUM] methodology — test_stream_folds.py:288

**File:** `/root/userdata/workspace/cage-attention/tests/test_stream_folds.py`  
**Line:** 288  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 358. [MEDIUM] methodology — test_stream_folds.py:308

**File:** `/root/userdata/workspace/cage-attention/tests/test_stream_folds.py`  
**Line:** 308  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 359. [MEDIUM] methodology — test_stream_folds.py:328

**File:** `/root/userdata/workspace/cage-attention/tests/test_stream_folds.py`  
**Line:** 328  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 360. [MEDIUM] methodology — test_stream_folds.py:596

**File:** `/root/userdata/workspace/cage-attention/tests/test_stream_folds.py`  
**Line:** 596  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 361. [MEDIUM] methodology — test_study_design.py:28

**File:** `/root/userdata/workspace/cage-attention/tests/test_study_design.py`  
**Line:** 28  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 362. [MEDIUM] methodology — test_study_design.py:29

**File:** `/root/userdata/workspace/cage-attention/tests/test_study_design.py`  
**Line:** 29  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 363. [MEDIUM] methodology — test_study_design.py:115

**File:** `/root/userdata/workspace/cage-attention/tests/test_study_design.py`  
**Line:** 115  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 364. [MEDIUM] methodology — test_study_design.py:190

**File:** `/root/userdata/workspace/cage-attention/tests/test_study_design.py`  
**Line:** 190  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 365. [MEDIUM] methodology — test_study_design.py:277

**File:** `/root/userdata/workspace/cage-attention/tests/test_study_design.py`  
**Line:** 277  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 366. [MEDIUM] methodology — test_study_design.py:395

**File:** `/root/userdata/workspace/cage-attention/tests/test_study_design.py`  
**Line:** 395  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 367. [MEDIUM] methodology — test_study_design.py:452

**File:** `/root/userdata/workspace/cage-attention/tests/test_study_design.py`  
**Line:** 452  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 368. [MEDIUM] methodology — test_study_design.py:627

**File:** `/root/userdata/workspace/cage-attention/tests/test_study_design.py`  
**Line:** 627  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 369. [MEDIUM] methodology — test_study_design.py:662

**File:** `/root/userdata/workspace/cage-attention/tests/test_study_design.py`  
**Line:** 662  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 370. [MEDIUM] methodology — _study_design.py:256

**File:** `/root/userdata/workspace/cage-attention/cage/experiments/_study_design.py`  
**Line:** 256  
**Description:** softmax without explicit dim parameter: 3x for forward plus backward.  It excludes softmax, normalisation,  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 371. [MEDIUM] methodology — _study_design.py:407

**File:** `/root/userdata/workspace/cage-attention/cage/experiments/_study_design.py`  
**Line:** 407  
**Description:** softmax without explicit dim parameter: "plus backward; softmax, normalisation, activation "  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 372. [MEDIUM] methodology — _training.py:684

**File:** `/root/userdata/workspace/cage-attention/cage/experiments/_training.py`  
**Line:** 684  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 373. [MEDIUM] methodology — _training.py:692

**File:** `/root/userdata/workspace/cage-attention/cage/experiments/_training.py`  
**Line:** 692  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 374. [MEDIUM] methodology — _training.py:833

**File:** `/root/userdata/workspace/cage-attention/cage/experiments/_training.py`  
**Line:** 833  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 375. [MEDIUM] methodology — _training.py:938

**File:** `/root/userdata/workspace/cage-attention/cage/experiments/_training.py`  
**Line:** 938  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 376. [MEDIUM] numerical — _data_audit.py:698

**File:** `/root/userdata/workspace/cage-attention/cage/_data_audit.py`  
**Line:** 698  
**Description:** Potential division by zero without protection: return counts / counts.sum().clamp_min(1.0)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 377. [MEDIUM] numerical — _data_audit.py:1397

**File:** `/root/userdata/workspace/cage-attention/cage/_data_audit.py`  
**Line:** 1397  
**Description:** Potential division by zero without protection: "p_value": (1.0 + exceed) / (n_sim + 1.0),  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 378. [MEDIUM] numerical — _metrics_inference.py:361

**File:** `/root/userdata/workspace/cage-attention/cage/_metrics_inference.py`  
**Line:** 361  
**Description:** Potential division by zero without protection: return min(1.0, (p * n_boot + 1.0) / (n_boot + 1.0))  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 379. [MEDIUM] numerical — _metrics_inference.py:565

**File:** `/root/userdata/workspace/cage-attention/cage/_metrics_inference.py`  
**Line:** 565  
**Description:** Potential division by zero without protection: x = 1.0 / (1.0 + ratio)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 380. [MEDIUM] numerical — _metrics_ranking.py:301

**File:** `/root/userdata/workspace/cage-attention/cage/_metrics_ranking.py`  
**Line:** 301  
**Description:** Potential division by zero without protection: precision = tp_end / (ends + 1).to(torch.float64)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 381. [MEDIUM] numerical — _metrics_ranking.py:930

**File:** `/root/userdata/workspace/cage-attention/cage/_metrics_ranking.py`  
**Line:** 930  
**Description:** Potential division by zero without protection: precision = torch.where(has_pred, tp / (tp + fp).clamp_min(1.0),  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 382. [MEDIUM] numerical — _metrics_ranking.py:933

**File:** `/root/userdata/workspace/cage-attention/cage/_metrics_ranking.py`  
**Line:** 933  
**Description:** Potential division by zero without protection: recall = torch.where(has_support, tp / (tp + fn).clamp_min(1.0),  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 383. [MEDIUM] numerical — _metrics_ranking.py:958

**File:** `/root/userdata/workspace/cage-attention/cage/_metrics_ranking.py`  
**Line:** 958  
**Description:** Potential division by zero without protection: f1_micro = float(2 * tp_t / (2 * tp_t + fp_t + fn_t).clamp_min(1.0))  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 384. [MEDIUM] numerical — _metrics_ranking.py:245

**File:** `/root/userdata/workspace/cage-attention/cage/_metrics_ranking.py`  
**Line:** 245  
**Description:** Potential division by zero without protection: ranks_sorted = (sums / counts.clamp_min(1.0))[group] + 1.0  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 385. [MEDIUM] numerical — _metrics_robustness.py:793

**File:** `/root/userdata/workspace/cage-attention/cage/_metrics_robustness.py`  
**Line:** 793  
**Description:** Potential division by zero without protection: floor = 1.0 / (n_random_int + 1.0)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 386. [MEDIUM] numerical — _metrics_robustness.py:724

**File:** `/root/userdata/workspace/cage-attention/cage/_metrics_robustness.py`  
**Line:** 724  
**Description:** Potential division by zero without protection: min_values = {key: 1.0 / (n_random_int + 1.0) for key in counts}  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 387. [MEDIUM] numerical — baselines.py:627

**File:** `/root/userdata/workspace/cage-attention/cage/baselines.py`  
**Line:** 627  
**Description:** Potential division by zero without protection: p_above = min(1.0, (p_above * n_boot + 1.0) / (n_boot + 1.0))  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 388. [MEDIUM] numerical — _design.py:867

**File:** `/root/userdata/workspace/cage-attention/cage/experiments/_design.py`  
**Line:** 867  
**Description:** Potential division by zero without protection: "p_two_sided": (two_sided + 1.0) / (valid + 1.0),  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 389. [MEDIUM] numerical — _design.py:868

**File:** `/root/userdata/workspace/cage-attention/cage/experiments/_design.py`  
**Line:** 868  
**Description:** Potential division by zero without protection: "p_greater": (greater + 1.0) / (valid + 1.0),  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 390. [MEDIUM] numerical — _design.py:869

**File:** `/root/userdata/workspace/cage-attention/cage/experiments/_design.py`  
**Line:** 869  
**Description:** Potential division by zero without protection: "p_less": (less + 1.0) / (valid + 1.0),  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 391. [MEDIUM] security — ci_gate.py:157

**File:** `/root/userdata/workspace/cage-attention/ci_gate.py`  
**Line:** 157  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 392. [MEDIUM] security — _fragments.py:42

**File:** `/root/userdata/workspace/cage-attention/cage/_fragments.py`  
**Line:** 42  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 393. [MEDIUM] security — _train_eval.py:284

**File:** `/root/userdata/workspace/cage-attention/cage/_train_eval.py`  
**Line:** 284  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 394. [MEDIUM] security — _train_loop.py:132

**File:** `/root/userdata/workspace/cage-attention/cage/_train_loop.py`  
**Line:** 132  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 395. [MEDIUM] security — _train_loop.py:710

**File:** `/root/userdata/workspace/cage-attention/cage/_train_loop.py`  
**Line:** 710  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 396. [MEDIUM] security — _train_recipe.py:612

**File:** `/root/userdata/workspace/cage-attention/cage/_train_recipe.py`  
**Line:** 612  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 397. [MEDIUM] security — _train_recipe.py:659

**File:** `/root/userdata/workspace/cage-attention/cage/_train_recipe.py`  
**Line:** 659  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 398. [MEDIUM] security — _train_recipe.py:910

**File:** `/root/userdata/workspace/cage-attention/cage/_train_recipe.py`  
**Line:** 910  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 399. [MEDIUM] security — _train_recipe.py:1099

**File:** `/root/userdata/workspace/cage-attention/cage/_train_recipe.py`  
**Line:** 1099  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 400. [MEDIUM] security — baselines.py:280

**File:** `/root/userdata/workspace/cage-attention/cage/baselines.py`  
**Line:** 280  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 401. [MEDIUM] security — efficiency.py:146

**File:** `/root/userdata/workspace/cage-attention/cage/efficiency.py`  
**Line:** 146  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 402. [MEDIUM] security — train.py:567

**File:** `/root/userdata/workspace/cage-attention/cage/train.py`  
**Line:** 567  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 403. [MEDIUM] security — test_gradcheck.py:290

**File:** `/root/userdata/workspace/cage-attention/tests/test_gradcheck.py`  
**Line:** 290  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 404. [MEDIUM] security — test_gradcheck.py:318

**File:** `/root/userdata/workspace/cage-attention/tests/test_gradcheck.py`  
**Line:** 318  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 405. [MEDIUM] security — test_position_conflation_ablation.py:157

**File:** `/root/userdata/workspace/cage-attention/tests/test_position_conflation_ablation.py`  
**Line:** 157  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 406. [MEDIUM] security — test_position_conflation_ablation.py:158

**File:** `/root/userdata/workspace/cage-attention/tests/test_position_conflation_ablation.py`  
**Line:** 158  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  
