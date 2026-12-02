# Code Review Report - cage-attention

**Time:** 2026-12-02 20:11 CST
**Reviewer:** AST-based deep analysis (false-positive filtered)

## Summary

| Category | Count |
|---|---|
| Real bugs / numerical issues | 147 |
| Methodology concerns | 0 |
| Code quality (low) | 0 |
| **Total actionable** | **147** |

## Bugs Found

### 1. 🟡 [MEDIUM] python-bug

**File:** `cage/_data_selfcheck.py:129`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 2. 🔴 [HIGH] security

**File:** `cage/_fragments.py:42`

**Issue:** Use of exec() - potential code injection risk

**Suggested fix:** Replace with safe alternatives (ast.literal_eval for data, or explicit dispatch)

---

### 3. 🟡 [MEDIUM] potential-bug

**File:** `cage/_train_loop.py:255`

**Issue:** softmax() called without explicit dim argument

**Suggested fix:** Add dim parameter: softmax(x, dim=-1)

---

### 4. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:225`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 5. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:227`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 6. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:295`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 7. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:313`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 8. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:314`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 9. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:323`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 10. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:324`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 11. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:331`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 12. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:333`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 13. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:336`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 14. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:337`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 15. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:338`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 16. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:339`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 17. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:370`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 18. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:375`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 19. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:381`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 20. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:384`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 21. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:415`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 22. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:419`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 23. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:422`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 24. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:445`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 25. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:450`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 26. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:452`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 27. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:280`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 28. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:290`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 29. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:320`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 30. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:320`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 31. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:352`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 32. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:353`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 33. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:361`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 34. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:365`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 35. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:372`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 36. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:379`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 37. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:398`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 38. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:406`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 39. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:411`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 40. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:424`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 41. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:425`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 42. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:427`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 43. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:428`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 44. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:430`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 45. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:432`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 46. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:435`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 47. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:438`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 48. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:466`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 49. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:471`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 50. 🟡 [MEDIUM] python-bug

**File:** `cage/metrics.py:792`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 51. 🟡 [MEDIUM] potential-bug

**File:** `cage/model.py:478`

**Issue:** Division by .size/.numel - could be zero for empty tensor

**Suggested fix:** Guard with max(val, 1) or explicit check

---

### 52. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_analysis_plan.py:1091`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 53. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_analysis_plan.py:789`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 54. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_analysis_plan.py:939`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 55. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_artifacts.py:908`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 56. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_artifacts.py:943`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 57. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_artifacts.py:917`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 58. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_artifacts.py:923`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 59. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_baselines.py:72`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 60. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_baselines.py:617`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 61. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_baselines.py:615`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 62. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_contrastlog.py:475`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 63. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_contrastlog.py:477`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 64. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_contrastlog_finalize.py:45`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 65. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_contrastlog_finalize.py:241`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 66. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_contrastlog_finalize.py:95`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 67. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_contrastlog_finalize.py:99`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 68. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_contrastlog_finalize.py:183`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 69. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_contrastlog_finalize.py:205`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 70. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_contrastlog_finalize.py:206`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 71. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_contrastlog_finalize.py:306`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 72. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_contrastlog_finalize.py:596`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 73. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_contrastlog_finalize.py:635`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 74. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_contrastlog_finalize.py:663`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 75. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_contrastlog_finalize.py:956`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 76. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_contrastlog_finalize.py:44`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 77. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_contrastlog_finalize.py:109`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 78. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_contrastlog_finalize.py:315`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 79. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_contrastlog_finalize.py:362`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 80. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_contrastlog_finalize.py:404`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 81. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_contrastlog_finalize.py:502`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 82. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_contrastlog_finalize.py:517`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 83. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_contrastlog_finalize.py:546`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 84. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_contrastlog_finalize.py:553`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 85. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_contrastlog_finalize.py:581`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 86. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_contrastlog_finalize.py:981`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 87. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_contrastlog_finalize.py:1039`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 88. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_contrastlog_finalize.py:234`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 89. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_contrastlog_finalize.py:1312`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 90. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_contrastlog_finalize.py:237`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 91. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_design.py:894`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 92. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_design.py:886`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 93. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_design.py:908`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 94. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_design.py:966`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 95. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_design.py:899`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 96. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_design.py:900`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 97. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_design.py:910`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 98. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_e1.py:470`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 99. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_e1.py:472`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 100. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_e1.py:468`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 101. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_e1_runner.py:741`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 102. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_e1_runner.py:769`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 103. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_e2.py:233`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 104. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_e2.py:234`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 105. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_e3_cli.py:577`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 106. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_e3_cli.py:1386`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 107. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_e3_cli.py:1403`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 108. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_environment.py:1558`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 109. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_environment.py:1600`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 110. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_gates.py:202`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 111. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_gates.py:212`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 112. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_gates.py:52`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 113. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_gates.py:75`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 114. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_gates.py:79`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 115. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_gates.py:83`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 116. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_gates.py:85`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 117. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_gates.py:45`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 118. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_gates.py:221`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 119. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_gates.py:205`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 120. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_gates.py:63`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 121. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_planning.py:1208`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 122. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_planning.py:1211`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 123. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_planning.py:1214`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 124. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_planning.py:1222`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 125. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_planning.py:1093`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 126. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_planning.py:1134`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 127. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_study_design.py:492`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 128. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_synthesis.py:529`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 129. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_synthesis.py:597`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 130. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_synthesis.py:950`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 131. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_synthesis.py:1523`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 132. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_synthesis.py:522`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 133. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_synthesis.py:1070`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 134. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_synthesis.py:1071`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 135. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_synthesis.py:1105`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 136. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_synthesis.py:1118`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 137. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_synthesis.py:525`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 138. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_synthesis.py:1115`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 139. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_synthesis.py:867`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 140. 🟡 [MEDIUM] python-bug

**File:** `cage/experiments/_training.py:924`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 141. 🟡 [MEDIUM] python-bug

**File:** `run_experiment.py:73`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 142. 🟡 [MEDIUM] python-bug

**File:** `run_experiment.py:96`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 143. 🟡 [MEDIUM] python-bug

**File:** `run_experiment.py:100`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 144. 🟡 [MEDIUM] python-bug

**File:** `run_experiment.py:102`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 145. 🟡 [MEDIUM] python-bug

**File:** `run_experiment.py:104`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 146. 🟡 [MEDIUM] python-bug

**File:** `run_experiment.py:68`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 147. 🟡 [MEDIUM] python-bug

**File:** `run_experiment.py:83`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

