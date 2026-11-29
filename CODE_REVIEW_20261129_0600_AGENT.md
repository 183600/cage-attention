# Code Review 2026-11-29 06:00 — Automated Agent Review

## Summary

Found and fixed **5 instances** of a critical bug where `model.train()` was called
immediately after `model.eval()`, causing evaluation to run in training mode with
dropout active. This produced incorrect accuracy metrics and mechanism diagnostics
during evaluation.

## Critical Bug Fixed: model.eval() undone by model.train()

### Affected Files
1. `cage/_train_eval.py` (line 284) — `eval_association_codes` function
2. `cage/_train_loop.py` (line 132) — `eval_mechanism_diagnostics` function  
3. `cage/_train_loop.py` (line 710) — `eval_length_generalization` function
4. `cage/_train_recipe.py` (line 658) — attention stats validation block
5. `cage/_train_recipe.py` (line 1098) — `validate_clean` function
6. `cage/baselines.py` (line 280) — `train_baseline` return path

### Root Cause
The same pattern as the previously-fixed `cage/train.py` (commit e84813c): 
`model.eval()` sets all submodules to evaluation mode, but the immediately
following `model.train()` reverts them back to training mode. The evaluation
then runs with dropout enabled, producing incorrect metrics.

### Fix
Removed the erroneous `model.train()` call after `model.eval()` in all 6 locations.
The existing `training_states` dict saved before eval, and the `finally` block
that restores original module states, correctly handle the train/eval transition.

### Impact
- `eval_association_codes`: Association strength metrics were computed with dropout,
  inflating variance and potentially masking real effects.
- `eval_mechanism_diagnostics`: Gate/entropy/maxprob statistics collected during
  training-mode evaluation were corrupted by stochastic dropout zeroing.
- `eval_length_generalization`: Length-linked accuracy measurements were unreliable.
- `validate_clean`: Validation gating decisions were based on noisy metrics.
- `train_baseline`: The returned "trained" model was left in eval mode correctly
  before, but the training loop itself ran evaluations in wrong mode.

## No Other Bugs or Methodology Issues Found

The rest of the codebase was scanned for:
- Syntax errors (none found)
- Off-by-one errors (none found)
- Data leakage patterns (none found)
- Numerical stability issues (adequately handled with clamp_min, guard clauses)
- Statistical methodology errors (CI calculations properly parameterized)
- except BaseException (2 instances in runlock.py are legitimate cleanup patterns
  that re-raise — correctly catches KeyboardInterrupt for graceful lock release)
