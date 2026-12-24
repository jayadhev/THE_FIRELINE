# Phase 14 Repository Audit and Implementation Plan

## Baseline

- Complete test suite: 45 passed before Phase 14.
- The existing public AI signatures and integration modules are present.
- Preserved model artifacts: cal01_pipeline, Phase 10 experimental/Stage 3/4,
  and Phase 10 advanced.
- XGBoost, LightGBM and CatBoost are not installed.
- Only CAL01 truth labels are supplied. BLIND01/BLIND02 packet observations
  exist, but no supplied blind truth file exists.
- No Sudheer fire-simulation module or Jayadhev scenario runner is present.

## Audit findings

- Reliability helpers are independent and do not modify frozen models.
- Some reliability heuristics describe input confidence rather than calibrated
  predictive uncertainty.
- Terrain, thermal, weather and Phase 10 experimental code contain overlapping
  and duplicated feature implementations.
- The phase 10 advanced script uses broad and expensive 64×64 frame-building
  loops and stores a 170 MB-class artifact.
- Existing target metrics have severe FPs for new-spread targets and weak
  burning ROC-AUC/PR-AUC.
- 54/66 are repeated spatial observations and cannot establish independent
  generalisation.
- Sudheer/Jayadhev contracts remain unavailable.

## Safest implementation plan

1. Add read-only Phase 14 experiment registry with configuration/seed/checkpoint
   metadata; do not overwrite preserved artifacts.
2. Add lightweight reliability diagnostics for stale observations,
   missing/spatial coverage and conflicting observations.
3. Add raw-versus-spatially-postprocessed map comparison only behind an
   opt-in function, with no default smoothing.
4. Add tests for temporal and blind-label isolation, 64×64 probabilities,
   stale/invalid observations and resource/allocation boundaries.
5. Compare no-new-model baseline vs a small separate candidate only if existing
   experiments can be reproduced identically. Do not install or claim absent
   optional libraries.
6. Improve orchestration error messages and validate missing teammates,
   without inventing interfaces.
7. Run all tests and report only measured changes.

## Explicit non-goals

- No overwrite of any existing .joblib artifact.
- No blind-label reads.
- No fabricated Sudheer/Jayadhev modules.
- No real-simulation comparison without supplied runners.
- No claim of real-world or cross-scenario accuracy.
