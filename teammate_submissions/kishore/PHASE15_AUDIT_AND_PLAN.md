# Phase 15 Repository Audit and Implementation Plan

## Baseline

- Repository test suite before Phase 15: 47 passed.
- Public AI/integration signatures are present.
- No Sudheer/Jayadhev source modules or exact contracts are present.
- CAL01 is the only supplied labelled scenario.
- BLIND01/BLIND02 labels are unavailable.
- Preserved `.joblib` artifacts must not be overwritten.

## Repository findings

- `modules/ai_model.py` contains baseline/rule, data-pipeline and experimental
  functions in one large module.
- Multiple experiments/scripts exist at the repository root.
- Existing reliability, visualization and orchestration modules are separate
  and should be extended rather than replaced.
- Previous models have weak burning and new-spread performance and should not
  be promoted without measured independent evidence.
- 54/66 are repeated spatial observations, not independent scenarios.

## Highest-value implementable work

1. Add a robust dataset-ingestion/adapter module with explicit schemas and
   clear unit/target validation.
2. Add explainability utilities for global/permutation/local model inputs
   without changing prediction APIs or claiming causation.
3. Improve reliability diagnostics for stale observations, sparse coverage,
   conflicts and unsupported units.
4. Add scenario-level cross-validation/report framework with explicit scenario
   separation and no blind-label access.
5. Add dashboard-report assembly without inventing actual teammate interfaces.
6. Improve integration error validation and resource-assignment explanations.
7. Add tests for adapters, explainability, temporal gates and scenario
   separation.

## Not implementable from supplied evidence

- Cross-scenario validation without another labelled scenario.
- Blind scenario tuning/evaluation without labels.
- Real baseline-versus-AI wildfire simulation without Sudheer/Jayadhev code.
- Calibrated uncertainty claims beyond available data.
- Rainfall features without a supplied rainfall field.

## Frozen artifacts

No existing `.joblib` artifact will be overwritten.  New artifacts, if trained,
will use separate Phase 15 filenames.
