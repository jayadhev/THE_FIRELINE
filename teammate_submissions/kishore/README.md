# The Fireline AI modules

This workspace currently contains no team source modules, so this
implementation is limited to `modules/ai_model.py`, `modules/agents.py`,
`modules/optimizer.py`, and `modules/evaluation.py`.  No Sudheer or Jayadhev
interfaces are invented.

## Dataset

The supplied bundle is at `FIRELINE_dataset_bundle (3)/data` in this workspace.
The 64x64 grid is encoded as `C0000` through `C4095` (row-major:
`row = cell_id / 64`, `col = cell_id % 64`) and 100 m per axis.  Terrain has
90 duplicate rows; drop duplicates before coordinate conversion.  `-999` and
numeric nulls are invalid measurements and are imputed only inside models.
Packet functions use `available_step <= cutoff` and `event_step` as the
measurement time.  `CAL01` is calibration-only; blind scenario labels are not
read or used.

## Modules

- `ai_model.predict_risk(terrain, weather)` builds a documented transparent
  [0,1] risk map from fuel, slope/moisture, temperature, humidity and wind.
- `estimate_sensor_reliability`, `detect_conflicting_observations`,
  `reconstruct_hidden_fire_state`, `cell_level_burning_probability`,
  `spread_probability_30`, and `spread_probability_60` support partial
  observations and forecasts.
- `agents.initialize_agents(number_of_agents=3)` and
  `coordinate_agents(fire_grid, risk_map, agents, resources)` create and
  coordinate agents.  `coordinate_agents` returns `(agents, suppression)`.
  The temporary suppression payload is `{"type":"cell_allocations",
  "allocations":[...],"cells":[...]}`.  It should be translated by the
  integration owner into Sudheer's `update_fire` representation.
- `optimizer.optimize_resources` uses
  `2*active + risk - 0.01*distance_km`, subject to capacity/cooldown,
  bounds and unique targets.
- `evaluation.evaluate_scenarios` accepts scenario dictionaries containing
  measured fields or a callable `simulate`; callable scenarios are run on
  deep copies.  Missing containment is `NOT CONTAINED`.

## Windows CMD setup and test

```bat
cd /d "C:\ooty hackss\forest"
py -m venv .venv
.venv\Scripts\activate
py -m pip install -r requirements.txt
py -m pytest -q
py demo.py
```

## CAL01 data-driven model

The AI module includes a checkpoint feature pipeline and chronological CAL01
training.  Terrain duplicates are aggregated by `cell_id` using their median
numeric values; the supplied duplicate rows were consistent.  Thermal units
are normalized to fractions, `-999`/null values are invalid, and only packets
with `available_step <= cutoff_step` and `event_step <= cutoff_step` are used.
Weather packets are assigned to the nearest available station at that cutoff.

Example:

```bat
python -c "from modules.ai_model import train_cal01_models; print(train_cal01_models(r'C:\ooty hackss\forest\FIRELINE_dataset_bundle (3)\data')['metrics'])"
```

Training checkpoints are 18 and 30.  Checkpoint 42 is calibration-only.
Final holdout checkpoints are 54 and 66.  This separation prevents final
holdout labels from selecting or fitting probability calibration.  This is
chronological holdout within CAL01 only, not cross-scenario validation.
BLIND01 and BLIND02 are never read by this training routine.

Features include:

- terrain fuel density, fuel moisture, elevation and elevation-derived slope
- normalized thermal mean and quality-weighted mean
- thermal packet count, source count, spread/conflict and sensor quality
- sensor coverage
- nearest-station wind, wind direction, temperature and humidity
- a historical-transition ignition prior

The rule baseline uses thermal, coverage, historical prior and fuel features.
The learned model is a class-weighted Random Forest.  Metrics are accuracy,
precision, recall, F1, ROC-AUC (when both classes exist), PR-AUC and confusion
matrix.  The four targets are `burning_now`, `affected_now`, `new_affected_3`,
and `new_affected_6`.  New-spread maps are masked by `1 - affected probability`
so unaffected-at-cutoff is required.

### Measured CAL01 chronological results

Random Forest training used checkpoints 18 and 30, sigmoid/isotonic candidates
were compared on checkpoint 42 (calibration only), and checkpoints 54 and 66
were used once as final holdout.

| Target | Calibration | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier | False negatives |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| burning_now | isotonic | 0.902100 | 0.000000 | 0.000000 | 0.000000 | 0.429144 | 0.083699 | 0.090671 | 802 |
| affected_now | isotonic | 0.434448 | 0.854806 | 0.083936 | 0.152862 | 0.657855 | 0.724992 | 0.435754 | 4562 |
| new_affected_3 | sigmoid | 0.942871 | 0.000000 | 0.000000 | 0.000000 | 0.545835 | 0.063939 | 0.053797 | 468 |
| new_affected_6 | sigmoid | 0.898559 | 0.000000 | 0.000000 | 0.000000 | 0.599008 | 0.129047 | 0.090565 | 831 |

Checkpoint 42 calibration Brier values were 0.074872 (burning isotonic),
0.139029 (affected isotonic), 0.052679 (new-3 sigmoid), and 0.090545
(new-6 sigmoid).  Holdout probabilities for burning/new targets are poor at
the fixed 0.5 threshold: precision and recall are zero and false negatives
remain high.  This is a measured imbalance/threshold limitation, not evidence
of operational wildfire accuracy.

Highest measured importances were elevation/humidity/wind direction for
burning, elevation/wind direction/temperature for affected,
humidity/elevation/wind speed for new-3, and humidity/elevation/wind speed
for new-6.

Slope is derived from elevation on the actual row-major 64x64 100 m grid.
Missing elevations are filled from nearest finite elevation before
`np.gradient` slope calculation.  Duplicate `cell_id` terrain rows are
median-aggregated.

## Blind inference and provisional export

```bat
python -c "from modules.ai_model import train_cal01_models,infer_blind_scenarios; d=r'C:\ooty hackss\forest\FIRELINE_dataset_bundle (3)\data'; r=train_cal01_models(d); infer_blind_scenarios(d,r,r'C:\ooty hackss\forest\blind_predictions.csv')"
```

[blind_predictions.csv](/C:/ooty%20hackss/forest/blind_predictions.csv) contains
40,960 rows: BLIND01 and BLIND02 at checkpoints 18, 30, 42, 54, and 66,
with 4096 unique cells at each checkpoint.  The PDF provides no exact
submission CSV schema, so this is a documented provisional format:
`scenario_id,cutoff_step,cell_id,burning_probability,affected_probability,
new_affected_30_probability,new_affected_60_probability`.

Blind inference uses only observations permitted at each cutoff and the frozen
CAL01-trained models/calibrators.  It does not read blind truth or tune on blind
observations.  No official submission schema is invented as an alternative.

## Known limitations

- Terrain lacks an observed slope field; slope is derived rather than supplied.
- Rare positive classes produce severe false-negative/threshold sensitivity.
- Calibration and threshold reliability require more labelled chronologies than CAL01.
- No exact official submission/export format is present in the PDF.
- These results are not cross-scenario or real-world accuracy evidence.

## Phase 3: threshold and calibration diagnosis

Checkpoint 42 is the only checkpoint used to compare thresholds and to fit
probability calibration.  Checkpoints 54 and 66 are untouched final holdout.
At checkpoint 42, 0.5, precision-recall F1-optimal, F2-optimal and
precision/recall-balanced thresholds were compared.

The calibrated phase-3 pipeline measured the following old-versus-new final
holdout at the identical 54/66 split:

| Target | 0.5 recall/F1 | F2-selected threshold recall/F1 | Holdout change |
|---|---:|---:|---|
| burning_now | 0.000 / 0.000 | 0.121 / 0.069 | Recall/F1 did not remain zero, but precision and accuracy are poor. |
| affected_now | 0.090 / 0.153 | 0.299 / 0.438 | F1 improved in this measured run. |
| new_affected_3 | 0.000 / 0.000 | 0.998 / 0.111 | Recall became nearly one; 7482 false positives and very low accuracy. |
| new_affected_6 | 0.000 / 0.000 | 0.992 / 0.187 | Recall became nearly one; 7155 false positives and very low accuracy. |

Exact F2-selected thresholds: burning 0.067227, affected 0.160714,
new-3 0.048623, and new-6 0.078028.

Random Forest configurations were compared using checkpoint 42 sigmoid
Brier/AUC.  The 300-tree depth-12 leaf-5 balanced configuration had
checkpoint-42 advantages for burning and affected; the original 150-tree
depth-16 leaf-3 balanced-subsample configuration was retained for the rare
new-affected targets where measured checkpoint-42 alternatives did not
justify replacement.

The supplied truth confirms that all new-affected-3 and new-affected-6
positives are non-affected-at-cutoff.  The model targets are therefore
forecast targets rather than already affected labels.  High F2 recall for
new targets is accompanied by severe false-positive cost and should not be
presented as operational improvement.

Blind exports are probabilities, not 0.5 classifications, and are frozen from
the final CAL01 pipeline.  BLIND01/BLIND02 labels are not used.

## Standalone AI demo and visualizations

Generate measured CAL01 holdout charts:

```bat
python analyze_performance.py
```

Run the offline CAL01 probability-map demo:

```bat
python demo.py --checkpoint 42
```

The demo trains the frozen CAL01 development pipeline, loads CAL01 packets
at the selected supplied checkpoint, and writes 64×64 maps for burning,
affected, 30-minute new spread and 60-minute new spread.  It does not load or
require blind labels.
On first run, `demo.py` creates `cal01_pipeline.joblib`; subsequent runs load
that frozen artifact offline.

Generated analysis charts are under
[visualizations/cal01/](/C:/ooty%20hackss/forest/visualizations/cal01).
The standalone checkpoint map is
[visualizations/CAL01_42_probability_maps.png](/C:/ooty%20hackss/forest/visualizations/CAL01_42_probability_maps.png).

## Phase 5: robustness and comparison

The 60-minute forecast is constrained to be no lower than the 30-minute
forecast in the same unaffected-at-cutoff mask.  This is a logical
horizon-consistency operation; it does not use labels or later packets.

A Phase-5 neighbourhood-feature experiment was evaluated, but it was not
retained because the measured holdout did not demonstrate a clear
before-versus-after improvement and in several targets weakened prior
comparisons.  No feature or configuration change is represented as an
improvement unless it is measured.  The working phase pipeline and feature
set were preserved.

Calibration-threshold code additionally reports an F1 threshold constrained
to at least 50% calibration recall.  The final operating threshold remains
the documented F2 choice unless a future measured alternative demonstrates
genuinely better checkpoint-42 and final-holdout trade-offs.

The final holdout is 54/66; these labels were not used to choose these
changes.  No blind labels were used.  No real-world accuracy claim is made.

## Phase 7 spatial visualization

Run:

```bat
python analyze_spatial.py
```

This generates CAL01 checkpoint 54 and 66 actual-versus-predicted spatial
comparisons for burning, cumulative affected, 30-minute new spread and
60-minute new spread.  Actual and predicted grids use the same row-major
`C0000`–`C4095` coordinate mapping.

Risk categories in maps are visualization-only:

- Low: probability below 0.30
- Medium: probability 0.30 to below 0.60
- High: probability 0.60 or above

They are not calibrated operational safety claims.

## Phase 8 module interfaces and reliability

### ai_model

- `predict_risk(terrain, weather) -> ndarray(64,64)` rule-based risk map.
- `extract_checkpoint_features(...) -> pandas.DataFrame`, one row per available
  terrain cell and 64×64 checkpoint feature fields.
- `train_cal01_models(data_dir, random_state=42) -> dict` trains CAL01 only;
  18/30 are training, 42 calibration/threshold, 54/66 final holdout.
- `predict_checkpoint_probability_maps(...) -> dict[str, ndarray(64,64)]`
  returns active burning, cumulative affected, 30-minute new spread and
  60-minute new spread.

### agents and optimizer

- `initialize_agents(number_of_agents=3) -> list[dict]`.
- `coordinate_agents(fire_grid,risk_map,agents,resources) -> (agents,suppression)`.
- `optimize_resources(fire_grid,risk_map,agents) -> dict allocation`.

### evaluation and integration

- `evaluate_scenarios(baseline,optimized) -> dict`.
- `apply_suppression_update(update_fire,...,suppression,suppression_adapter=None)`
  validates and calls a supplied teammate update function.

### Neutral suppression payload

The workspace-local payload is:

```json
{"type":"cell_allocations","allocations":[],"cells":[]}
```

Confirmed in this repository: payload/agent allocation shape used by
`coordinate_agents`, coordinate `(row,col)`, and its role as an integration
neutral representation.  Not confirmed: Sudheer's actual `update_fire`
suppression argument schema, units and state mutation semantics.

Runtime measurements on this machine: first joblib load 1.409 s, later loads
0.240/0.215 s; checkpoint 42 feature extraction 36.181 s; prediction 24.959 s;
process RSS 238.78 MB.  These are single-run/limited-repeat local measurements,
not guarantees.  Total 64×64 inference in this measurement was feature
generation plus prediction, approximately 61.14 s.

Missing thermal/weather packets and invalid terrain/sensor values remain
handled by imputation/nearest finite station fallbacks.  Reliability tests
cover missing packets, missing fuel moisture and conflicting/sparse sensors.
Identical frozen-pipeline calls had only floating-point-order variation
(~2.4e-16); tests use tight allclose rather than exact equality.

## Phase 9 feature performance

Profiling identified terrain groupby/median work, 4096-cell historical-prior
fallback scanning, weather nearest-station loops and repeated per-cell thermal
DataFrame filtering as major feature-generation costs.  The implementation now
aggregates terrain by groupby/median, uses chunked NumPy nearest weather
stations, indexes thermal rows once by cell, uses a nearest-neighbor historical
prior lookup for finite keys, and caches complete feature frames for identical
valid inputs/cutoff.

Local checkpoint-42 feature generation changed from 36.181 s to 13.784 s
uncached (61.9% lower).  A second identical run used the feature cache and took
0.089 s.  Process RSS in the optimized measurement was approximately 207.63 MB.
The available prediction benchmark remains approximately 24.959 s and the
31.07 MB frozen artifact was not changed.  Cold feature plus prediction was
therefore approximately 61.140 s before and 38.743 s in the uncached local
comparison (about 36.6% lower).

A retained pre-change implementation snapshot was not available for exact
original-versus-optimized map differencing, so no exact original map maximum
or mean difference is claimed.  Cached and uncached optimized runs are
deterministic at DataFrame level and frozen-pipeline maps pass tight
reproducibility tolerances.

## Phase 10 Stage 1-2 experimental features

Checkpoint feature frames now include explicit `scenario_id`, `cutoff_step`,
and `cell_id`.  Permitted thermal observations are gated by both
`available_step <= cutoff_step` and `event_step <= cutoff_step`; weather uses
the same gates.

Added permitted-observation features: thermal packet age, thermal change from
the preceding 12-step permitted cutoff, weather change, missing
thermal/weather indicators, active/high-thermal 8-neighbour counts, local
neighbour thermal intensity, distance to nearest permitted high-thermal cell,
and terrain aspect derived from the 100 m elevation grid.

These features do not use truth labels or blind labels.  Historical
transitions are a static dataset prior and are not keyed to future
scenario/checkpoint truth.

The experimental artifact is [phase10_experimental.joblib](/C:/ooty%20hackss/forest/phase10_experimental.joblib);
[cal01_pipeline.joblib](/C:/ooty%20hackss/forest/cal01_pipeline.joblib) remains
unchanged.  Checkpoints 54 and 66 are evaluated separately.  Only affected_now
showed mixed discrimination improvements in the initial experimental run;
burning and new-spread targets did not demonstrate a reliable improvement and
new-spread false-positive counts remained thousands.  No Phase 10 improvement
is claimed.

## Phase 10 Stage 3 evaluation parity

Phase 9 and Phase 10 Stage 2 use checkpoints 54/66 with 4096 unique
cell IDs and identical truth targets.  They are not protocol-identical:
Phase 9 stores checkpoint-42-calibrated probabilities and a calibration
threshold map, while Stage 2 stores raw probabilities and no calibrator map.
Stage 3 therefore uses a separate, identical sigmoid-calibration/F2 protocol
for Random Forest, Extra Trees and HistGradientBoosting.  It does not overwrite
baseline or Stage 2 artifacts.

Stage 3 artifacts:

- `phase10_stage3_random_forest.joblib`
- `phase10_stage3_extra_trees.joblib`
- `phase10_stage3_hist_gradient_boosting.joblib`

Checkpoint 54/66 are repeated spatial cells and CAL01 has only one labelled
scenario; pooled or checkpoint-only scores are not independent generalization
estimates.

## Phase 10 Stage 4 target-specific selection

Stage 4 loads preserved Stage 3 artifacts and does target-specific selection
only on checkpoint 42.  The selection score combines checkpoint-42 PR-AUC and
Brier score; it does not inspect checkpoints 54/66.  Final holdouts are
evaluated separately.

Current target selections:

- burning_now: HistGradientBoosting
- affected_now: Extra Trees
- new_affected_3: Random Forest
- new_affected_6: Random Forest

These selections are experimental and not promoted as overall improvement.
Checkpoint 54/66 new-spread operating points still have thousands of false
positives.  Burning remains weak.  Affected target selection is promising under
the synthetic CAL01 split but not real-world or cross-scenario evidence.

## Phase 10 Stage 4

The Stage 4 target-specific artifact is
`phase10_stage4_target_specific.joblib`; no preserved baseline or Stage 3
artifact is overwritten.  Candidate selection used checkpoint 42 only and
ranked by the stated PR-AUC/Brier combination; checkpoints 54/66 were not used
for selection.

Measured target selections: burning HistGradientBoosting, affected Extra
Trees, new-3 Random Forest, new-6 Random Forest.  No overall improvement is
claimed.  Burning remained weak; new-spread false-positive counts remained
thousands.  Affected target performance was the strongest but remains limited
to repeated CAL01 spatial holdouts.

Controlled Stage 4 feature generation was 35.327 s for 42/54/66 in one local
run, peak RSS 345.445 MB, artifact 30.504 MB.  Stage 4 prediction/training
wall-clock components were not reported because this workspace does not contain
a controlled repeated prediction benchmark; model-load measurements were 1.074
s for Stage 4, 0.234 s Extra Trees Stage 3 and 0.059 s HistGradientBoosting
Stage 3.

## Maximum genuine prediction performance investigation

A separate [phase10_advanced.py](/C:/ooty%20hackss/forest/phase10_advanced.py)
experiment does not overwrite any preserved or Stage 3/4 artifact and does not
read blind labels.

It normalizes thermal percent/fraction units per packet, rejects values outside
valid unit ranges, converts weather wind units per packet and validates
direction/temperature/humidity ranges before comparing Random Forest, Extra
Trees and HistGradientBoosting under the established 18/30, 42, 54/66 protocol.

One complete local run used approximately 64.081 s for feature generation,
7.359 s for training and 422.422 MB peak process RSS.  The experimental
artifact was approximately 170.49 MB.

Initial advanced results did not demonstrate a complete reliable improvement:
burning remained weak; affected remained competitive; new-3/new-6 retained
thousands of false positives under F2 operating points.  Some target/checkpoint
comparisons improved discrimination or PR-AUC, but no overall promotion or
real-world accuracy claim is made.

## Phase 12 reliability, OOD and uncertainty module

[modules/reliability.py](/C:/ooty%20hackss/forest/modules/reliability.py)
is a separate, non-model-changing safety layer.  It provides:

- documented thermal pct/fraction normalization
- wind unit normalization
- packet quality summaries
- cutoff-aware input-quality reports
- conservative low-input-confidence probability shrinkage
- standardized mean-shift distribution diagnostics

The supplied datasets contain no rainfall field or independent labelled
scenario; these capabilities cannot be implemented or validated without
inventing data.  The module does not infer rainfall, unseen sensor units or
ground truth.  OOD warnings are statistical mean-shift diagnostics, not
guaranteed wildfire-domain detection.

Sudheer/Jayadhev integration interfaces remain absent.  `combine_uncertainty`
does not replace calibrated model uncertainty; it applies explicit conservative
confidence scaling and should be reported as input-quality uncertainty.

## Phase 14 reliability and spatial consistency

The reliability module now also reports permitted-packet age, spatial
observation coverage and source/value conflicts.  These are diagnostics, not
calibrated uncertainty estimates.

`modules.visualization.spatial_probability_postprocess` provides opt-in
diagnostic post-processing that returns a copy and never replaces the raw
probability map by default.  It was not validated as an improvement on
independent 54/66 or scenario-separated holdouts and must not be promoted as
operationally beneficial.

## Phase 13 supplied-teammate orchestration

The repository contains no Sudheer fire-simulation source or Jayadhev scenario
runner.  [modules/orchestration.py](/C:/ooty%20hackss/forest/modules/orchestration.py)
provides an explicit adapter boundary for such supplied callables; it does not
invent missing contracts.

Confirmed repository-side data:

- 64×64 row-major coordinates.
- 100 m cell spacing.
- resources.csv units: unit_id/start/speed/capacity/cooldown.
- neutral suppression payload:
  `{"type":"cell_allocations","allocations":[...],"cells":[...]}`.

Not confirmed:

- Sudheer's update_fire signature and suppression schema.
- Jayadhev's scenario runner signature/lifecycle/resource inventory.
- Weather timeline and simulator units.
- Actual baseline/AI runner and seeded replay contract.

Supplied teammates should implement an explicitly documented
`runner(scenario, suppression)` boundary or an adapter translating to it.
`run_fair_comparison` deep-copies scenarios, rejects mismatched initial
fields, and runs baseline with no suppression and AI with prepared suppression.
No firefighting-performance claim is valid until actual supplied runners execute
identical scenarios.

## Phase 11 target and generalisation audit

An investigation-only [phase11_audit.py](/C:/ooty%20hackss/forest/phase11_audit.py)
and [phase11_target_audit.json](/C:/ooty%20hackss/forest/phase11_target_audit.json)
document target distributions and permitted-thermal relationships.

Only CAL01 has truth labels in `calibration_truth.csv`; no independent labelled
scenario is available.  BLIND01/BLIND02 packet observations exist, but blind
labels are not supplied/read and are not used.

Important findings:

- Burning positives overlap affected positives; neither new target overlaps
  burning or affected.
- Permitted thermal medians tend to be higher for affected positives.
- Burning thermal relationships become reversed after checkpoint 42: at 54/66,
  burning positives have lower median permitted thermal than negatives.
- New-affected positives have lower permitted thermal medians at all audited
  checkpoints.
- 5,145 thermal packet values are invalid/out-of-range in the raw
  mixed-unit normalization audit.

This evidence is consistent with sensor/label or synthetic-generator mismatch
and not evidence that higher thermal alone predicts burning or future spread.
No target or model is promoted from this investigation.  Independent
generalization cannot be established from CAL01 alone.

## Integration points requiring confirmation

- Sudheer's exact `update_fire(fire_grid, terrain, weather, suppression=None)`
  schema is not present.  Confirm the suppression payload and expected units.
- Jayadhev's scenario/simulation dictionary and simulation duration fields are
  not present, as is a team metrics contract.  `evaluate_scenarios` currently
  accepts explicit measured fields or a local `simulate` callable.
- Resource data and 3-unit defaults are based on `resources.csv`; confirm
  whether initialization should load the CSV automatically in integrated code.

## Phase 4 integration status

No Sudheer `update_fire` module or Jayadhev simulation runner is present in
this workspace.  No teammate suppression schema or actual simulator interface
was therefore assumed or invented.

The [integration adapter](/C:/ooty%20hackss/forest/modules/integration.py)
provides:

- 64×64 shape and finite-value validation.
- Probability-map range validation.
- Connection of existing `coordinate_agents`/`optimize_resources` APIs to risk.
- A confirmed-team-schema adapter hook for neutral agent suppression payloads.
- Calls to a supplied `update_fire` when it declares `suppression` or a fourth
  positional argument.
- Updated-grid shape/state validation.

Example after the teammate supplies a confirmed `update_fire` and optional
schema adapter:

```python
from modules.integration import apply_suppression_update

updated = apply_suppression_update(
    update_fire,
    fire_grid,
    terrain,
    weather,
    suppression,
    suppression_adapter=confirmed_adapter,  # if required
)
```

The neutral suppression payload remains
`{"type":"cell_allocations","allocations":[...],"cells":[...]}` in this
workspace.  It must be translated to Sudheer's confirmed representation before
calling an incompatible simulator.  Actual propagation suppression is not
claimable until the actual team `update_fire` is available and tested.

[evaluation.py](/C:/ooty%20hackss/forest/modules/evaluation.py) now:

- Counts active/burned states consistently for burned area.
- Checks identical initial condition fields when supplied.
- Uses independent deep copies.
- Reports baseline/optimized suppression effectiveness from burned-area
  reduction.
- Reports `NOT CONTAINED` rather than inventing containment time.

No baseline-versus-optimized simulation experiment was run because the actual
fire simulator, identical scenario runner, weather timeline and baseline
resource policy are absent.  Consequently no suppression effectiveness or
containment improvement is claimed.
