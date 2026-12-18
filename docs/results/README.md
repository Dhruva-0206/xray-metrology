# Aggregate results

[Overview](../../README.md) · [Research notebook](../README.md) · [Arithmetic check](../../tools/check_results.py) · [Figure code](../../src/readme_figures.py)

These tables are snapshots of the recorded experiments. They contain aggregate results only. No raw scans, per-case masks or learned weights are included. Treat repeated views, flux levels and depth slices as correlated observations.

## V3 synthetic holdout

[Protocol](../final_v3_protocol.md) · [Analysis](../final_v3.md)

| Table | Unit and interpretation |
|---|---|
| [v3-summary.csv](v3-summary.csv) | One domain and policy per row. Each row covers 800 bridges and 800 opens. Misses and alarms are counts. Views and loss are means per case. |
| [v3-strata.csv](v3-strata.csv) | Counts by simulated neck width in pixels or photons per bin per view. Each field partitions the same cases. Never add the two partitions together. |
| [v3-intervals.csv](v3-intervals.csv) | Point estimates and 95% whole-scene bootstrap limits. Rates are fractions. |
| [v3-paired.csv](v3-paired.csv) | Frozen 15-view result minus the listed control. Negative cost favors the fixed scan. |

The policy label `initial_15` is the frozen detector. `adaptive_stop95` means a stop at 95% confidence or a cap at 25 views. `static` ranks angles once. `uniform` splits wide angular gaps. `random0` is one seeded sequence per case. AUC measures ranking. Brier score is mean squared probability error. ECE uses ten equal-width probability bins.

## Equal-material stress test

[Protocol](../material_protocol.md) · [Analysis](../material_controls.md)

| Table | Unit and interpretation |
|---|---|
| [material-rates.csv](material-rates.csv) | Positive calls per configuration. Pooled rows combine both domains. A positive call is an error on open, cut and flank cases. |
| [material-contrasts.csv](material-contrasts.csv) | Paired differences A minus B, or within-pair probability of ranking A above B with half credit for ties. The log-sum is the scalar projection diagnostic. |
| [material-strata.csv](material-strata.csv) | Positive-call counts by width, photon flux or parent gap. Gap codes 0–3 divide at 1.5, 4 and 5.5 pixels. |

## Physical images

[Study and measurement conventions](../physical_validation.md)

| Table | Unit and interpretation |
|---|---|
| [fics-depth.csv](fics-depth.csv) | Pilot, near and far bands cover offsets of 0–5, 6–15 and 16–40 slices. Drift is in pixels for paired measurable profiles. |
| [pcb-spatial.csv](pcb-spatial.csv) | One fold, image and method per row. TP counts matched objects. Matched edges are compared with reference and proposed edge totals. Training totals repeat across images within a fold. |
| [pcb-depth.csv](pcb-depth.csv) | Edge retention from each reference index to an aligned offset. Correlation is recorded for the same-plane export check only. |

The physical tables describe localization and stability. The simulation's bridge labels do not apply to these rows.

## Interrupted-neck development

[Summary](neck-summary.csv) · [Paired changes](neck-contrasts.csv) · [Strata](neck-strata.csv). See the [study](../neck_study.md) for definitions. Locked operating points and descriptive ROC comparisons are separate.

## Transfer to new interruption shapes

[Summary](unseen-summary.csv) · [Paired contrasts](unseen-paired.csv) · [Subgroups](unseen-strata.csv). See the [no-retraining study](../unseen_study.md). Absolute rows report the combined model alone. Other contrasts subtract the named comparator.

## Equal photon budgets

[Summary](photon-summary.csv) · [Paired intervals](photon-paired.csv). Differences subtract the named comparator from adaptive. Scout only uses less incident fluence. See the [study](../photon_study.md).

## Threshold-only decisions

[Summary](threshold-summary.csv) · [Paired contrasts](threshold-paired.csv). Rows give arm, decision rule (locked V3 cutoff or calibration-fitted cost cutoff), domain and flux. Contrasts subtract B from A as labelled. `thin` counts half-pixel bridges. See the [study](../threshold_study.md).

## Count-domain connectivity classifier

[Summary](connect-summary.csv) · [Paired contrasts](connect-paired.csv) · [Strata](connect-strata.csv) · [Post hoc matched sensitivity](connect-posthoc.csv). Rates are fractions of cases at calibration-locked cutoffs. `unseen` averages the eight new slit cases. Paired rows subtract the reference from the patch classifier. The post hoc table uses evaluation-label cutoffs and is descriptive only. See the [study](../connect_study.md).

## Varied-shape development

Development only, keys 150000–160399, with cutoffs set at 80% sensitivity on each evaluation set: [arm comparison](varied-dev.csv) · [stress](varied-dev-stress.csv) · [domain-randomised model](varied-dev-robust.csv). Columns give the fractions of open, flank, central, varied and held-out interruption cases called bridges. `_2afc` is within-pair ranking, `_ideal` is the exact likelihood-ratio observer, and `_fraction` is (2AFC − 0.5)/(ideal − 0.5).

## Stress-tested confirmatory holdout

[Summary](final-summary.csv) · [Paired contrasts](final-paired.csv). `rule` is `own` for each condition's calibration cutoff (prespecified) or `standard` for the standard-condition cutoff (calibration transfer). `held` covers the staircase and void-chain families that never enter training. Paired rows subtract the reference from the patch classifier, with pooled rows averaging the nine conditions equally. See the [study](../final_study.md).

## Targeted projections

[Summary](angle-summary.csv) · [Paired contrasts](angle-paired.csv). One row per domain and arm: `base15`, `uniform20`, `targeted20` (five views within 12° of the joint axis) and `repeat20` (five repeats of the view nearest the axis). `held` covers the staircase and void-chain families. `_2afc` is within-pair ranking and `_ideal` the exact likelihood-ratio observer under that arm's projections. Paired rows subtract `reference` from `arm`; pooled rows average the nominal and shifted domains equally. See the [study](../angle_study.md).

## 3D cone-beam check

[Summary](cone-summary.csv) · [Intervals](cone-intervals.csv). Summary rows give each domain (`mid`, `off`) and detector (`patch` for the 3D classifier, `placement` for neck density) at the locked cutoffs. `_2afc` is within-pair ranking, `_ideal` the exact likelihood-ratio observer and `_gap` their difference. `held_fraction` is (2AFC − 0.5)/(ideal − 0.5). Interval rows give an estimate and a percentile 95% interval from 5,000 whole-scene draws; pooled rows average the two domains equally, and `patch_minus_placement` rows are paired differences. See the [study](../cone_study.md).
