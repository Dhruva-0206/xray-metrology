# Sequential X-ray acquisition on simulated solder pairs

17 December 2026. This development comparison found no clear classification advantage for adaptive angles. Confidence stopping saved simulated exposures across strategies. It requires independent testing before scanner use.

## Protocol and reproduction

On D use the project CPU environment, locked seed-42 CNN and a fresh outputs/adaptive_v1 directory (the generator creates it and refuses overwrite). Run from the repository root.

    .cpu\Scripts\python.exe -m src.log_run src.adaptive_bank
    .cpu\Scripts\python.exe -m src.log_run src.adaptive
    .cpu\Scripts\python.exe -m src.log_run src.adaptive_score
    .cpu\Scripts\python.exe -m src.log_run tests

The bank includes per-scene counts, known blur and initial reconstructions. manifest.json records hashes and twin labels. paths.csv logs each trajectory's indices and cumulative evidence changes. models.json stores the shared readouts. evaluation.npz stores truth, probabilities, stopped probabilities and extra counts. summary.csv and paired.csv report point estimates and paired intervals. Large artifacts stay local.

* 320 fresh development geometries with keys 30000–30319. First 160 fit, remaining 160 evaluate, keeping open/bridged twins and both fluxes (2,000 and 20,000 photons per bin per view) together. Each half contains four full 40-scene blocks. No prior V2 holdout data. Balanced evaluation has 320 positives and 320 negatives.
* Generate one Poisson bank per case with seed tuple (41801, scene offset, flux, slot), 120 angles at 1.5° spacing over a half-turn. Reveal indices 0,8,…,112. Reconstruct using only those 15 views. Each policy observes the same counts at a given index. Match additional exposures at 1, 2, 3, 5 and 10 with no repeats. Equal exposures within a case do not imply equal rotation time or physical dose.
* Fit the existing 12 open/bridge templates to the initial CNN reconstruction. Forecast expected counts for every angle from these templates and scanner settings. Keep templates fixed. Only purchased views update relative Poisson negative log likelihood (NLL). No truth geometry enters selection.
* Adaptive policy normalizes exp(−cumulative NLL / number of views) separately within open and bridged hypotheses. For each remaining angle take the weighted mean of square-root expected count profiles within each class. Buy the angle with largest squared Euclidean separation of those means. Recompute weights after every observation. This is a physics heuristic. It does not estimate full expected utility, motion cost or review displacement.
* Static fixes initial weights. Uniform inserts the midpoint of a widest circular gap, spreading tied insertions away from previous additions. This maintains a common starting grid. Random permutes unused indices without replacement using (41802, scene key, case, policy position), averaging ten trajectories per case. Every method uses the same scoring update.
* At each budget fit a pooled logistic readout with median absolute scaling and inverse hyperbolic sine using initial image preference, initial class mixture log evidence and its cumulative change (omit change at zero). Use one training trajectory per strategy including random0. No policy identifier. Call bridge at 0.50. Across budgets readouts vary, so error need not decrease monotonically.
* Pair by whole scene, resampling all four cases together 5,000 times (41803). Average random trajectories before resampling. Percentile intervals condition on fitted models and sampled paths. These exploratory intervals are unadjusted across budgets. Weighted loss uses five per miss and one per false alarm.

## Errors at equal exposure budgets

|Total views|Adaptive|Uniform|Random mean|Static|Adaptive minus uniform, 95% interval|Adaptive minus random, 95% interval|
|---:|---:|---:|---:|---:|---:|---:|
|15|98|98|98|98|—|—|
|16|97|97|97|97|0 [−5, 5]|0 [−2.5, 2.7]|
|17|95|97|97.5|95|−2 [−6, 2]|−2.5 [−6.1, 0.2]|
|18|96|95|95.6|95|1 [−4, 6]|0.4 [−3.5, 4.3]|
|20|95|91|95.5|94|4 [−3, 11]|−0.5 [−6.1, 5.1]|
|25|94|96|93.8|92|−2 [−9, 5]|0.2 [−4.7, 5.1]|

|Strategy at 25 views|Misses|False alarms|Weighted loss|AUC|Brier|
|---|---:|---:|---:|---:|---:|
|Adaptive|57|37|322|.9275|.10794|
|Uniform|59|37|332|.9281|.10915|
|Random|57|36.8|321.8|.9279|.10954|
|Static|55|37|312|.9269|.10843|

Adaptive paths diverged from static in 401/640 cases. Updating weights did not reliably improve decisions. Relative to 15 views, adaptive at 25 changed errors by −4 [−13, 4] and Brier by −.00349 [−.00578, −.00125]. Brier differences against uniform and random both include zero. Do not claim superior angle selection.

## Stopping and limits

Pass online_stop(models, image_preference) as halt to replay to check the current readout before buying the next view. Stop at the first listed checkpoint with bridge probability ≤.05 or ≥.95, otherwise cap at 25. Evaluation takes the identical first crossing on stored paths. Full paths were simulated for comparison. Tests check hidden-count invariance at each step, unique purchases, early termination and first crossing.

Adaptive stopped at 15/16/17/18/20/25 views for 224/3/1/0/3/409 cases. Average total views were 21.422 adaptive, 21.427 uniform, 21.439 random and 21.414 static. No stopped binary decision differed from its own full path. This is a possible 14.3% total exposure saving for adaptive under simulation, shared by other strategies. It is not evidence of a calibrated safety guarantee. Most savings came from stopping immediately.

This study uses a prelocalized synthetic pair and a CNN from the same simulation family. It does not replay real detector trajectories, use PCB9 labels as defect truth or implement a learned scanner scheduler. The earlier one-view feasibility evidence was weak. Treat this requested extension as a diagnostic comparison. Next isolate stopping performance under distribution shift and compare calibration across flux levels before investing in more complex angle policies.
