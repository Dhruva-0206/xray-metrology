# False negatives and 25-view sensitivity

17 December 2026. A boosted detector combining local gap shape and projection evidence improved sensitivity on fresh synthetic cases. Weak bridges and calibration transfer remain unresolved. This study changes the final readout only. The previous [stopping study](stopping.md) applies to the earlier detector.

## Diagnosis on the prior frozen cohort

Regenerate scene attributes by key and verify both twin labels at both fluxes. At the original 0.50 threshold the full adaptive scan missed 104 nominal and 95 shifted bridges. Each column below gives missed positives over all positives in one stratum. Categories overlap across factors.

|Factor and bins|Nominal misses|Shift misses|
|---|---|---|
|Neck width 0.5 / 1 / 2 / 3 / 5 px|57 / 19 / 14 / 13 / 1 of 96 each|44 / 24 / 11 / 8 / 8 of 96 each|
|Gap bands split at 1.5 / 4 / 5.5 px|50 / 20 / 18 / 16 of 120 each|27 / 39 / 11 / 18 of 120 each|
|Blur 0.35 / 0.95|47 / 57 of 240 each|50 / 45 of 240 each|
|Flux 2,000 / 20,000|56 / 48 of 240 each|48 / 47 of 240 each|
|Absolute angle, two 9° bins per domain|0–9° 56/232, 9–18° 48/248|27–36° 43/248, 36–45° 52/232|

Half-pixel bridges accounted for 101/199 misses despite representing 20% of positives. The smallest shifted gap band also produced 81/92 false alarms. Geometry, orientation and clutter change together. These are descriptive associations. Negative twins inherit the corresponding scene's nominal neck stratum.

## Intervention and isolation

Generate 1,040 new scenes, 4,160 cases. Fit on nominal keys 50000–50399 and set thresholds on 51000–51159. Evaluate once on nominal 52000–52239 and shifted 53000–53239. Each evaluation group contains 480 positives and 480 negatives. Reuse the same simulator, seed-42 CNN and adaptive controller with 15 initial views and 10 additional exposures. Use the identical purchased counts for all methods. No simulator geometry or true labels enter inference. Known scanner flux and blur enter the new detectors.

* Frozen uses the previous image preference, initial mixture evidence and change after 10 views. Basic adds flux and blur and switches to gradient boosting.
* Shape adds nine features from the estimated joint axis. Sample a 21 by 25 grid at half-pixel spacing. Compare minimum intensity across the gap near the estimated neck and away from it. Include estimated gap, central extrema and variation, flank differences and the weak-fit flag.
* Count adds 12 features to basic. Compare observed counts to the mean open forecast normalized by its square root. At three template widths, remove constant and linear detector trends from the corresponding normalized bridge signature in the central 32 bins. Project residuals onto each unit signature. Summarize 25 scores by mean, median, spread and positive fraction.
* Full combines both additions (26 features). All boosted models use 120 depth-two trees, minimum leaf 24, learning rate .05 and seed 41904. No evaluation-based feature selection. Full versus frozen is primary.
* Lock thresholds to permit at most 40 alarms among 320 nominal calibration negatives. Use the next representable score above the 41st highest negative. This 12.5% target follows the earlier nominal alarm rate. It is an operating point, not a field specification or probability calibration. Verify the lock and refitted calibration scores before scoring. Use 5,000 paired whole-scene bootstrap samples per domain (41905), conditional on the fitted models. Intervals are exploratory and unadjusted.

## Locked results

|Method|Threshold|Nominal misses / alarms|Shift misses / alarms|
|---|---:|---:|---:|
|Frozen|.512512|96 / 68|118 / 94|
|Basic|.552946|100 / 67|133 / 106|
|Shape|.494055|70 / 59|118 / 76|
|Count|.513086|76 / 66|120 / 95|
|Full|.462489|63 / 66|103 / 90|

|Metric|Nominal frozen → full|Shift frozen → full|
|---|---:|---:|
|Sensitivity|80.00% → 86.88%|75.42% → 78.54%|
|Specificity|85.83% → 86.25%|80.42% → 81.25%|
|ROC AUC|.915 → .940|.884 → .895|
|Miss change, paired 95% interval|−33 [−49, −18]|−15 [−29, −2]|
|Alarm change, paired 95% interval|−2 [−17, 13]|−4 [−15, 7]|
|5 × misses + alarms|548 → 381|684 → 605|

Alarm reductions are uncertain. Realized full false-alarm rates of 13.75% and 18.75% exceed the calibration target. At a common 0.50 cutoff, misses went from 90 to 72 nominal and 115 to 113 shifted. The shifted difference interval [−15, 11] includes zero. The improvement depends on the operating point.

For a descriptive ROC check only, match exactly 60 false alarms per domain using evaluation negatives. Frozen versus full misses were 102 versus 67 nominal and 176 versus 137 shifted. Shape alone had 129 shifted misses here. These evaluation-derived cutoffs must never serve as deployment thresholds.

Half-pixel misses fell from 46 to 36 nominal and 59 to 53 shifted out of 96 per domain. At 2 px under shift, misses rose from 11 to 13. The new detector still misses more than half of the thinnest shifted bridges. Next validate the new readout at earlier budgets with separate calibration and fresh grouped evaluation before claiming any acquisition savings. Independent real defect labels are still needed.

## Reproduction and records

Use the existing D drive CPU environment and prior frozen models, CNN and stopping banks. Generate a fresh sensitivity_v1 directory through the bank command. Never overwrite the policy lock.

    .cpu\Scripts\python.exe -m src.log_run src.sensitivity_diagnosis
    .cpu\Scripts\python.exe -m src.log_run src.sensitivity_bank
    .cpu\Scripts\python.exe -m src.log_run src.sensitivity_score --lock
    .cpu\Scripts\python.exe -m src.log_run src.sensitivity_score 91cc8386144d7bc7c05d11e6c9fa4ee6b36c13b2b5283ba2f4617b14764a3e07
    .cpu\Scripts\python.exe -m src.log_run tests

The digest above identifies this run. Verify the local lock digest on reproduction. outputs/sensitivity_diagnosis/original.csv holds the historical diagnostic counts. outputs/sensitivity_v1 holds feature banks, policy.json, per-case score archives, summary.csv, paired.csv and subgroups.csv. Models are refitted deterministically from fit features. Raw projections are regenerated from seeds. Generated artifacts remain local.
