# Connectivity-aware detection with interrupted-neck training

18 December 2026 · [Study protocol](neck_protocol.md) · [Calibration lock](neck_lock.json) · [Earlier shortcut diagnosis](material_controls.md)

**Decision.** Carry the combined detector forward as an experimental candidate alongside the frozen V3 comparator. The combined model rejects more central cuts, but false alarms remain common and transfer to unfamiliar interruption shapes is untested. Leave the original V3 decision and its closed holdout unchanged.

![Central-cut alarm rates at equal observed sensitivity and performance at locked thresholds](figures/neck.png)

## Experimental design

The protocol and initial implementation were recorded in fbee0fc before any scoring. Fresh nominal fitting keys 90000–90319 and calibration keys 91000–91119 preceded nominal 92000–92159 and shifted 93000–93159 evaluation. Each geometry generated open, connected, centrally interrupted, flank-deposit and shaved-bridge configurations at two photon levels. The [material generator](../src/material_bank.py) checks connectivity and integrated attenuation before analysis. Independent Poisson streams use (91901, key, flux, variant). Every method sees the same 15 uniform views, blur setting and frozen CNN. No prior holdout was read for fitting or scoring.

The 7,600 simulated scans comprise 3,200 fit, 1,200 calibration and 3,200 evaluation scans. Evaluation contains 320 independent scenes, 640 cases per shape and 1,280 true positives across both connected variants. All variants of a geometry stay together. Only central interruptions were used, including in the shifted domain. Geometry shift changes the bodies, orientation and pad clutter.

## What changed

1. **Path strength.** Sample a fitted strip at half-pixel spacing. Propagate maximum bottleneck intensity from the left column across four-neighbor paths. A continuous high-intensity route scores higher. Five related central-profile and contrast features complete the six image additions. The strip is estimated from the observation.
2. **Competing physical hypotheses.** For the nine connected gap/width templates, attenuate the estimated neck near its midpoint and reassign the removed template mass to nearby shoulders. Keep the three open templates unchanged. These are soft image templates, with no guarantee of binary disconnection after averaging. They use no simulator pose or true gap.
3. **Projection evidence.** For each of three neck widths, summarize image fit difference, Poisson negative log likelihood difference, median normalized count preference, its spread and positive fraction. With the six patch additions this gives 21 new features alongside the 26 previous ones.
4. **Hard negatives.** Refit the same boosted tree architecture (120 depth-two trees, minimum leaf 24, learning rate .05, seed 41904) with and without central cuts. Retain open and flank negatives and both connected positives. Each class receives half the total sample weight. Including cuts increases fitting observations from 2,560 to 3,200. The comparison changes example diversity and sample count together.

Templates initially lacked sufficient space for some mass transfers. Before fitting we expanded the redistribution region from 6 × 4 to 8 × 10 px half-extents. Generation of the shifted bank then stopped on another capacity failure. Before scoring, we added a 20 × 24 px fallback only when the normal region cannot hold the removed material. The complete fit, calibration and nominal banks never triggered this second failure and were retained. All shifted scenes were regenerated with the same keys. This is an implementation deviation on a development cohort. No case was dropped, and no weights or thresholds were changed after locking.

## Locked comparison

The operating rule chooses the highest score threshold attaining at least 80% sensitivity on the separate connected calibration examples. This target does not guarantee 80% sensitivity during evaluation. The previous detector is shown both with a new cutoff (primary comparator) and with the original cutoff. All rates in the table are percentages. Ranking gives half credit for ties within an intact/cut pair.

|Method|Cutoff|Sensitivity|Cut alarms|Open alarms|Flank alarms|Intact ranks higher|
|---|---:|---:|---:|---:|---:|---:|
|Original V3, unchanged|.46954|77.66|64.38|11.72|11.88|74.53|
|V3, recalibrated|.58827|70.94|59.38|6.56|8.59|74.53|
|Refit, previous features|.60273|71.88|61.72|7.66|8.44|70.86|
|New features only|.65083|72.19|58.91|7.97|7.81|79.22|
|Hard negatives only|.51761|72.50|56.41|7.81|7.50|74.22|
|Combined|.44619|75.86|45.78|11.09|11.25|81.88|

**Primary result.** Cut alarms fell from 380 to 293 of 640, a change of −13.59 percentage points [−18.28, −9.06] against recalibrated V3. Sensitivity increased by 4.92 points [2.11, 7.73]. Ordinary open alarms increased by 4.53 points [2.34, 6.72] and flank alarms by 2.66 [0.63, 4.84]. Compared with unchanged V3, sensitivity instead fell by 1.80 points. Intervals use 5,000 paired whole-scene bootstrap draws stratified by domain, seed 91902, conditional on the fitted models and cutoffs. Secondary contrasts are exploratory.

|Domain|Combined sensitivity|Recalibrated V3 cut alarms|Combined cut alarms|Cut alarm change, points [95% interval]|
|---|---:|---:|---:|---:|
|Nominal|82.34%|66.25%|55.31%|−10.94 [−17.50, −4.38]|
|Shifted|69.38%|52.50%|36.25%|−16.25 [−22.81, −10.00]|

The lower shifted cut alarm rate coincides with lower sensitivity. For half-pixel necks the combined model detected only 25% of shifted connected examples. Its paired ranking there was 53.13%. A low alarm rate alone is a poor measure of connectivity recognition.

## Descriptive matched-sensitivity comparison

Using evaluation labels only to locate the pooled 80% sensitivity point, cut alarm rates were 67.97% for V3, 69.06% for the refit baseline, 64.84% with new features only, 68.75% with hard negatives only and 51.25% for both. This is 435 versus 328 alarms out of 640 for V3 versus combined. Ordinary open alarms were 13.13% versus 13.91%. The combined advantage survives this threshold check. Never deploy these evaluation-derived cutoffs. ROC intervals in the export condition on the empirical thresholds and omit threshold estimation uncertainty.

The result is consistent with better use of local morphology and measurement evidence. The fitted templates and generator both assume central interruption, so an intervention-specific shortcut remains possible. Path strength does not establish electrical continuity. Next keep the trained candidate fixed and vary interruption location, shape and compensation independently on new keys.

## Reproduction

Use the existing D-drive CPU environment, prior fitting banks and locked image checkpoint. Generate in an absent outputs/neck_v2 directory. If interrupted, --resume reuses complete banks after layout and key checks. Only load a trusted local model bundle with its verified digest.

    .cpu\Scripts\python.exe -m src.log_run src.neck_bank
    .cpu\Scripts\python.exe -m src.log_run src.neck_score --train
    .cpu\Scripts\python.exe -m src.log_run src.neck_score 2a7428786ee80b1bec719512eaab85927fbaf452663dbcea3fafa7d2c34e92ee
    .cpu\Scripts\python.exe -m src.log_run src.neck_live 2a7428786ee80b1bec719512eaab85927fbaf452663dbcea3fafa7d2c34e92ee
    .cpu\Scripts\python.exe -m src.log_run tests

The example digest identifies this run. Check the generated digest for a fresh reproduction. The live interface accepts exactly 15 count columns and returns a model score and decision. All 60 sampled live traces matched the batch scores to absolute tolerance 1e-10. The bundle, features and individual decisions stay local.

[Summary](results/neck-summary.csv) · [Paired comparisons](results/neck-contrasts.csv) · [Width and flux](results/neck-strata.csv) · [Feature code](../src/neck_bank.py) · [Training](../src/neck_score.py) · [Inference](../src/neck_live.py)

Run python -m src.neck_plot to regenerate the figure from the committed aggregate table.
