# Transfer to unseen interruption geometries

18 December 2026 · [Locked protocol](unseen_protocol.md) · [Previous training study](neck_study.md) · [Prior model record](neck_lock.json)

**Verdict.** The combined detector reduced false alarms on the prespecified mixture of unfamiliar interruptions relative to recalibrated V3. Sensitivity also fell. The simpler hard-negative model had a slightly better operating point on both measures. These data do not support a general connectivity claim or replacement of the frozen detector.

![Representative interrupted joints and two model false-alarm rates for each shape](figures/unseen.png)

The images use the same nominal phantom (key 100024) with material redistributed locally. Percentages pool both redistribution modes. Only the four rightmost columns contribute to the primary endpoint.

## Isolation and design

Protocol commit 0e259ef preceded generation and scoring. The experiment used the existing CNN, the five saved classifiers and fixed thresholds from the [development lock](neck_lock.json). No training, threshold fitting, temperature fitting or model selection occurred. The loader replayed historical calibration predictions solely to verify their digest. The earlier .46954 V3 cutoff is a separate control. The primary comparator is the same V3 model at its previously calibrated .58827 cutoff, versus the combined model at .44619.

* 150 nominal keys 100000–100149 and 150 shifted keys 101000–101149. Five cycles per domain cover each of the three parent gap bands above 1.5 px, five bridge widths and two blur levels. The smallest gap band was excluded by design. The prior study used a different mix of gaps.
* Each geometry contributed two photon counts and 15 configurations, giving 9,000 scans. The 300 geometries are the independent units. Every model read identical observations with 15 fixed projections. The shift changes orientation, joint shapes and pad clutter together.
* Keep the five familiar [material configurations](material_controls.md), including the original central cut. Add a straight center control and four previously unseen geometries. For each new design use either local or distant flank redistribution of the missing material. The five new designs share a nominal total axial slit width of .75 px. Equal axial width does not imply equal removed area or visibility after projection.
* The offset cut moves by ±20% of the parent gap. The oblique cut has slope .35 with clipped displacement. The wavy cut uses a random phase and angular frequency 2 radians per pixel. Displacement for the latter two is bounded by the smaller of .5 px and 20% of the gap. The double cut uses two .375 px slits at ±25% of the gap.
* All cases passed checks for unchanged original joint bodies, nonempty material removal, exact integrated attenuation equal to the connected parent after pooling, and no eight-neighbor path between joints on the 8× grid. Closed paths describe simulated material geometry only. There is no electrical measurement.

## Locked results

Each model sees 4,800 new interrupted examples (four shapes × two locations for replacement material × two photon levels × 300 scenes). Sensitivity uses 1,200 connected examples (intact and shaved). The same intact score is reused for each within-scene comparison at that flux. Ties count half.

|Detector|Unseen cut false alarms|Connected sensitivity|Intact ranks above cut|
|---|---:|---:|---:|
|V3 original cutoff|74.83%|80.75%|67.57%|
|V3 recalibrated, primary control|71.17%|77.25%|67.57%|
|Refit baseline|71.40%|77.58%|61.86%|
|New features only|71.08%|77.17%|65.19%|
|Hard negatives only|66.02%|75.25%|71.40%|
|Combined|67.31%|74.67%|73.34%|

**Primary contrast.** Combined minus recalibrated V3 was −3.85 percentage points [−6.23, −1.40], or 3,231 versus 3,416 false alarms. The 95% percentile interval uses 5,000 paired whole-scene bootstrap draws within domain, seed 101903. Positive sensitivity changed by −2.58 points [−5.08, −0.08], or 896 versus 927 detections. There was no matched-sensitivity adjustment on the evaluation set. The 80% development target did not transfer. Secondary intervals are descriptive, unadjusted and conditional on the trained models.

|Domain|V3 cut alarms|Combined cut alarms|Difference in points [95% interval]|V3 → combined sensitivity|
|---|---:|---:|---:|---:|
|Nominal|81.21%|75.79%|−5.42 [−8.46, −2.46]|85.83% → 80.83%|
|Shifted|61.13%|58.83%|−2.29 [−6.08, +1.46]|68.67% → 68.50%|

The shifted difference is inconclusive. Lower shifted false alarms coexist with poorer detection. The combined model ranked intact above disconnected more often than recalibrated V3, a gain of 5.77 points [3.22, 8.36]. This compares scores of matched pairs and does not guarantee correct calls on unknown parts.

## What transferred?

|Shape|V3 cut alarms|Combined cut alarms|Difference in points [95% interval]|
|---|---:|---:|---:|
|Straight center, width control|69.83%|64.25%|−5.58 [−8.75, −2.33]|
|Offset|71.00%|69.58%|−1.42 [−4.08, +1.33]|
|Oblique|70.92%|64.42%|−6.50 [−9.75, −3.25]|
|Wavy|70.75%|64.83%|−5.92 [−9.00, −2.83]|
|Double|72.00%|70.42%|−1.58 [−4.08, +0.83]|

* **Width matters.** On the same parent scenes the familiar central intervention had 39.50% combined alarms. With the narrower .75 px centered control and local redistribution this rose to 68.33%. The familiar cut spans 1.2–1.5 px here. The interventions also differ in redistribution priority, removed material and noise. The change cannot be attributed to width alone. The new shapes averaged 3.06 points [1.23, 4.94] above the width-matched center control.
* **Placement matters.** Unseen alarms were 69.58% with local and 65.04% with flank replacement. Across the two flux levels combined alarms were 68.02% and 66.71%. See the stratified tables for the individual cuts.
* **Thin cases remain difficult.** At .5 px parent neck width, combined sensitivity was only 20%, with paired ranking 53.54%. At 3 px sensitivity reached 97.50%, but 90.94% of the corresponding disconnected controls were called positive. The model often sees a substantial neck without resolving the slit.
* **No clear benefit over hard-negative training alone.** Combined minus hard-only changed false alarms by +1.29 points [−1.00, +3.60] and sensitivity by −0.58 [−3.00, +1.83]. Neither result establishes superiority. Keep both models fixed for later comparisons.

## Reproduction and artifacts

Use the existing trusted D-drive model bundle, earlier calibration bank and CNN. The [generator](../src/unseen_bank.py) verifies the same [lock](neck_lock.json) as the [scorer](../src/unseen_score.py). Its SHA-256 is 2a7428786ee80b1bec719512eaab85927fbaf452663dbcea3fafa7d2c34e92ee. The detector bundle digest is 127505b933869cbe27edd965b13f2f304b054232c0d42092c2eb9576c16dc3a2. Both matched before and after scoring. Do not rerun training for this comparison.

    .cpu\Scripts\python.exe -m src.log_run src.unseen_bank
    .cpu\Scripts\python.exe -m src.log_run src.unseen_score
    .cpu\Scripts\python.exe -m src.log_run tests
    .cpu\Scripts\python.exe -m src.log_run src.unseen_plot

Bank creation requires an absent outputs/unseen_v1 directory. If banks already exist, start at scoring. The figure uses the committed aggregate summary and one regenerated phantom. Source arrays, decisions and checks.csv stay local. Live replay on first, middle and last scene in each domain checked 180 calls, exact read indices and score equality to tolerance 1e−10. No cases were discarded. The comparison is limited to this simulation family. Retire both key ranges. Next separate extra angular evidence from photon budget under matched total incident photons.

[Aggregate scores](results/unseen-summary.csv) · [Paired intervals](results/unseen-paired.csv) · [Width and flux tables](results/unseen-strata.csv)
