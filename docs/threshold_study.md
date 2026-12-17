# Threshold-only decisions versus additional measurements

18 December 2026 · [Protocol](threshold_protocol.md) · [Cutoff lock](threshold_lock.json) · [Summary table](results/threshold-summary.csv) · [Paired contrasts](results/threshold-paired.csv)

**The primary criterion was met.** With a cutoff fitted only on separate calibration scenes, the original 15-view detector had lower decision loss than 25 adaptive views given the same recalibration: **−0.032 [−0.056, −0.008]** pooled. The prespecified non-inferiority margin was 0.05. The upper limit is below zero, which also supports superiority on this simulator family. Most of the earlier benefit of extra measurements was a decision-threshold effect. Extra photons and angle choice did not reliably change loss.

## Integrity record

* Protocol and code were committed in bd06f4e before any scene existed. Calibration scenes were generated in run 20261217T193057810815Z and cutoffs locked in 20261217T193245076376Z (lock SHA-256 0dbb84bc…7c01bae).
* The lock was committed in 61df318 before test generation (20261217T193251287520Z). Test scoring ran once, 20261217T193629720039Z.
* No model was refitted. The integrated V3 models (74289cec…8819756) produced every score. Domain labels were not used to choose cutoffs at inference. Calibration pooled both domains in equal numbers.
* Test keys 121000–121399 and 122000–122399 give 400 independent scene clusters per domain, 1,600 cases per domain and arm, half connected.

## Calibration

The recalibrated rule picks the highest raw score cutoff minimizing 5 × misses + false alarms on calibration scenes. Fitted cutoffs were −2.23 (scout), −2.52 (concentrated), −2.35 (repeat) and −1.57 (adaptive). The locked V3 cutoffs are near −0.12 because they target at most 12.5% false alarms. The new cutoffs therefore express the stated cost of a miss. They do not invent new information.

## Results

Decision loss is (5 × misses + false alarms) per case. Intervals use 5,000 paired whole-scene draws within domain (seed 121903).

|Contrast (A minus B)|Nominal|Shift|Pooled [95% interval]|
|---|---:|---:|---:|
|**Primary**: recalibrated scout − recalibrated adaptive|+.021|−.085|**−.032 [−.056, −.008]**|
|Decision rule: recalibrated − locked scout|−.179|−.450|−.314 [−.368, −.258]|
|Practical: recalibrated scout − locked adaptive|−.192|−.395|−.293 [−.350, −.240]|
|Photons: recalibrated concentrated − recalibrated scout|+.018|−.022|−.002 [−.022, +.018]|
|Angles: recalibrated adaptive − recalibrated repeat|−.081|+.038|−.022 [−.046, +.003]|

|Domain|Arm and rule|Misses / 800|Alarms / 800|Sensitivity|Specificity|Half-pixel found|
|---|---|---:|---:|---:|---:|---:|
|Nominal|Scout, locked|130|106|83.8%|86.8%|83/160|
|Nominal|Scout, recalibrated|13|405|98.4%|49.4%|147/160|
|Nominal|Adaptive, recalibrated|22|326|97.3%|59.3%|140/160|
|Shift|Scout, locked|219|82|72.6%|89.8%|46/160|
|Shift|Scout, recalibrated|37|272|95.4%|66.0%|126/160|
|Shift|Adaptive, recalibrated|62|283|92.3%|64.6%|115/160|

All arms, rules and flux strata are in the summary table.

## Interpretation

1. **The threshold dominated.** Moving the locked 15-view cutoff to the cost-weighted operating point reduced loss by 0.31 per case, about ten times any acquisition effect. Missed bridges fell from 349 to 50 across both domains, and half-pixel detections rose from 129 to 273 of 320.
2. **New information did not pay at this operating point.** Under shift the 15-view rule beat 25 adaptive views. Nominally adaptive was slightly better (+.021 [−.005, +.046]), within the margin. Photons and angle choice gave no pooled effect. Adaptive angles beat repeats nominally but not under shift, so angle selection does not transfer.
3. **The cost is false alarms.** Recalibrated 15-view specificity was 49.4% nominal and 66.0% shifted. That is the trade the assumed 5:1 miss cost asks for. It suits a screen followed by human or secondary review, not an automatic final call. A lower miss cost or low defect prevalence would favor a stricter cutoff. Those scenarios were not tested and require recalibration on their own terms.

## Limits

The miss cost, balanced prevalence and view price are assumptions. Results hold for this 2D simulator, projector and geometry shift. The 25-view model was trained on adaptive paths only, so repeat inputs are out of distribution. No physical scans or measured defects were involved. These conclusions concern decisions, not connectivity: the [material controls](material_controls.md) still show that cut necks are often called bridges. Retire keys 120000–122399.

## Reproduction

From D:\UF IP with the integrated lock available, using fresh output folders:

    .cpu\Scripts\python.exe -m src.log_run src.threshold_bank calibration
    .cpu\Scripts\python.exe -m src.log_run src.threshold_score --lock
    .cpu\Scripts\python.exe -m src.log_run src.threshold_bank test
    .cpu\Scripts\python.exe -m src.log_run src.threshold_score 0dbb84bce98feab2b026a0e9b094cf36bf144997a47d376119a888fe47c01bae
    python tools/check_results.py

A reproduction regenerates the same scenes. It is not a new independent test.
