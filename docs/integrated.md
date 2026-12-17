# End-to-end adaptive bridge inspection

17 December 2026. The improved readout now controls stopping at each measurement checkpoint. At 95% confidence it used about 20 simulated views. Earlier decisions occasionally changed which shifted defects were missed. Angle adaptation still lacks a clear advantage over equal-rule controls.

## Design

* Follow the [sensitivity study](sensitivity.md) and [acquisition protocol](adaptive.md). Keep the 15 initial views and the original physics selector. For each acquired prefix recompute the projected signature features using only purchased counts. Keep the initial CNN reconstruction, template library and saddle features fixed. The detector controls stopping. The selector updates template weights from observed counts.
* Reproduce keys 50000–50399 for fitting and 51000–51159 for threshold calibration. Verify the old policy hash and 25-view features against the previous bank. Collecting columns in acquisition order changed floating-point summation (maximum observed fitting discrepancy 1.82e-12). Require absolute tolerance 1e-10 and identical float32 tree inputs. Verify the original final threshold exactly.
* Fit the same 26-feature boosted detector separately at 15, 16, 17, 18, 20 and 25 views on adaptive paths. At 15 views the cumulative increment is zero. Calibrate each raw decision threshold to at most 40/320 negative alarms on nominal calibration data. Fit positive temperatures by log loss on separate nominal keys 60000–60159. Freeze before evaluation. All arms share adaptive-trained models, thresholds and temperatures. This comparison can favor the adaptive arm.
* Use the raw threshold for the bridge call and the temperature-scaled probability of that specific call for confidence. Stop on first crossing of 95% (primary), also test 90% and 99%. Cap at 25. Never assume the final measurement is ground truth.
* Evaluate nominal 61000–61239 and shifted 62000–62239 from the [geometry shift protocol](stopping.md). Each has 240 scenes with two photon levels and both twins, 480 bridges and 480 negatives. Same counts for all arms, one random sequence per case. Paired 95% intervals resample whole scenes 5,000 times (51901), conditional on fitted models. Multiple exploratory comparisons are unadjusted. View counts are simulated exposures, without scanner motion, dose or wall-time modeling.

## Primary results

|Domain|Mean views|Early exits|Early errors|Misses|Alarms|Sensitivity|Specificity|Brier|10-bin ECE|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Nominal|19.755|513|4|88|61|81.67%|87.29%|.1006|.0295|
|Shift|19.456|544|25|106|75|77.92%|84.38%|.1351|.0842|

Relative to 25 views, mean savings were 5.245 [4.770, 5.739] nominal and 5.544 [5.082, 6.024] shifted, or 21.0% and 22.2%. Nominal decisions were identical. Five shifted decisions changed. One new miss and one repaired miss gave a net miss change of zero [−3, 3]. Three false alarms were removed. A zero observed change does not bound future risk. Of 96 half-pixel bridges per domain, 58 and 54 were missed. Shifted false-alarm rate reached 15.63%, above the calibration target.

|Adaptive confidence|Nominal views / misses / alarms|Shift views / misses / alarms|New misses vs own full, nominal / shift|
|---|---|---|---|
|90%|18.646 / 88 / 61|18.069 / 109 / 71|1 / 4|
|95%|19.755 / 88 / 61|19.456 / 106 / 75|0 / 1|
|99%|23.356 / 88 / 61|23.714 / 106 / 78|0 / 0|
|Full|25 / 88 / 61|25 / 106 / 78|—|

## Same-case controls

|Method|Nominal views / misses / alarms|Shift views / misses / alarms|
|---|---|---|
|Earlier three-feature full detector|25 / 114 / 54|25 / 124 / 83|
|Improved initial detector|15 / 88 / 51|15 / 125 / 59|
|Uniform 95%|19.751 / 100 / 47|19.482 / 126 / 62|
|Random 95%|19.751 / 88 / 53|19.552 / 117 / 64|
|Static physics 95%|19.769 / 93 / 57|19.450 / 105 / 81|
|Adaptive 95%|19.755 / 88 / 61|19.456 / 106 / 75|

Versus the previous calibrated three-feature full detector on the same adaptive paths, integrated misses changed by −26 [−39, −14] nominal and −18 [−31, −5] shifted. Alarm changes were +7 [−4, 18] and −8 [−19, 3]. These comparisons combine model and stopping effects. Against uniform, random and static at 95%, all total-error difference intervals include zero.

A post hoc 15-view check found equal nominal misses and 10 extra alarms with integration. Under shift integration prevented 19 net misses [8, 31] at the cost of 16 extra alarms [6, 26]. Total-error changes were +10 [−6, 27] and −3 [−18, 12]. Extra views are hard to justify on nominal accuracy alone. Compare miss costs and resource constraints before selecting a policy. Use independent validation for any subsequent selection. No physical scanner or real defect labels were tested.

## Reproduction and live use

Use the prior sensitivity artifacts, CNN and project CPU environment on D. Start with an absent outputs/integrated_v1 directory. The lock command refuses overwrite.

    .cpu\Scripts\python.exe -m src.log_run src.integrated_bank
    .cpu\Scripts\python.exe -m src.log_run src.integrated
    .cpu\Scripts\python.exe -m src.log_run src.integrated_score 74289cecae1582fbcc2e7b8f33876738dad34fd0fea4fd5c069e9dbbe8819756
    .cpu\Scripts\python.exe -m src.log_run tests

The supplied hash identifies this run. Verify the new lock digest when reproducing. The local directory holds keyed feature and angle banks, policy.json, scores, summary.csv (level 0 means full), legacy.csv, paired.csv and checkpoints.csv. The lock checks deterministic refits against calibration outputs.

For a simulated live case, load network() from src.integrated_bank and models, record = locked(digest) from src.integrated. Call inspect(read, flux, blur, net, models, record). Supply a callable returning a 128-bin count vector for a requested angle index. The result contains checkpoint history (views, bridge call, scaled bridge probability) and requested indices. The initial 15 columns are cached for reconstruction. Evaluation used full trajectories for comparison and independently regenerated first, middle and last scenes per group for 96 live checks across arms and cases. Requested indices, stopping budgets and final calls matched. Tests perturb hidden columns at every checkpoint and check unique reads.
