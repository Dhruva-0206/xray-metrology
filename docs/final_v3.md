# Final V3 independent synthetic evaluation

17 December 2026. **The primary comparison is inconclusive.** The frozen 15-view method had lower estimated pooled cost than adaptive 95% stopping. The paired 95% interval crossed zero. No superiority or equivalence claim follows. These results close this synthetic holdout.

## Evaluation integrity

The [selection](acquisition_selection.json) was fixed at 584fe4b. Local Git commit 47d8685 recorded the [protocol](final_v3_protocol.md) and generator before generation. Both protocol and results were pushed together after evaluation. This is an internal time-ordered record, not an external preregistration. No changes to the detector, thresholds, policy choice or endpoints followed scoring.

Generated 400 nominal and 400 shifted geometries with disjoint keys 70000–70399 and 71000–71399. Each contributes matched open and connected twins at both photon levels. There are 3,200 cases and 800 independent scene clusters. Each domain has 800 positives and 800 negatives. All cases were retained. The [geometry shift](stopping.md) simultaneously changes orientation, shape and surrounding pads. Independence concerns simulation draws within the existing benchmark family. No additional physical boards or independently measured defects were evaluated.

The integrated lock, past calibration outputs and CNN hash were checked before generation. The original models were reconstructed deterministically using historical inputs alone. The frozen [15-view method](acquisition_cost.md) uses a 0.4695430942 call threshold with no confidence-based extension. Initial features matched across all four acquisition arms. All 24 scheduled live checks used exactly the 15 allowed indices and reproduced the stored calls. Complete counterfactual trajectories supply comparator measurements only.

## Primary endpoint

Mean loss per case equals five times the missed-bridge count plus false alarms, divided by the number of cases, plus 0.01 per mean exposure beyond 15. Prevalence is balanced and domain weights equal. These are assumed costs. Negative differences favor 15 views. Percentile intervals use 5,000 paired whole-scene draws within domain, seed 71901, conditional on fitted models. Only the pooled adaptive 95% comparison is primary.

|Domain|15 views|Adaptive 95%|Difference [95% interval]|
|---|---:|---:|---:|
|Nominal|.4375|.5158|−.0783 [−.1293, −.0287]|
|Shifted|.7400|.7034|+.0366 [−.0110, +.0866]|
|Pooled|.5888|.6096|−.0208 [−.0553, +.0140]|

Pooled 15-view cost differences against adaptive 90% and full adaptive 25 views were −.0070 [−.0407, +.0273] and −.0741 [−.1091, −.0397]. Across the fixed 210-point price, prevalence and miss-cost grid, initial 15 had lower estimated cost than adaptive 95% in 195 scenarios. Grid counts depend on the selected scenarios and are not probabilities. No policies were reselected.

## Detection and exposure

|Domain and policy|Mean views|Misses|Alarms|Sensitivity|Specificity|
|---|---:|---:|---:|---:|---:|
|Nominal 15|15.00|115|125|85.63%|84.38%|
|Nominal adaptive 90%|18.71|124|122|84.50%|84.75%|
|Nominal adaptive 95%|19.76|125|124|84.38%|84.50%|
|Nominal adaptive 25|25.00|125|124|84.38%|84.50%|
|Shifted 15|15.00|221|79|72.38%|90.13%|
|Shifted adaptive 90%|18.20|187|119|76.63%|85.13%|
|Shifted adaptive 95%|19.52|186|123|76.75%|84.63%|
|Shifted adaptive 25|25.00|185|127|76.88%|84.13%|

Pooled frozen sensitivity was 79.00% [76.50%, 81.50%] and specificity 87.25% [85.13%, 89.31%]. Nominal sensitivity was 85.63% [82.75%, 88.50%] versus 72.38% [68.50%, 76.50%] under shift. The fixed scan used 40% fewer views than 25 and averaged 4.64 fewer views than adaptive 95%. These simulated exposure counts do not measure physical dose, scan time or computational burden.

Under shift, adaptive 95% prevented 35 net misses while adding 44 alarms. Relative to adaptive 95%, frozen sensitivity changed by −4.38 percentage points [−6.38, −2.50] and specificity by +5.50 points [+3.88, +7.25]. Nominally, 15 views avoided 10 net misses and added one alarm. Secondary intervals are descriptive and unadjusted for multiplicity.

|Frozen detector|ROC AUC|Brier|10-bin ECE|Misses at 2k / 20k|Alarms at 2k / 20k|
|---|---:|---:|---:|---:|---:|
|Nominal|.9380|.1021|.0248|56 / 59|77 / 48|
|Shifted|.9178|.1339|.0895|118 / 103|35 / 44|

There are 400 positives and 400 negatives per flux per domain. Probability reliability deteriorated under shift despite high ROC AUC. The nominal false-alarm rate of 15.63% exceeds the historical 12.5% calibration target.

## Thin bridges

Each cell uses 160 positive cases from 80 scene clusters. Width is a synthetic neck parameter in pixels.

|Width|Nominal detected|Shifted detected|
|---|---:|---:|
|0.5|81/160 (50.63%)|47/160 (29.38%)|
|1|137/160 (85.63%)|108/160 (67.50%)|
|2|150/160 (93.75%)|125/160 (78.13%)|
|3|158/160 (98.75%)|140/160 (87.50%)|
|5|159/160 (99.38%)|159/160 (99.38%)|

Half-pixel sensitivity intervals were 41.86–59.38% nominal and 21.25–38.13% shifted. These bridges accounted for 192 of 336 pooled misses. Adaptive 95% missed 91 instead of 113 shifted half-pixel bridges, still more than half. The current evidence cannot support reliable subpixel defect screening or production deployment.

## Reproduction and retirement

From D:\UF IP with prior locked artifacts available, use a fresh output directory for exact reproduction. Generation refuses overwrite. Reproduction is not a new independent test.

    .cpu\Scripts\python.exe -m src.log_run tests
    .cpu\Scripts\python.exe -m src.log_run src.final_v3_bank
    .cpu\Scripts\python.exe -m src.log_run src.final_v3_score
    .cpu\Scripts\python.exe -m src.log_run src.final_v3_plot

Local outputs/final_v3 includes keyed feature, angle and truth arrays, score archives, manifest.json, summary.csv (66 domain-policy rows), strata.csv, intervals.csv, paired.csv, grid.csv and results.png. All 66 reference costs were independently recomputed from raw counts and exposure means. No source images, model weights or case arrays enter Git.

Original bank SHA-256 digests

- Nominal `8e6bfa78c031c44a4fcd37c514025b411ece61656205a7ff698fdda55e20df34`
- Shifted `8a593f71f9874f0ea8d5943c24ba6cd3eef16cc77cb44903eb5e5eb419d1e545`

Retire these keys from future independent studies. Any newly tuned detector needs fresh confirmation. Physical validation requires separate labeled measurements.
