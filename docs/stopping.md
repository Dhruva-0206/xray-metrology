# Adaptive stopping under geometry shift

17 December 2026. Fresh synthetic robustness study following the [matched acquisition study](adaptive.md). The 95% confidence rule saved views and reproduced all 25-view calls here. Some confident calls were wrong. Temperature scaling reduced early exits and did not consistently improve calibration.

## Design and isolation

* Freeze the seed-42 checkpoint and six existing readouts (models.json SHA-256 ff6387db930e8684e6c23549498126256bfe99e986acce0920bb7049abd4f858). Generate disjoint development keys 40000–40159 for nominal calibration, 41000–41239 for nominal evaluation and 42000–42239 for shift. Each geometry includes both open and connected twins at 2,000 and 20,000 photons per bin per view. Evaluation has 960 cases per domain including 480 bridges. These are synthetic stress tests, separate from V2 holdouts.
* Shift absolute joint angle from ≤18° to 27–45°, change shape exponent from 1.8–2.6 to 3.6 and replace round neighboring pads with rectangular ones. These changes occur jointly. Blur and photon levels retain their original range. No real scanner transfer is implied.
* Each case shares its Poisson bank (41901, key, flux, slot) across adaptive, uniform, random and static physics arms. Use one random path per case (41902, key, case) in this robustness check. The previous angle study averaged ten. Store full paths for counterfactual comparisons. Each checkpoint uses only acquired counts.
* On 640 calibration cases minimize binary log loss over temperatures 0.1 to 10 separately for each arm and checkpoint, pooling both fluxes. Divide log odds by the fitted positive scalar, preserving the 0.5 class threshold. Lock temperatures before scoring. Evaluate raw and scaled confidence at 90%, 95% (existing primary rule) and 99%. Stop at the first crossing on either side at 15, 16, 17, 18 or 20 views, otherwise take 25. No threshold chosen from evaluation results.
* Compare to each case's own 25-view decision and separately to simulator truth. ECE is the count-weighted absolute gap between mean predicted bridge probability and bridge fraction within ten equal-width bins. Brier is mean squared probability error. Lower is better. Use 5,000 paired whole-scene bootstrap resamples (41903) preserving twins and fluxes. Intervals are exploratory and conditional on fitted models. Zero observed changes gives a degenerate bootstrap interval, not an upper bound on future risk.

## Adaptive results at 95% confidence

|Domain|Scaling|Mean views|Saved vs 25|Early exits|Early errors (misses)|Brier|ECE|Log loss|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|Nominal|Raw|21.345|14.6%|354|3 (3)|.1123|.0308|.3408|
|Nominal|Scaled|21.645|13.4%|328|1 (1)|.1127|.0338|.3436|
|Shift|Raw|21.629|13.5%|328|5 (4)|.1338|.0592|.4061|
|Shift|Scaled|22.020|11.9%|292|3 (3)|.1327|.0629|.4020|

Scaled mean views saved were 3.355 (95% interval 2.957–3.749) nominal and 2.980 (2.584–3.378) shifted. All adaptive confidence settings reproduced full calls. Full scans still missed 104/480 nominal bridges and 95/480 shifted bridges, with 60 and 92 false alarms respectively. Initial 15-view calls alone differed from full calls in 38 and 27 cases. The stopped rule avoided those flips in this sample. Fewer early errors after scaling reflect delayed decisions, with unchanged final error counts.

At fixed 25 views nominal ECE changed .0303 → .0335 and shifted ECE .0593 → .0633. Scaling did not fix reliability. Keep the raw comparator. A threshold of .95 does not guarantee a 5% error rate.

## Sensitivity

|Adaptive scaled threshold|Nominal views / early errors|Shifted views / early errors|
|---|---:|---:|
|90%|20.649 / 6|20.739 / 15|
|95%|21.645 / 1|22.020 / 3|
|99%|22.954 / 0|23.281 / 0|

At scaled 95%, low/high photon means were 22.533/20.756 views nominal and 22.890/21.150 shifted. Corresponding ECE values were .0572/.0371 and .0835/.0621. All four early errors came from the higher photon setting.

|Scaled 95% strategy|Nominal mean views|Shift mean views|Nominal misses / alarms|Shift misses / alarms|
|---|---:|---:|---:|---:|
|Adaptive|21.645|22.020|104 / 60|95 / 92|
|Uniform|21.676|22.031|112 / 46|111 / 88|
|Random|21.659|22.058|103 / 53|107 / 89|
|Static|21.645|22.016|103 / 55|95 / 93|

Every arm preserved its own full decisions at scaled 95%. Exposure savings appear to come from stopping, with no clear unique advantage from angle adaptation. Counts measure simulated views, not dose or elapsed scanner time. Next isolate false negatives by gap, neck width and noise on development data before designing a separate confirmatory test. Do not use these cohorts for future independent claims.

## Reproduction

Use the prior models.json and frozen CNN in D:\UF IP. Generation requires a fresh outputs/stopping_v1 directory and creates it. Calibration refuses to overwrite an existing lock.

    .cpu\Scripts\python.exe -m src.log_run src.stopping_bank
    .cpu\Scripts\python.exe -m src.log_run src.stopping_score --calibrate
    .cpu\Scripts\python.exe -m src.log_run src.stopping_score bc729358e83f7334ef6d4260c0c9d719c236ba12a31d757484dd0439e764a824
    .cpu\Scripts\python.exe -m src.log_run tests

The third command uses this run's lock SHA-256. For a fresh reproduction check the new digest from the calibration log before evaluation. Local files include calibration.npz, nominal.npz, shift.npz (keyed paths and labels), temperatures.json, summary.csv and checkpoints.csv. Use online_halt with the arm-specific temperatures and initial image preference as the replay callback. Scoring checks first-crossing parity for all 7,680 scaled 95% evaluation traces.
