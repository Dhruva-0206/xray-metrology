# Uncertainty-aware gap correction on PCB9

17 December 2026. The learned correction reduced average error on matched pairs. Review ranking did not protect the upper tail and layer 4 lost every reference edge before correction.

## Reproduction

Use the [depth study](depth.md) environment and original tune/query caches. Run from D:\UF IP in PowerShell.

    .\sam3_gpu.ps1 -Strip
    .cpu\Scripts\python.exe -m src.log_run src.correction
    .cpu\Scripts\python.exe -m src.log_run tests

The offline GPU runner reuses strip tiles under outputs/localize_v1/negative_v1. Use a fresh cache after protocol changes. The initial GPU log is outputs/localize_v1/strip.log. Local outputs under outputs/correction_v1 include edges.csv and summary.csv. Empty truth fields are unmatched proposals. Edge indices address selected disks within an image.

## Spatial transfer protocol

* Fit intensity selection on the prior tune region. Repurpose the previously studied query region as development data for correction using 305 matched intensity-selected edges. Keep the V2 locks intact.
* Choose the unused strip [736,864) × [992,1632) using annotation locations for feasibility. It abuts the old query window. Reflect padding stays inside each crop. Run 30 tiles across six images with the same three one-shot orders, cutoffs, matching, margins and graph as the [hybrid study](hybrid.md). No SAM retraining. This is spatial development evidence from one board.
* Concatenate endpoint means and absolute differences for the six prior features, mean refined equivalent radius, refined minus disk gap and its magnitude. Fit standardized ridge regression (alpha 10) for signed disk error and both absolute errors. No depth ID or coordinates as features.
* Subtract predicted signed error from the disk gap. Compare against subtracting mean development bias (1.278 px), each raw method and choosing the lower predicted absolute loss (disk on ties). Boundary selection and signed correction are separate policies. Of 24 proposals, 12 chose refinement.
* Rank proposals by the nonnegative minimum predicted absolute loss plus the population standard deviation of signed predictions across three refits, each omitting one layer group (14/33, 24, 15/18). This heuristic combines selection risk and model instability. It has no probability calibration. Compare against absolute disk/refinement disagreement. Defer floor(N/5) across the batch with stable input-order ties. Predict before attaching strip labels. Assume no improvement from review.

## Strip results

35 annotated edges, 24 proposals, 23 matched. Errors are in pixels on the same 23 edges against projected polygon clearance.

|Method|Bias|MAE|90th absolute error|
|---|---:|---:|---:|
|Disk|+1.512|1.670|3.898|
|Refined|+1.439|1.445|2.799|
|Constant correction|+0.234|1.241|2.737|
|Predicted boundary choice|+1.032|1.132|2.143|
|Learned signed correction|+0.161|1.015|1.957|

|Image|Matched / reference|Proposals|Constant MAE|Learned MAE|
|---|---:|---:|---:|---:|
|14|10/10|10|1.056|1.306|
|15|0/6|1|—|—|
|18|0/6|0|—|—|
|24|3/3|3|1.201|0.435|
|33|10/10|10|1.437|0.899|
|41|0/0|0|—|—|

Learned correction reduced MAE by 39.2% versus disks and 18.2% versus constant correction, but lost to constant correction on image 14. Images 14 and 33 supply 20 of 23 matches and repeat nearby sites. Both layer-4 images lost every reference edge. No conclusions about errors on missed pairs, physical dimensions or bridge detection follow.

## Review tradeoff

Both rankings deferred four matched proposals and retained the unmatched one. Coverage fell from 23/35 (65.7%) to 19/35 (54.3%). For signed correction, risk ranking reduced retained MAE to 0.957 versus 1.023 for disagreement and 1.015 without review. Both raised the 90th absolute error to 2.040. For boundary choice the corresponding MAEs were 1.005, 1.211 and 1.132. Deferred edges remain unresolved.

Next isolate layer-4 candidate loss before using these scores for acquisition. Compare correction-specific uncertainty with random and disagreement review under equal budgets on fresh grouped data. Seek independent clearance labels.
