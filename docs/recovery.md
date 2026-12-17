# Layer 4 recovery and review ranking

This is a development study on the same PCB9 regions as the [correction pilot](correction.md). The compact detector was designed after inspecting strip failures. Spatial blocking evaluates correction transfer under a fixed detector. It cannot turn these data into independent validation.

## Failure trace

The same four layer-4 sites occur twice. On image 15 all four centers had a classical peak within two pixels, but one disk reached only 0.476 IoU against the 0.50 requirement. Its reference equivalent radius was 6.93 px versus the nominal disk radius of 10. Two other peaks scored 0.049 and 0.088 below the 0.50 classifier cutoff. Only one matched center survived and the only proposed edge was unmatched.

On image 18 two local difference-of-Gaussian maxima were 6.13 and 6.65 below the threshold of 7. Of the other two, one repeated the 0.476 overlap and the sole valid disk scored 0.018. No proposals survived. Raw matches before filtering covered 3/6 and 0/6 edges respectively. The failures precede uncertainty ranking.

## Recovery rule

Keep the intensity classifier from the pilot. In parallel apply Gaussian differences at sigma 3 and 10 to the whole ROI, require a 13-pixel neighborhood maximum of at least 7 and retain the 16-pixel margin. Find axis-aligned groups of four peaks with horizontal and vertical separations 17–26 px and at most 5 px cross-axis drift. At least two distinct peaks must be within 5 px of a visual SAM center from any cached order. Use radius-8 disks for accepted groups, replacing old detections within 6 px. This bypasses the intensity filter locally. Apply the rule across all images without layer IDs. Keep the original graph and matching thresholds.

|Region|Baseline matched / proposed|Recovered matched / proposed|Reference edges|
|---|---:|---:|---:|
|Query|305/343|305/343|380|
|Strip|23/24|35/35|35|
|Layer 4 within strip|0/1|12/12|12|

The strip added 12 matches and removed one unmatched edge. Query image 15 also triggered the rule, changing masks without changing aggregate coverage. Query coverage remains 80.3%. The strip's 12 recovered measurements averaged 1.660 px absolute corrected error versus 1.005 for the other 23. Overall corrected MAE rose from 1.015 to 1.229 px with broader coverage and refitting. Perfect strip coverage does not imply accurate clearance or general detection performance. Compact via arrays could mimic this pattern.

## Review validation

Use the same ridge correction and prior risk score as the pilot. For each detector separately, pool out-of-fold predictions across four 128 px query bands assigned by predicted edge midpoint. Hold out the band across every image and exclude training edges unless both endpoints lie beyond the same side with a 40 px guard. The detector stays fixed. Fit on matched training edges only. For the strip train on the entire query region.

For the new residual score, repeat spatial blocking within each training set. Fit a standardized ridge model (alpha 10) to predict absolute out-of-fold corrected errors from the original pair features. Larger predicted losses rank first. Compare with prior risk, absolute disk/refined disagreement and 1,000 seeded random permutations (418). Defer floor(budget × proposals) including unmatched edges. Stable order breaks score ties. Report retained matched errors only. No credit is given for deferred outcomes. Random rows average trial metrics. Scores are rankings without probability calibration.

### Recovery enabled, 20% budget

|Region and policy|Deferred|Retained matches|MAE px|P90 absolute error px|
|---|---:|---:|---:|---:|
|Query, none|0|305|.907|1.686|
|Query, random|68|244.6|.907|1.692|
|Query, prior risk|68|255|.740|1.512|
|Query, disagreement|68|254|.815|1.615|
|Query, residual|68|250|.743|1.518|
|Strip, none|0|35|1.229|2.066|
|Strip, random|7|28|1.235|2.186|
|Strip, prior risk|7|28|1.289|2.319|
|Strip, disagreement|7|28|1.199|2.059|
|Strip, residual|7|28|1.174|2.059|

At 20% without recovery, residual ranking retained 250 query matches at .783 px and 20 strip matches at .895 px. Original strip baseline reproduced 23 matches at 1.015 px.

|Recovery enabled, retained MAE px|Random|Prior risk|Disagreement|Residual|
|---|---:|---:|---:|---:|
|Query 10%|.908|.756|.803|.726|
|Query 30%|.907|.755|.815|.757|
|Strip 10%|1.230|1.237|1.157|1.283|
|Strip 30%|1.232|1.205|1.206|1.076|

Residual ranking beat random on the larger query at every tested budget but lost on the strip at 10%. Prior risk retained five more valid query matches with slightly lower MAE at 20%. No consistent winner. Repeated sites and shared endpoints preclude treating edges as independent trials. Random permutations measure policy variability on this sample only. Keep both controls for independent grouped tests before acquisition decisions. Prioritize other array pitches and via-heavy negatives.

## Reproduction

Use the correction pilot caches and PCB9 archive. From D:\UF IP run `.cpu\Scripts\python.exe -m src.log_run src.recovery` then `.cpu\Scripts\python.exe -m src.log_run tests`. No new inference. Local outputs in outputs/recovery_v1 include diagnosis.csv (per-site peaks in a 9×9 window and nearest scores within 6 px), audit.csv (stage counts), edges.csv (predictions, query fold starts and labels) and review.csv (all budgets and methods). Empty truth means unmatched.
