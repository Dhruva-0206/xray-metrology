# PCB9 hybrid segmentation and gap measurement

17 December 2026. Exploratory reuse of the [visual prompting benchmark](sam3_negative_results.md) on one board. The classifier removed many unmatched pairs. The boundary change alone gave little average benefit after filtering and increased the positive gap bias.

## Protocol

Rebuild the negative_v1 cache as in the linked report using the same PCB9 archive and offline environment. From D:\UF IP run `.cpu\Scripts\python.exe -m src.log_run src.hybrid` and `.cpu\Scripts\python.exe -m src.log_run tests`. Local outputs in outputs/hybrid_v1 include summary.csv, layers.csv and errors.csv. Errors are prediction minus reference in pixels by image and pair of zero-based annotation positions within the ROI. Blanks indicate unavailable measurements.

* Use all six layers. The tuning rectangle (288,1216) to (672,1728) contains 45 solder annotations and the query rectangle (864,640) to (1376,1664) contains 267. Keep centers at least 16 pixels inside the crop using the existing half-open convention. Validate image and tile offsets across 72 tuning and 192 query tiles. Previously inspected query results make this development evidence.
* Generate radius-10 disks at difference-of-Gaussian peaks using the existing detector. Reuse one positive visual prompt per order A/B/C (s0/s1/s2), no negatives, confidence strictly above the original 0.50 default. No new inference or fine-tuning. Associate each order independently to disks with one-to-one Hungarian matching maximizing match count at IoU ≥ 0.50 then total IoU. Refine with pixels receiving at least two votes, retaining the disk if consensus is empty. Preserve disk centers.
* Fit standardized class-balanced logistic regression (C=1, cutoff ≥ 0.5) on 169 tuning disks. The 42 matched to annotated solder balls are positives. All unmatched disks are negatives, potentially including unannotated objects. Features are core minus ring and ring minus background intensity, three corresponding standard deviations and number of matched orders. Use a centered 31×31 patch with radii ≤4, 6–9 and ≥12. Both filtered variants use SAM agreement. Their difference isolates boundary substitution.
* Build separate undirected graphs of reference and detected centers per layer at distances (0,40] pixels. This exploratory neighborhood rule can include diagonal neighbors. Use reference bounding-box centers, SAM mask means or disk peaks. Match objects as above. Count an edge only when both endpoints match and the corresponding edge exists. Unmatched predictions are relative to available labels.
* Project both masks onto their own pair's unit center axis u. Subtract the first mask's maximum from the second's minimum and subtract |ux| + |uy| for unit pixel footprints. Negative means projected overlap. This measures directional clearance. It cannot establish a physical short, minimum Euclidean separation or calibrated dimensional accuracy.

## Query results

Pooled across layers. IoU averages matched objects. The pair column gives matched / proposed edges against 380 reference edges. Error columns use matched edges, except the last which uses the same 271 edges across all methods. All errors are in pixels.

|Method|Matched / proposed objects|F1|IoU|Pairs|Bias|MAE|90th absolute error|Common MAE|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Disk|267/723|.539|.777|380/805|+1.312|1.818|3.485|1.750|
|SAM A|263/554|.641|.862|374/525|+1.589|1.662|2.918|1.656|
|SAM B|253/522|.641|.864|346/485|+1.569|1.611|2.895|1.626|
|SAM C|251/511|.645|.860|338/481|+1.570|1.631|2.946|1.677|
|Refined disks|267/723|.539|.858|380/805|+1.412|1.662|3.034|1.661|
|Filtered disks|237/297|.840|.788|299/341|+1.295|1.716|3.343|1.750|
|Filtered hybrid|237/297|.840|.857|299/341|+1.482|1.692|3.040|1.661|

Refinement reduced MAE by 0.157 px across all 380 disk pairs. On the same 299 filtered pairs it saved only 0.024 px. Pair precision rose from 47.2% to 87.7% with filtering while coverage fell from 100% to 78.7%. The hybrid overestimates clearance on average, a concern for narrow gaps.

|Image|Hybrid pairs / reference|Hybrid MAE minus filtered disk MAE (px)|
|---|---:|---:|
|14|140/169|+0.832|
|15|6/6|−1.404|
|18|3/6|0.000|
|24|28/30|−1.168|
|33|122/169|−0.678|
|41|0/0|undefined, two proposed pairs|

Images 14 and 33 dominate and move in opposite directions. Repeated positions across layers prevent treating edges as independent trials. The tuning positives come from only two layers. Annotation boundaries, detector scale and neighborhood choice all affect the result. No independent board, defect labels or physical clearance reference were available for this evaluation.

Keep the unfiltered path for coverage comparisons. Next examine boundary offsets by depth on development data and test the filter against an intensity-only baseline. Freeze the rule before validating on another board with independently measured gaps.
