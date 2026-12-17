# PCB9 depth effects and feature ablation

17 December 2026. The five intensity features gave the highest observed detection F1. SAM agreement alone retained more true pairs but introduced more unmatched pairs. Mask refinement had opposite effects at adjacent aligned indices on the same layer. Treat both conclusions as exploratory.

## Reproduce

Follow the [hybrid protocol](hybrid.md) for the PCB9 archive and negative_v1 cache. Run `.cpu\Scripts\python.exe -m src.log_run src.depth` and `.cpu\Scripts\python.exe -m src.log_run tests` from D:\UF IP. Local outputs in outputs/depth_v1 include objects.csv (radii and boundary distances), edges.csv (signed gap errors), paired.csv (matched reference edges across indices), layers.csv (counts and IoU sums) and ablation.csv (pooled comparisons). Site IDs are local annotation positions. No model downloads or new prompting.

Keep the original windows, disk peaks, 0.50 confidence and IoU rules, 40 px graph, projected gap and majority-mask fallback. Fit each standardized balanced logistic model on the same 169 tuning candidates with 42 positives, C=1 and 0.5 probability cutoff. Query labels only enter scoring. These regions were previously inspected. There is no independent test here.

## Separating selection and boundary effects

Intensity uses two radial mean differences and three standard deviations. Votes uses only the number of agreeing one-shot orders. Full combines all six. Apply every selection to both disk and refined masks. The intensity selector needs no SAM features, although this joint evaluation loads the masks for comparison.

|Selector|Matched / proposed objects|F1|Matched / proposed edges|Coverage of 380|Disk MAE px|Refined MAE px|
|---|---:|---:|---:|---:|---:|---:|
|All|267/723|.539|380/805|100%|1.818|1.662|
|Intensity|239/284|.868|305/343|80.3%|1.754|1.719|
|Votes|254/391|.772|347/427|91.3%|1.824|1.634|
|Full|237/297|.840|299/341|78.7%|1.716|1.692|

Intensity retained six more true edges and four fewer unmatched edges than full. Votes retained 42 more true edges than intensity at the cost of 42 additional unmatched edges. Each selector changes the measured population. On the 276 edges shared by all eight variants, MAE was 1.756 px for disks and 1.695 px for refinement. Given fixed masks, selection alone cannot change a shared edge's measurement. The unfiltered and full variants reproduced all 24 corresponding layer rows from the previous study.

## Boundary diagnostics before filtering

All 267 annotations matched the same candidate IDs before and after refinement. For each object take the mean of the two directed mean nearest-boundary distances in pixels, using pixel centers and four-neighbor erosion. Equivalent radius is sqrt(mask area / pi). The disk radius by area is 10.045 px. Bias is mean predicted minus reference gap across all annotated edges within each image.

|Layer / index (image)|Changed / labeled|Reference radius|Refined radius|Boundary distance disk → refined|Gap bias disk → refined|
|---|---:|---:|---:|---:|---:|
|1 / 1090 (33)|106/106|10.897|10.352|1.405 → 0.636|+1.421 → +1.040|
|1 / 1092 (14)|98/107|10.901|9.842|1.116 → 1.110|+1.357 → +2.063|
|2 / 1100 (24)|46/46|11.189|10.928|1.352 → 0.505|+2.059 → +0.848|
|4 / 1184 (18)|0/4|8.523|10.045|1.603 → 1.603|−2.744 → −2.744|
|4 / 1186 (15)|4/4|8.523|8.303|1.603 → 0.758|−2.744 → +0.542|

Layer 3 / 1175 (41) has no query solder labels. Intensity proposed 11 objects and zero edges there, full proposed 16 and two. No boundary error can be estimated there.

## Same-site comparison

Use mutual nearest reference box centers within 5 px in aligned coordinates and require the edge in both graphs. This proximity assumption needs independent correspondence checks. Indices come from filenames, with no physical depth calibration.

|Layer|Sites / edges|First index, disk → refined MAE px|Second index, disk → refined MAE px|
|---|---:|---:|---:|
|1|106 / 169|1090, 1.960 → 1.131|1092, 1.567 → 2.283|
|4|4 / 6|1184, 2.744 → 2.744|1186, 2.744 → 1.339|

At 1092 the refined masks were smaller than the annotations by about 1.06 px in equivalent radius. This is consistent with inflated clearance despite nearly unchanged mean boundary distance. Directional extremes matter for projected gaps. At 1184 every mask stayed unchanged. Layer 4 is too small for general conclusions.

One board, repeated sites and shared endpoints preclude independent-edge inference. Contrast, annotation conventions and actual cross-section changes may all contribute. No causal depth effect or physical defect accuracy follows. Keep intensity as the simple control. Next test whether disagreement or image evidence can flag unreliable refinement on fresh development regions before calibration. Avoid fitting offsets to these query indices.
