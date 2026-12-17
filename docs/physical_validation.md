# Extended physical validation and V3 reproducibility audit

17 December 2026. FICS supports an apparent-gap stability check. SegPCBX supports localization and comparison with rasterized component boundaries. Neither supplies independently confirmed electrical bridges for this study. We did not run the synthetic bridge classifier on incompatible physical projections. No physical defect sensitivity, dimensional accuracy or scan savings can be inferred.

## FICS depth stability

Read 81 frontal TIFFs (500–580) inside the nested reconstructed archive. All 11 pilot slices matched the cached data exactly. Retain the 12 earlier regions, slice 540 reference, five-row profiles, 3,000-unit contrast floor and half-height crossings. Registration searches ±5 pixels using neighboring strips outside the profile. Accept normalized correlation ≥.70 and offsets strictly inside the search boundary. A valid registration can still lack a measurable gap. Drift is absolute difference from the reference gap in pixels on cases measurable by both methods and the reference.

|Distance from 540|Profiles|Registration accepted|Fixed gaps|Registered gaps|Paired|Fixed median / P90|Registered median / P90|
|---|---:|---:|---:|---:|---:|---:|---:|
|0–5 (pilot)|132|122|127|121|121|0.733 / 2.298|0.710 / 2.347|
|6–15|240|181|186|178|178|2.984 / 4.664|2.981 / 4.779|
|16–40|600|360|326|331|323|3.027 / 7.563|3.064 / 7.779|

Registered coverage fell from 91.7% to 55.2%. Registration showed no consistent tail improvement. Slice depth changes the actual cross-section. Drift includes real morphology, correspondence and measurement variation. These are repeated locations on one assembly, not independent physical replicates. The pilot band includes the reference itself.

## SegPCBX spatial transfer

Across six labeled PCB9 images, hold out each side of x = 736 in turn, keeping every depth of each side together. Train on candidate centers at x ≥ 928 for left evaluation and x < 544 for right evaluation. The 192 px training guard exceeds the feature footprint. The split follows previously explored PCB9 windows. Treat these as within-board development results. All 422 solder annotations enter scoring once, including repeated sites. Training totals were 219 matched positives among 2,549 candidates and 32 among 1,219 respectively.

Use mirrored tiles, original local maxima and 10 px disks, centroid ownership, 16 px outer margin and the [five intensity features](depth.md). Refit standardized balanced logistic regression in each training region at the unchanged .5 threshold. Assign detections by one-to-one IoU ≥ .5. Use the [projected gap definition](hybrid.md) and undirected within-side edges at center distances in (0,40] px. Exclude cross-side pairs. Counts are relative to available annotations. Unmatched proposals may include unlabeled components.

|Method|Matched / predicted|Recall|F1|Matched / proposed edges|Coverage of 618|Gap MAE px|
|---|---:|---:|---:|---:|---:|---:|
|Disk|415 / 4728|98.3%|.161|600 / 7438|97.1%|1.711|
|Intensity|387 / 595|91.7%|.761|535 / 636|86.6%|1.606|

Left and right intensity folds measured 101/119 and 434/499 edges, with MAE 1.026 and 1.741 px. On 531 reference edges shared by both methods, both MAEs were 1.608 px. The apparent aggregate improvement reflects selection and matching. Boundaries remain disks. No advantage in common-pair metrology was demonstrated. This ablation does not evaluate the SAM 3 hybrid or simulate raw acquisition.

## SegPCBX depth and export stability

Separately reuse the original intensity classifier (42 positives among 169 tuning candidates). Expand the right field from x = 864 to the image edge and include the full height. It adds background without adding solder labels. The classifier matched 239/267 labeled objects and 305/380 reference edges. For each labeled PNG, use the corresponding aligned TIFF and offsets ±1 and ±4. Read 27 unique TIFFs across 30 comparisons. Convert uint16 values by integer division by 256. Require same-plane grayscale correlation above .999 (minimum observed .9999605). Match predicted centers by mutual nearest neighbors within 5 px and retain only surviving edges.

|Absolute index offset|Retained / eligible|Coverage|Median absolute gap change px|P90 px|
|---|---:|---:|---:|---:|
|0|305 / 305|100%|0|0|
|1|464 / 610|76.1%|0.127|1.318|
|4|157 / 610|25.7%|0.993|3.566|

These changes condition on survival. The small drift of surviving pairs does not establish stability for the missing majority. Nearby planes can be shared across anchors. No offset labels were inferred. The raw-to-aligned geometry limitations in the [archive audit](segpcbx_audit.md) remain open.

## Reproducibility audit

On Windows and Python 3.14.2, reran the [final synthetic V3 study](final_v3.md) from its seeds into a separate output tree using the original CNN checkpoint and locked fitting inputs. Repeated both physical studies directly from the same local archives. The 800-scene replay is a reproducibility check, not another independent evaluation.

* All four synthetic NPZ files matched by array name, dtype, shape and value, including angle paths, features, labels, keys and scores. Five synthetic CSVs and six physical CSVs matched byte for byte. The separate spatial replay matched both additional CSVs byte for byte. Total 17 matched artifacts. See [checksums and environment](replay_manifest.json). The bank manifests, plots and run timestamps are outside that count.
* All 171 tests passed. The project package versions checked against requirements matched. Added missing matplotlib and packaging pins. The broader environment failed pip check because unrelated open-dev-data 1.4 lacks blake3, duckdb and harlequin. The evaluated paths do not import it. No global packages were modified.
* Scope is deterministic replay on the same machine. It does not cover fresh installation, retraining the source CNN, reproducing every earlier GPU experiment, cross-platform equality or full archive integrity. The private source data and local weights remain necessary. No raw images, caches or model weights are published.

## Reproduction

Use the existing D-drive project environment with both original ZIPs, the FICS pilot stack and frozen V3 dependencies. Run the following from the repository root. The final V3 reference outputs must already exist. For an absent pilot stack use src.fics_sample once before this workflow.

    .cpu\Scripts\python.exe -m src.log_run src.physical_fics
    .cpu\Scripts\python.exe -m src.log_run src.physical_pcb
    .cpu\Scripts\python.exe -m src.log_run src.pcb_spatial
    .cpu\Scripts\python.exe -m src.log_run src.reproduce_v3 --name replay_v3
    .cpu\Scripts\python.exe -m src.log_run src.check_spatial
    .cpu\Scripts\python.exe -m src.log_run tests
    .cpu\Scripts\python.exe -m pip check

Local reference tables live in outputs/physical_v3 and outputs/pcb_spatial_v3. Replay directories outputs/replay_v3 and outputs/spatial_check_v3 must be absent for their respective first runs. Use a new replay name for subsequent synthetic reruns. Preserve original evidence. The next empirical requirement for physical defect claims is a separate labeled board with independent defect and clearance measurements.
