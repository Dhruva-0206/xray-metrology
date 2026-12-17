# Does the frozen detector recognize a broken bridge?

17 December 2026 · [Protocol](material_protocol.md) · [Referee objection](final_referee_review.md) · [Detector selection](acquisition_selection.json)

**The detector responds strongly to where material is placed, yet frequently calls a disconnected neck a bridge.** Total material alone cannot explain the observed pattern. These tests do not establish a learned connectivity rule or electrical performance.

## Design and checks

Protocol and generator commit f1f75fa preceded scoring. No V3 holdout cases were reused. The final detector and thresholds were unchanged. The experiment uses 240 fresh geometries per domain, keys 80000–80239 and 81000–81239, six complete 40-scene blocks each. Five variants and two fluxes per scene give 4,800 scans, 480 independent scene clusters. The shifted domain changes angle, shape and pad clutter together. Each variant has 960 observations, equally split between 2,000 and 20,000 photons per bin per view. Noise streams are independently seeded within a matched geometry, not identical realizations.

Reconstruct both joints at 8× spatial sampling in a 56 px central square. Preserve outer clutter. Verify that original open and connected images reproduce the V3 generator exactly. The grid checks a four-neighbor path between joint centers for positives and excludes even eight-neighbor connectivity for negatives. Topology refers to the simulated subpixel lattice before averaging. An interruption may not survive reconstruction.

* Open and bridge use the original geometry. Bridge material adds 0.203125–33.234375 unit-attenuation pixel equivalents across these scenes.
* Cut removes a central axial band of width min(0.8 × original gap, 1.5 px) from the bridge. Restore exactly the removed area adjacent to the remaining neck, outside the band. This changes both slit and local shape.
* Flank adds the bridge excess to the open joint surfaces 6–12 transverse pixels from the neck centerline. Shaved removes the same amount in this flank band from a connected bridge. No material is removed at the neck.
* Verify equality of integrated raster attenuation for bridge, cut and flank within every scene. Separately verify equality for open and shaved. Equal sums do not guarantee identical line integrals, transmissions or noisy photon totals. At subpixel resolution, subtraction and addition can cancel inside one averaged pixel.
* Use only the 15 frozen angles and the unchanged initial readout. Compute forecasts at the acquired angles only. A separate replay through the original live interface matched all 60 sampled decisions (first, middle and last geometry per domain, both fluxes and every variant). No candidate threshold was searched.

## Prespecified result

Positive-call percentages. A positive on an open, cut or flank case is a false alarm.

|Variant|Connected|Material group|Nominal|Shift|Pooled calls|Pooled rate [95% interval]|
|---|---|---|---:|---:|---:|---:|
|Open|No|Lower|13.54%|10.00%|113/960|11.77% [9.27, 14.27]|
|Bridge|Yes|Higher|83.33%|71.04%|741/960|77.19% [73.75, 80.52]|
|Cut|No|Higher|71.25%|62.92%|644/960|67.08% [63.33, 70.83]|
|Flank|No|Higher|12.50%|11.67%|116/960|12.08% [9.58, 14.69]|
|Shaved|Yes|Lower|81.88%|72.29%|740/960|77.08% [73.54, 80.42]|

The primary cut-minus-open false-alarm increase was **55.31 percentage points [51.15, 59.48]**, nominal +57.71 and shifted +52.92. This is a stress test of a changed negative class. The primary contrast also changes material. The following secondary contrasts isolate placement more directly. Percentile intervals use 5,000 paired whole-scene bootstrap resamples within domain (81901). Secondary analyses are exploratory and unadjusted.

|Comparison A minus B|Call change in points [95% interval]|Detector ranks A higher|Noisy log-sum ranks A higher|
|---|---:|---:|---:|
|Bridge vs open|+65.42 [61.56, 69.27]|94.74%|90.94%|
|Bridge vs cut, equal material|+10.10 [7.19, 13.02]|73.18%|48.75%|
|Cut vs flank, equal material|+55.00 [50.73, 59.17]|88.54%|53.85%|
|Bridge vs flank, equal material|+65.10 [61.25, 68.96]|93.96%|51.56%|
|Shaved vs open, equal material|+65.31 [61.46, 69.48]|94.43%|48.85%|
|Flank vs open|+0.31 [−1.46, 2.08]|46.30%|90.10%|
|Shaved vs bridge|−0.10 [−2.19, 1.98]|46.67%|6.98%|

Ranking compares two scores within the same scene and flux, with half credit for ties. This is not ordinary ROC AUC or an executable paired test on unknown objects. The scalar diagnostic sums negative log transmission over bins and averages over views. Clean mass ties exactly on matched-material rows. The detector often ranks an actual bridge above a cut but calls both positive. Of 960 matched bridge/cut pairs, only 138 had the desired positive/negative call combination, 41 reversed it and 781 received identical calls.

Cut false alarms were 328/480 at low flux and 316/480 at high flux. By original gap bands split at 1.5, 4 and 5.5 px they were 131, 115, 202 and 196 out of 240 each. These bands refer to the open parent, not the residual slit. Neck widths of 0.5, 1, 2, 3 and 5 px yielded 53, 132, 160, 154 and 145 false alarms out of 192 each. The complete stratified counts remain local.

## Post hoc measurement diagnostic

After seeing the failure, we checked whether the simulated counts contain usable differences in principle. Suppose an ideal observer is given exactly the two possible noise-free projections (bridge versus cut), the flux, blur and equal priors. For independent Poisson bins with means μ and ν, summing the square roots of the two probability masses gives exp(−(√μ−√ν)²/2) per bin by the exponential series. Products give joint affinity. Since min(p,q) ≤ √(pq), half the joint affinity upper-bounds the optimum average binary error.

For 498/960 paired cases the bound was ≤5%. On this subset the detector made 388 cut false alarms plus 40 bridge misses, or 428/996 errors (42.97%). At ≤1% the counts were 344 and 25 across 431 pairs. This privileged binary comparison suggests that lack of measurement signal alone cannot explain every failure. It does not establish an achievable error target for an inspector facing unknown geometry. A loose bound cannot prove indistinguishability. This analysis was added after scoring and cannot replace the primary endpoint.

## Implication and next controls

The evidence is consistent with sensitivity to local occupancy or neck morphology. It leaves open whether the limitation lies in reconstruction, fixed templates, feature representation, the trained decision boundary or missing hard negatives. It does not identify a unique causal feature. Exact material matching is in simulator units. The interventions are synthetic and their frequency in physical assemblies is unknown. Do not substitute these rates for physical false-alarm probabilities or revise the closed V3 endpoint.

Retire these scene ranges. On new development keys, add interrupted-neck templates and compare against simple threshold adjustment at fixed sensitivity. Randomize cut location and compensation shape. Hold out one entire intervention family and evaluate with a different projector before claiming topology sensitivity. Keep a separate physical labeling requirement.

## Reproduction

Use the existing CPU environment, locked CNN, model banks and policy hashes. Bank generation creates outputs/material_v1 and refuses overwrite. From the D-drive project root run

    .cpu\Scripts\python.exe -m src.log_run src.material_bank
    .cpu\Scripts\python.exe -m src.log_run src.material_score
    .cpu\Scripts\python.exe -m src.log_run src.material_oracle
    .cpu\Scripts\python.exe -m src.log_run tests

The local folder includes keyed feature banks, checks.csv with hashes, per-case decisions, rates.csv, contrasts.csv, strata.csv, oracle.csv and controls.png. The figure uses the first nominal 3 px neck in the widest parent gap band (key 80033) and pooled rates. Top panels are phantom inputs. No images, weights or case files are committed.
