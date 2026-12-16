# Longer training and image-only review baseline

Exploratory paired horizon study. Seed 42, all four models from scratch, same batches and loss definitions. Compare best validation L1 from the first eight epochs to best through 20, stopping after four consecutive non-improvements from epoch 12 onward. Retain both checkpoints from one trajectory. Do not compare different reruns as though identical. This single-seed check cannot establish convergence across seeds.

Use four-neighbor connection strength at fixed 0.50. Missing seeds require review. Rank remaining cases by absolute distance from cutoff. Compare 5%, 10% (primary), 20% review with uniform random review in expectation after mandatory cases, using the same initial calls. Report automatic misses per 320 bridges, alarms per 320 open scans, errors per accepted automatic decision and workload. Use paired scene bootstrap to account for repeated acquisitions. Only development splits are permitted.

## Paired results

The original seed 42 projection and combined trajectories differ slightly from this rerun. All early-vs-long comparisons below are within the same rerun. The forced-decision column uses validation labels to match 25% false alarms and is descriptive only. All other calls use the fixed 0.50 threshold. Validation includes 320 bridges and 320 open pairs, eight acquisitions per class in each of 40 scenes.

| Model | Epochs run / chosen | Image L1 early to long | Misses early to long | Alarms early to long | Forced misses at matched 25% early to long |
|---|---|---|---|---|---|
| Image | 20 / 19 | .01616 to .01264 | 68 to 74 | 109 to 91 | 94 to 79 |
| Boundary | 20 / 16 | .01679 to .01368 | 105 to 103 | 72 to 72 | 75 to 71 |
| Projection | 20 / 18 | .01824 to .01448 | 78 to 73 | 83 to 87 | 80 to 78 |
| Combined | 14 / 10 | .01690 to .01496 | 98 to 98 | 72 to 72 | 72 to 71 |

All four improved image L1. Only the combined run triggered early stopping. Fixed cutoff effects vary. No general convergence claim.

## Review baseline

Defer 64/640 observations. Mandatory missing seeds first, then smallest absolute distance of maximum connection strength from 0.5. Tie priority uses seed 26405. The random comparator allocates remaining reviews uniformly in expectation. Risk is incorrect calls divided by 576 automated calls. Reviewed outcomes are unknown. Intervals are exploratory paired 95% percentile intervals from 5,000 resampled scenes (seed 26406) with the quota reapplied.

| Long model | Automatic misses | Automatic alarms | Margin risk | Random risk | Difference pp (95% interval) |
|---|---:|---:|---:|---:|---|
| Image | 61 | 72 | 23.09% | 25.78% | -2.69 (-5.28, -0.49) |
| Boundary | 82 | 55 | 23.78% | 27.34% | -3.56 (-5.31, -1.86) |
| Projection | 62 | 72 | 23.26% | 25.00% | -1.74 (-4.10, 0.49) |
| Combined | 70 | 65 | 23.44% | 26.56% | -3.13 (-4.79, -1.09) |

Rechecking the original five seeds at eight epochs gave lower risk than random review in every one of the 20 runs. Across seeds mean projection CNN risk was 23.37% vs 26.09%. This is the same validation cohort throughout. The margin rule is a comparator, not calibrated confidence. The next study must use identical calls and quota for each policy and measure incremental benefit from projections. Keep this validation exercise separate from confirmatory testing.
