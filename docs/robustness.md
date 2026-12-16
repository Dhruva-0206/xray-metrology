# V2 replication and matched false alarms

Development only. Repeat the seed 42 protocol with seeds 43–46, eight epochs per model, best validation image L1. Count best epochs and compare mean first and last epochs. A declining curve at epoch eight warrants a longer experiment. Reuse 200 training and 40 validation pairs. No checkpoint tuning on bridge decisions.

Use the greatest cutoff at which an above-threshold four-neighbor path joins the known centers as the continuous bridge score. To control missing-center effects, also report the legacy 0.50 calls and reviews. Compare validation ROC operating points at 25% false alarms (near pilot FBP), with 10% and 20% secondary. These are descriptive matched operating points using validation labels. Separately set a cutoff on training open pairs to target 25% and report the actual validation workload. No claim that these exploratory budgets are appropriate for manufacturing. Report paired differences versus FBP with scenes and matched seeds resampled.

## Results

Miss percentages for forced binary calls on 320 bridges at each specified false-positive rate among 320 open scans. Each base scene contributes eight observations per class. For ROC analysis a missing seed below the cutoff counts as disconnected. An operational review rule would defer these cases. The operating_points table separates these counts. At 25% FBP has four such cases including two true bridges. These are not matched-review results.

| Method | At 10% | At 20% | At 25% | Seed SD at 25%, pp | Training cutoff validation miss / alarm % |
|---|---:|---:|---:|---:|---:|
| FBP | 49.06 | 42.19 | 24.06 | — | 26.88 / 23.13 |
| Gaussian | 63.13 | 51.88 | 29.06 | — | 32.19 / 24.06 |
| Image | 50.13 | 38.94 | 26.44 | 1.96 | 28.69 / 23.31 |
| Boundary | 51.06 | 40.06 | 23.69 | 1.79 | 28.25 / 23.06 |
| Projection | 47.56 | 37.19 | 24.81 | 0.61 | 27.25 / 23.31 |
| Combined | 52.19 | 41.13 | 22.13 | 1.24 | 27.56 / 23.13 |

CNN 4 minus FBP at 25% was -1.94 percentage points, exploratory 95% paired interval [-5.75, +9.19]. All intervals vs FBP included zero. Seed 26404 generated 10,000 draws resampling whole scenes and matched training seeds with replacement, recalculating each ROC cutoff per draw with fractional ties. No correction for multiple comparisons. Uncertainty is conditional on the shared training data and selected checkpoints. The rank reversal with training-only thresholds argues against claiming superiority.

Best epoch was 6 once, 7 twice and 8 in 17 runs. The training horizon is unresolved. Retain FBP, image-only, projection and combined comparators in subsequent studies. Before relying on a winner, compare longer training and early stopping with the same budgets and separately frozen calibration. Validation was reused for checkpoint selection. No inference about factory performance.
