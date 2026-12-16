# Known-pair detectability experiment

Exploratory diagnostic on 40 V2 validation scenes only. Given both exact candidate geometries and the true forward model, distinguish one independently observed count array at a time. No observation from the other twin is used in its decision. This is privileged information. Never provide these scores or templates to a deployable classifier, calibration or review rule.

Equal priors and costs. Per ray add count times log(connected mean / open mean) minus the difference of means. Positive log likelihood ratio indicates a bridge. Charge half an error for simulated ties. Poisson means follow the generator with blur after transmission. Use 256 new draws per class per condition, seed 26408. Cross-check with the equal-prior Bhattacharyya upper bound of 0.5 times exp(-0.5 times the sum of squared differences of square-root means). The bound concerns conditional expected error, not individual finite samples.

Report the original two per-view photon levels separately from a fixed total incident budget per detector bin of 240,000 across 15, 30, 60 and 120 views. This is a simulated budget, not a dose calibration. Reuse the common 120-view, 2000-photon case. Compare original observations with clean-grid and FBP four-neighbor calls and extended CNN 1 using 0.50, no elective reviews. An ideal observer knows more than any of these methods. The difference cannot be attributed to a single stage.

## Results and reconstruction control

Using the same two known candidate shapes, the additional control fits the nearest noiseless FBP template by squared distance. It reconstructs the negative log of expected transmission, which need not equal the expectation of a noisy reconstruction. This simple template comparator does not model correlated reconstruction noise.

| Saved validation decisions | Misses / 320 | Alarms / 320 | Review |
|---|---:|---:|---:|
| Ideal raw-count comparison | 5 | 4 | 0 |
| Known FBP templates | 8 | 5 | 0 |
| Clean-grid connectivity | 56 | 48 | 0 |
| Noisy FBP connectivity | 93 | 73 | 6 |
| Longer CNN 1 connectivity | 74 | 91 | 0 |

All nine raw count mistakes occurred at 2,000 photons per bin per view in pairs with neck widths at most one pixel. Of 165 CNN errors, the known-pair observer correctly resolved 161. The observed 9 vs 13 errors do not identify information loss at reconstruction because the observers use different scoring functions. Most of the gap to thresholding also remains when both candidates are supplied in reconstruction space. The finding motivates estimating plausible shapes without privileged template access.

Monte Carlo over the original balanced acquisition mix estimated 0.954% conditional error (analytic upper bound 1.946%). The separate 240,000 photon budget gave 0.454%, 0.474%, 0.469% and 0.425% at 15, 30, 60 and 120 views. These small differences do not establish a preferred angle count. The 225,280 simulated draws represent 440 distinct scene/acquisition combinations on 40 scenes. Only noise was resampled. Rounded zero empirical errors do not imply zero risk. The benchmark assumes exact knowledge of both candidates, acquisition parameters and matched simulation physics.
