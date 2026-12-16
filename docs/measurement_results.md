# V1 subpixel audit

Run python -m src.measurement_audit then python -m src.measurement_checks in the CPU environment. Tables in outputs/measurement_v1 contain edge coordinates, minimum rows, bias, MAE, false calls and reviews. Clean images and noiseless 30/60-view reconstructions have 64 cases each. Noisy methods use 512 validation scans from the same 64 geometries. No retraining.

Retain fixed seeds, rows 54–74 and 0.5 segmentation. Compare integer, linear crossing, gradient centroid and least squares blurred step fit (unit contrast, four samples, five blur scales, 0.01 pixel shift grid). Only horizontal positions are interpolated. Merged components need separate connectivity analysis.

| Input | Integer MAE | Linear MAE | Gradient MAE | Profile MAE | Integer errors | Linear errors |
|---|---:|---:|---:|---:|---:|---:|
| Clean | .354 | .073 | .057 | .093 | 5 | 1 |
| Noiseless 30 | .296 | .122 | .126 | .128 | 8 | 1 |
| Noiseless 60 | .318 | .113 | .106 | .121 | 7 | 1 |
| FBP | .327 | .143 | .206 | .147 | 54 | 11 |
| Gaussian | .303 | .244 | .239 | .265 | 67 | 27 |
| CNN 1 | .314 | .104 | .088 | .108 | 48 | 3 |
| CNN 2 | .321 | .103 | .085 | .100 | 52 | 6 |
| CNN 3 | .335 | .106 | .118 | .114 | 48 | 7 |
| CNN 4 | .316 | .097 | .083 | .097 | 49 | 5 |

At six pixels CNN 1 linear had one false pass and two false fails. At 5.5, 5.75, 6, 6.25 and 6.5 px integer errors were 22, 24, 48, 58 and 18. Linear errors were 17, 7, 3, 40 and 2. The 40 errors at 6.25 involve eight geometries. V1 excludes distances within 0.1 px of six by construction. Retain linear as a comparison baseline, and remove this sampling exclusion in V2.

Seven fractional widths at 32 horizontal phases with analytic straight-edge coverage yielded integer, linear, gradient and profile MAE of 0.245, 0.050, approximately zero and 0.053 px. Ideal straight-edge behavior does not establish accuracy for noisy curved edges. These exploratory results do not measure bridge detection.
