# Synthetic v1 protocol

Pass if the minimum horizontal gap is at least 6 pixels, including equality. This experimental cutoff is the sampling center, with no manufacturing interpretation. Use the continuous simulated reference for labels. Segment every image at 0.5 and measure the minimum empty pixel width on shared rows 54 through 74 with the pilot extractor. Defer missing, merged or unmeasurable joints. Count false passes among true fails and false fails among true passes. Report deferrals separately and compute bias and MAE on measurable cases.

Use 448 training and 64 validation geometries, eight scans per pair. Reserve calibration and test. Select the lowest validation image L1 of eight epochs, with seed 42, batch 32 and Adam at 0.001. Compare methods on identical validation scans. Scans within a geometry are correlated.

## Image-only validation run

Run .\gpu.ps1 train.py followed by .\.cpu\Scripts\python.exe -m src.decisions. Outputs in outputs/image_v1 are overwritten on repeat runs. The four-layer residual CNN selected epoch 6 after reloading and verifying the checkpoint. All five unit tests passed.

| Method | Image L1 | Gap MAE (px) | Bias (px) | False passes / 256 | False fails / 256 |
|---|---:|---:|---:|---:|---:|
| FBP | .05707 | .327 | -.013 | 53 | 1 |
| Gaussian | .03533 | .303 | .126 | 67 | 0 |
| Image CNN | .00536 | .314 | -.089 | 47 | 1 |

No deferrals. All 47 CNN false passes measured exactly six pixels across eight geometries. Applying the same extractor directly to the clean targets misclassified four of 32 failing and one of 32 passing geometries. Integer measurement and the cutoff contribute errors independent of enhancement. Keep the original rule for model comparisons. Evaluate subpixel measurement separately before final testing.

## Boundary-aware validation run

Run .\gpu.ps1 boundary.py, then .\.cpu\Scripts\python.exe -m src.decisions --boundary and .\.cpu\Scripts\python.exe -m src.compare_edges. Results go to outputs/boundary_v1. Only training uses reference masks as supervision. Add 0.1 times the mean absolute error in a three-column band centered on each facing mask pixel on shared rows 54 through 74 to global image L1. Keep the optimizer, initialization, batch order, epoch budget and validation selection criterion fixed.

Epoch 8 had the lowest validation image L1 (0.007458). Mean facing-edge L1 fell from 0.03765 to 0.02934. Gap MAE rose from 0.314 to 0.321 px, with signed bias -0.081 px. False passes increased from 47 to 50 of 256 and false fails from 1 to 2 of 256. No reviews. Of 512 decisions, 502 stayed the same, three improved and seven worsened. This single-seed comparison does not establish general superiority of either loss. Keep the cutoff fixed for the projection experiment.

## Projection-loss validation run

Run .\gpu.ps1 projector.py, then .\gpu.ps1 projection_train.py. Score with .\.cpu\Scripts\python.exe -m src.decisions --projection and .\.cpu\Scripts\python.exe -m src.compare_projection after scoring the preceding models. Files live in outputs/projection_v1.

CNN 3 adds 0.002 times mean absolute projection error in noise standard deviations to image L1. Each scan contributes equally using only its acquired angles and matching detector blur. The fixed coefficient keeps a residual of one at 0.002 loss units. This is one exploratory weight. The CUDA forward check on geometry 0 matched clean sums to 0.000035. Tests include SciPy agreement, finite differences and masking unobserved views.

Best validation image L1 was 0.00889 at epoch 6. Gap MAE was 0.335 px and signed bias was -0.113 px. False passes 47/256, false fails 1/256, reviews 0/512. Relative to CNN 1, four calls improved and four worsened. Mean standardized absolute projection residual computed via SciPy was 1.081 for image-only, 1.666 for boundary and 1.325 for projection. This weight and training budget did not beat image-only on either residuals or decisions. The simulator and differentiable operator share the same geometry assumptions. These results do not establish real-world accuracy.

## Combined validation run

Run .\gpu.ps1 combined_train.py then use the CPU environment to run python -m src.decisions --combined, python -m src.compare_projection --combined and python -m src.compare_all after scoring the other three models. The comparison is in outputs/combined_v1/comparison.json.

CNN 4 used global L1 plus 0.1 times facing-band L1 plus 0.002 times standardized projection L1. Epoch 8 was selected and reloaded. All models saw the same 512 validation scans from 64 underlying geometries. No deferrals.

| CNN | Gap MAE (px) | Signed bias (px) | Edge L1 | Projection residual | False passes / 256 | False fails / 256 |
|---|---:|---:|---:|---:|---:|---:|
| Image | .314 | -.089 | .03765 | 1.081 | 47 | 1 |
| Boundary | .321 | -.081 | .02934 | 1.666 | 50 | 2 |
| Projection | .335 | -.113 | .06563 | 1.325 | 47 | 1 |
| Combined | .316 | -.058 | .03786 | 1.722 | 47 | 2 |

Compared with image-only, the combined model corrected three decisions and introduced four errors. Signed bias moved closer to zero, but absolute error did not improve. These single-seed validation results do not demonstrate a benefit for the combined loss at the chosen weights and budget.
