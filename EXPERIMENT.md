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
