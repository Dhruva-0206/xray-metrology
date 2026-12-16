# Critical review of the completed pilot

[Project record](project.md) · [Full numeric tables](../EXPERIMENT.md) · [Local model comparison](../outputs/combined_v1/comparison.json)

**Decision as a paper today — reject and invite resubmission.** The engineering work is substantial for an undergraduate project. The strongest result so far is a diagnosis of a measurement confound. The proposed industrial outcome has not been tested.

## Numeric audit

These are earlier exploratory validation results, with eight acquisition variants per geometry. The six-pixel rule defines an experimental clearance pass including equality. Actual simulated gaps are all positive. In this table a false pass is a missed clearance violation. No actual solder bridge was present.

| Method | Gap MAE in px | False passes / 256 | False fails / 256 | Total errors / 512 |
|---|---:|---:|---:|---:|
| FBP | .327 | 53 | 1 | 54 |
| Gaussian | .303 | 67 | 0 | 67 |
| Image CNN | .314 | 47 | 1 | 48 |
| Boundary CNN | .321 | 50 | 2 | 52 |
| Projection CNN | .335 | 47 | 1 | 48 |
| Combined CNN | .316 | 47 | 2 | 49 |

- CNN 1 reduced global image L1 by about 90.6% relative to FBP but gap MAE by only 3.9%. Gaussian had the lowest gap MAE and the most false passes. Image, dimensional and decision criteria rank methods differently.
- CNN 2 reduced facing-band L1 by 22.1% vs CNN 1 but introduced seven wrong calls and fixed three. CNN 3 fixed four and introduced four. CNN 4 reduced absolute signed bias by about 35% vs CNN 1 but changed only seven decisions, three for the better. In 61 of 64 geometries CNNs 1 and 4 had identical total error counts. Lower absolute bias can hide offsetting errors.
- CNN 1 errors occurred on nine geometries. All 47 false passes landed at exactly six pixels. Of 48 errors, 38 occurred less than half a pixel from the cutoff and 32 overlapped errors on clean targets. Clean-target extraction failed on five of 64 pairs. Rounding known gaps to the nearest pixel failed on six of 64. Multiplying six by eight produces 48 repeated errors. This coincidence does not set a lower bound, prove identical mistakes or attribute a causal fraction to quantization.
- In an earlier disk test, smoothing added two pixels in nine aligned cases and zero in nine half-pixel-shifted cases. The discrete reference also shifted. Test multiple phases against continuous truth.
- V1 rows were selected around six pixels and exclude distances within 0.1 pixel. A six-pixel tie may favor passes. Compare conditional distributions before changing the rule. Do not reinterpret clearance errors as bridge classification.

## Reviewer objections and conditions for revision

| Issue | Consequence | Required change |
|---|---|---|
| Weak application label | Six pixels lacks a product basis. | Keep V1 for error analysis. Define continuous connectivity as V2 truth and independently check it. |
| Coarse measurement | A fixed 0.5 threshold, fixed seeds and minimum over 21 rows can create errors on clean input. | Compare interpolated edges, gradient localization and profile fitting. Sweep grid phase, orientation, ROI width and ambiguity. |
| Narrow physics | Centered pairs, simple clutter, matched 2D projector and additive Gaussian noise favor simulation-specific behavior. | Hold out shapes and an independent forward model with perturbed blur, shifts and photon statistics. |
| Limited architecture and optimization | Four small convolutions see 9 × 9 pixels. CNNs 2 and 4 reached their best validation score at the last epoch. | Include one stronger denoiser and iterative baseline. Test convergence and matched tuning budgets. Separate image-based and task-based selection. |
| Limited statistics | 64 independent validation pairs, one training seed and correlated repeats cannot establish superiority. | Pair all comparisons, resample base geometries and quantify seed variation. Size the final test around discordant pairs and useful effects. |
| Possible circular evidence | Reprojecting an image onto its own input angles can reward agreement with noise or background. | Compare local competing shapes with identical nuisance constraints, retained-angle checks and excluded-angle prediction. |
| Generalization | Single FICS assembly and no independent bridge labels. | Restrict claims to simulation and external feasibility. Seek independently labeled assemblies and a matched scanner model. |
| Reproducibility | Existing tests verify components. The environment inherits packages and repeated output paths can overwrite runs. | Archive exact environments, seed/config manifests, split hashes, failures and versioned outputs. Test from a clean environment. |

## Readiness judgment

Engineering prototype 8/10. Research evidence 5/10. Application relevance 8/10. Demonstrated novelty 4/10. Real-world outcome validation 2/10. These are subjective judgments about different dimensions, not weighted publication scores. The previous broader prototype assessment and the stricter reviewer assessment used different criteria.

For an internship interview, be ready to explain how projections differ from reconstructions, why a ramp filter is used, where the measured edge moves, how gradients propagate, what a projection residual cannot prove, how the split avoids leakage and which claims FICS permits. Demonstrate ownership by reproducing at least one failure and defending the choices and limits, including AI assistance.
