# X-ray inspection of electronic interconnects

[Revised plan](docs/revised_plan.md) · [Independent test](docs/independent_test.md) · [Distribution shift](docs/shift_evaluation.md) · [SegPCBX audit](docs/segpcbx_audit.md) · [Prior art](docs/active_prior_art.md)

The frozen V2 synthetic study is complete. Fusion reduced false alarms but did not establish fewer missed bridges than image-only verification. [Active inspection pilot](docs/active_pilot.md) reports the one-view feasibility experiment, PCB9 localization baseline and [SAM 3 zero-shot follow-up](docs/sam3_zero_shot.md).

## Final V3 evidence and paper review

[Internal referee report](docs/final_referee_review.md) · [Novelty reassessment](docs/final_novelty.md) · [Independent synthetic holdout](docs/final_v3.md) · [Physical studies and replay audit](docs/physical_validation.md)

The frozen method uses 15 views. Its pooled cost comparison against adaptive 95% stopping was inconclusive. The physical studies evaluate localization and measurement stability. Independent real bridge labels remain unavailable.

## Original solder joint CT pilot

Python 3.14 on Windows. Run from D:\UF IP in PowerShell with .\run.ps1 or run the commands in that file individually. The local environment inherits system packages to reuse installed NumPy and SciPy. For a clean CPU pilot use a fresh venv and pip install -r requirements.txt. No GPU needed.

## Day 1 evidence

inventory.py reads the single 2DeteCT ZIP directly, checks finite values and records TIFF ranges and dimensions. It only inventories FICS after the verified file is renamed. No archive extraction. The 2DeteCT measurements are fan beam and require separate geometry and calibration before reconstruction.

pilot.py creates 128 x 128 unit attenuation disks on a unit pixel grid. The reference is the minimum horizontal empty width between facing pixel edges within rows 54 through 74, inclusive. Two fixed interior seeds identify 8-connected components. Merged or missing components have no estimate. Images use a fixed 0.5 cutoff. Seeds and ROI are specific to this pilot.

The parallel beam simulator rotates with linear interpolation and sums columns. Compare 180 clean views against 30 views with detector blur sigma 0.8 bins and additive Gaussian noise SD 0.6 in summed units. The latter changes three variables at once. Reconstruction uses a ramp filter and linear backprojection. Compare against sigma 1 pixel Gaussian postfiltering.

The nine clean gaps span 2 to 10 pixels. FBP recovers all nine. Smoothing increases each estimate by two pixels. The disk tips are single pixels at the extrema, so grid alignment may dominate. These are engineering checks only. No physical accuracy, decision threshold or trained-model claims.

## Next experiments

1. Once FICS passes ZIP verification, rerun inventory. Group paths by board. Check for scale, angle order, beam geometry, correspondence and visible joint pairs before selecting one small sample. Keep independent gap labels separate from image annotations.
2. Generate varied radii, subpixel offsets, irregular surfaces and clutter. Split by geometry before scan simulation. Vary blur, noise and view count independently. Fix ROI, gap convention and an experimental pixel threshold on development data.
3. Compare FBP, smoothing and identical CNNs with image, image plus boundary, image plus projection and combined losses. Validate projector units first.
4. Calibrate review rules separately. Compare wrong passes and fails at matched review rates. Test one extra angle against a fixed angle. Report unresolved counts.
5. Evaluate held-out shapes and real images. Without independent reference dimensions report shifts only. Prepare figures, demo, methods and failure cases. Keep restricted data local.


## Alignment check

Run .\.cpu\Scripts\python.exe src/alignment.py. Three radii and three continuous spacings were sampled at two vertical alignments. Smoothing increased the raster gap by 2 pixels in 9/9 centered cases and 0/9 shifted cases. The raster reference itself changes with alignment. Preserve continuous and discretized references separately in future simulations.

Use .cpu for the pilot and model development. It inherits PyTorch 2.11.0 CPU. Windows Application Control blocked native modules for CUDA PyTorch and scikit-image in .venv. No security settings were changed.

## Synthetic v1

From the project root use .\.cpu\Scripts\python.exe -m src.synthetic once in a fresh checkout. It refuses to overwrite data/synthetic_v1. Verify using .\.cpu\Scripts\python.exe -m src.audit_synthetic and exercise two training batches using .\gpu.ps1 joint_dataset.py. Docker uses PyTorch 2.8 CUDA 12.8. No model is retained by the smoke test.

Seed 17061 plus geometry ID determines shape. IDs 0–447 train, 448–511 validation, 512–575 calibration, 576–639 test. Each file has clean subpixel coverage (4 by 4 quadrature), two pixel-center masks, ellipse parameters with optional sinusoidal horizontal displacement, two nearby disks, and ideal line sums. The continuous horizontal minimum uses a 0.001 pixel vertical grid on rows 54–74. Raster reference uses empty pixel count. Six pixels centers the sampling distribution and is not a physical acceptance standard.

Projection arrays are detector by view. Every geometry has 30 or 60 evenly spaced angles over [0,180), detector Gaussian sigma 0 or 0.9 bins and independent additive Gaussian SD 0.15 or 0.8 in unit-pixel line sums. These are stylized parallel-beam scans. Each projection_j and fbp_j corresponds to row j of settings. The manifest includes fixed baseline estimates for all splits. Reserve test rows until final scoring.

Validation only, 64 geometries with 512 paired scans. Both methods returned 512 measurements. Continuous-reference MAE and signed bias in pixels were 0.327 and -0.013 for FBP, 0.303 and +0.126 for Gaussian after FBP. Raster MAE was 0.227 and 0.268 respectively. Report both references and account for repeated scans per geometry. No pass/fail claim follows from mean error alone.

[SAM 3 visual prompt study](docs/sam3_visual.md) compares one, three and five positive exemplars with a matched text control on PCB9.

[Negative prompts and confidence transfer](docs/sam3_negative_results.md) reports paired PCB9 results over three exemplar orders.

[PCB9 hybrid segmentation and apparent gap evaluation](docs/hybrid.md)

[PCB9 depth-dependent boundary errors and classifier ablation](docs/depth.md)

[Uncertainty-aware gap correction and review](docs/correction.md)

[Layer 4 recovery and spatial review validation](docs/recovery.md)

[Sequential X-ray acquisition and matched scanning budgets](docs/adaptive.md)

[Adaptive stopping, confidence calibration and geometry shift](docs/stopping.md)

[False-negative diagnosis and 25-view sensitivity](docs/sensitivity.md)

[Integrated adaptive bridge detection and confidence stopping](docs/integrated.md)

[Cost-sensitive selection and frozen 15-view method](docs/acquisition_cost.md)

[Final independent V3 synthetic evaluation](docs/final_v3.md) and [locked protocol](docs/final_v3_protocol.md)

[Extended FICS and SegPCBX validation and V3 reproducibility audit](docs/physical_validation.md)

[Equal-material shortcut analysis](docs/material_controls.md) found that 644 of 960 simulated interrupted bridges triggered false alarms.
