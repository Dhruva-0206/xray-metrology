# Active inspection pilot 1

17 December 2026 · [Research plan](revised_plan.md) · [PCB9 audit](segpcbx_audit.md)

## Decision

Keep the simple policies as controls. Do not scale to a learned angle scheduler yet. One additional view did not establish an error reduction using the current candidate shapes and learned update. Test robustness to uncertain gap, neck width, alignment and background first. This is development evidence only. All original V2 locks remain unchanged.

## PCB9 localization

The native 192 × 192 tile grid advances by 128 pixels. Each tile owns masks with centroids in its central 128 × 128 square. Apply reflected padding within each rectangle only, then exclude centers within 16 pixels of the outer ROI boundary. Use the same coordinates through all six depths. Support is x [288,672), query x [864,1376), both y [640,1664). The intervening 192 pixels are unused. This leaves 75 support and 267 query annotations of 422. The other 80 do not enter this pilot. Windows were chosen after inspecting coordinate ranges, so this is within-board development. The support set has not been used for training.

A difference-of-Gaussians detector (sigma 4 and 10 pixels, 17-pixel local maxima window, response at least 7) proposes radius-10 disks. Scale was informed by the archive audit. Match one-to-one by maximizing the number of instance overlaps at IoU ≥ 0.50, then summed IoU. Ground truth comes from rasterized COCO polygons. All counts are annotation-relative.

| Window | Tiles | Labels | Proposals | Matched | Unmatched predictions | Unmatched labels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Support | 144 | 75 | 342 | 72 | 270 | 3 |
| Query | 192 | 267 | 723 | 267 | 456 | 0 |

Query precision 36.9%, recall 100%, mean matched IoU .777. Layer image 41 has zero solder labels and 145 unmatched proposals. The overlay shows responses around other bright features including trace ends. Review annotation completeness before calling every unmatched detection a false alarm. Repeated depths are correlated. No electrical defect inference.

### SAM 3 status

The [Transformers SAM 3 interface](https://huggingface.co/docs/transformers/model_doc/sam3) is wired for zero-shot text prompting with "solder ball", identical windows and matching, intensity window (pixel−55)×3 clipped to byte, confidence and mask thresholds .5. The real [checkpoint](https://huggingface.co/facebook/sam3) requires approved, authenticated access. Metadata request returned HTTP 401. No credentials, checkpoints or acceptance of terms were supplied. No pretrained inference, LoRA or SAM accuracy result. The smoke check used the real image processor and fabricated logits to verify 192→1008→192 handling. The tokenizer and model forward pass remain unverified.

Local .cpu uses CPU PyTorch 2.11, torchvision 0.26 and Transformers 5.17. The RTX 5050 Laptop GPU has 8151 MiB total. The CPU environment cannot use it. A separate CUDA-compatible SAM environment and memory profiling are needed for acceleration. Project checkpoint cache is on D under .cache/hf. Do not commit weights or tokens.

## Single-view acquisition

Generated 160 fresh V2-style development scenes with keys 10000–10159. One bridge and one open per geometry at 2,000 and 20,000 incident photons per bin per view. Seed 42 CNN only. Separate simulation seed 31701 from random selector seed 31702. Fit on first 80 scenes, evaluate on remaining 80 (320 cases, balanced classes). Reuse is a new 15-view comparator, not the locked V2 fusion classifier.

Generate a single 120-angle Poisson bank per case. Reveal indices 0,8,…,112 and reconstruct only those 15. Fit 12 local shape templates from enhanced FBP. Compare an open shape at the lowest image-cost gap with its 1.6-pixel neck alternative, assuming scanner blur and flux known. Choose the maximum squared distance between square-root expected counts over 105 hidden angles. The selector receives no hidden observations. Random samples one available angle. Midpoint picks index 4 in the first tied gap. Orientation aligns the detector coordinate with the fitted pair axis. Repeat uses independent counts at the initial angle. Oracle-angle uses true geometry only for angle choice and is excluded from training.

For each case the image preference and visible-view Poisson log likelihood ratio form the reuse inputs. Fit one shared ridge logistic update using these plus the new-view log likelihood ratio pooled over five nonprivileged extra-measurement policies. Use training median absolute feature scaling, inverse hyperbolic sine, unit ridge and unpenalized intercept. Score each case at .50 without review. Compare error counts with reuse by 5,000 paired whole-scene bootstrap draws (31703), conditional on the fitted model. This screens additional evidence at equal per-view flux. Extra-view methods spend 16/15 of the baseline incident budget. It does not demonstrate fixed-dose efficiency.

| Method | Misses | Alarms | AUC | Error delta vs reuse [95%] |
| --- | ---: | ---: | ---: | --- |
| Image alone | 36 | 23 | .894 | −3 [−11, 4] |
| Reuse 15 | 31 | 31 | .891 | reference |
| Random | 31 | 29 | .892 | −2 [−6, 2] |
| Midpoint | 32 | 30 | .892 | 0 [−4, 4] |
| Orientation | 31 | 30 | .893 | −1 [−5, 3] |
| Physics | 31 | 32 | .892 | +1 [−2, 4] |
| Oracle-angle | 32 | 29 | .891 | −1 [−5, 2] |
| Repeat | 28 | 33 | .892 | −1 [−6, 4] |

Physics corrected one reuse error and introduced two. Even providing the true-template angle alone did little. A separate privileged diagnostic added the exact-shape single-view likelihood ratio directly to reuse log odds. Physics then gave 19 errors, orientation 18, random 32 and oracle-angle 16. An exact observer on the original 15 views alone made eight errors. These diagnostics change both the shape information and update rule. They neither isolate causality nor establish a deployable bound. Next separate template error from update error with matched scoring and no-extra-data controls. Do not use true templates for a deployable policy.

## Reproduction

Use requirements-active.txt with compatible wheels. Run each item through .cpu\Scripts\python.exe -m src.log_run in order on fresh local output paths.

1. src.pcb_localize (classical), src.sam3_smoke (offline), then src.pcb_localize --sam3 only after model access. Outputs in outputs/localize_v1 by method include tiles.csv, metrics.csv and query.png with cyan labels and orange predictions.
2. src.one_view, src.one_view_score and src.one_view_diagnostic. Outputs in outputs/one_view_v1 contain scene banks, decisions.csv, summary.csv, evaluation.npz and privileged.csv. Never supply the privileged arrays to an acquisition learner.
3. tests for regression checks. Keep archive members, overlays and generated banks local.
