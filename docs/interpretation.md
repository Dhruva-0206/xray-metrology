# Uncertainty-aware interpretation of 15-view evidence

17 December 2026 · [Previous perturbation study](localization_study.md) · [Roadmap](revised_plan.md)

## Question and scope

Can better modeling reduce errors using the existing 15 views? This is fresh development evidence from the same synthetic family. No V2 holdout, prior pilot scene or SAM 3 mask was used. Keep these scenes out of future confirmatory work.

Generated 480 scenes (keys 20000–20479, noise seed 31706). Each contains matched open and bridged twins at 2,000 and 20,000 photons per bin per view. Only the 15 initial angles are simulated. Fit on 240 scenes, calibrate on 80 and evaluate on 160 in contiguous complete 40-scene geometry blocks. Each evaluation condition reuses the same 640 cases across models. The synthetic scan generator and CNN family are shared with previous work. Hashes verify the five seed-42–46 CNNs and local data files.

## Models

- Refit the previous image and 12-template mixture logistic baselines with median-absolute scaling and inverse hyperbolic sine. Fit a third baseline with corrected count evidence. For each view estimate a count multiplier from detector bins 16 to under 28 pixels from the center, dividing observed side counts by the template mean prediction and clipping to [0.75,1.25]. Apply to every candidate. This heuristic can overcorrect.
- Basic gradient boosting uses seed-42 image preference, raw and corrected count evidence, five-CNN mean image preference, seed-42 gap and flux. The uncertainty version adds inter-model spread in image preference, fitted center, gap and patch pixels, fraction of weak fits, mean and spread of side corrections, per-view evidence spread and sign share, count residual and image/count disagreement. Only the first CNN supplies projection templates. Model inputs exclude simulator labels and true geometry.
- Use 80 trees, depth 2, minimum leaf 20, learning rate .05 and seed 31708. Fit logistic calibration on clipped log odds using only the calibration partition. The auxiliary error model uses five scene-grouped out-of-fold predictions on fitting scenes (31709), the separate calibration mapping, margin, class and uncertainty features. It reranks review without changing calls. Its output is an error score without a second calibration stage.
- Predict bridge at .50. Allocate 64 reviews by descending predicted error cost (5× miss versus 1× alarm, fixed tie order 31707). Reviewer outcomes are unknown. Post-review counts are remaining automatic errors. Intervals use 5,000 paired whole-scene resamples with queue rebuilding (31710), conditional on fitted models. Exploratory comparisons are unadjusted. No field costs are implied.
- Additional post hoc controls train the same tree on just two mixture features, or on the basic set excluding the ensemble mean. Neither supplies an independent confirmation.

## Results

| Nominal method | AUC | Initial misses / alarms | Automatic misses / alarms | Weighted loss |
| --- | ---: | ---: | ---: | ---: |
| Image logistic | .877 | 78 / 62 | 46 / 62 | 292 |
| Mixture logistic | .900 | 76 / 50 | 39 / 50 | 245 |
| Corrected logistic | .902 | 90 / 41 | 50 / 41 | 291 |
| Basic boosted | .922 | 61 / 48 | 31 / 48 | 203 |
| Uncertainty boosted | .918 | 72 / 43 | 42 / 43 | 253 |
| Learned review | .918 | 72 / 43 | 40 / 43 | 243 |

Basic boosting versus mixture reduced nominal loss by 42 (paired 95% interval −89 to −8) and misses by 8 (−18 to −1). Adding uncertainty to basic boosting increased loss by 50 (+10 to +81). Learned review reduced uncertainty-model misses by two (−8 to +5). Post hoc two-feature and single-CNN controls had losses 210 and 198. Five-CNN basic minus single-CNN loss was +5 (−28 to +39). No clear ensemble advantage.

| Stress on the forward model | Mixture | Basic boosted | Uncertainty boosted | Learned review |
| --- | ---: | ---: | ---: | ---: |
| Exterior attenuation +10% | 451 | 273 | 232 | 227 |
| Assumed blur swapped | 290 | 255 | 284 | 264 |

These are weighted losses. Change only the assumed attenuation outside the 20-pixel central disk or swap .35 and .95 pixel assumed blur, keeping observations unchanged. For exterior bias, uncertainty versus basic changed loss by −41 (−85 to +4), misses by −8 and alarms by −1. Under blur mismatch it traded 31 fewer alarms for 12 more misses. The uncertainty benefit is conditional and unconfirmed. Carry the simpler boosted controls forward. Test whether training with realistic nuisance variation improves reliability before learning a scan policy.

## Reproduction

Use requirements-active.txt and the five existing checkpoints. Run the following via .cpu\\Scripts\\python.exe -m src.log_run on D in order with a fresh outputs/interpret_v1 directory created by the bank script.

1. src.interpret_bank and src.interpret_features for scans, manifest and features.
2. src.interpret_score for summary.csv, paired.csv and predictions.npz.
3. src.interpret_controls for replay, matched controls, intervals and independent review sorting.
4. src.interpret_plot for review.png and src.interpret_export for development.joblib. The local bundle contains calibrated basic and uncertainty models, review model, feature order and sklearn version. Only load trusted local artifacts. All three outputs reproduced to absolute tolerance 1e-12 across 1,920 case-condition rows each.
5. tests for automated checks. All data, fitted weights and figures remain local.
