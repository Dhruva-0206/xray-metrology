# Geometry uncertainty and one additional measurement

17 December 2026 · [Development pilot 1](active_pilot.md) · [Research plan](revised_plan.md)

## Question and design

Does marginalizing plausible local shapes help use 15 views or choose a 16th? Reuse the development banks from pilot 1. The first 80 scenes fit models and the last 80 give 320 observations (two states and two flux levels). Previously inspected cases, one CNN seed, balanced prevalence and matched blur make this exploratory. No V2 holdout or new confirmatory set was used.

From the initial reconstruction generate three open candidates with gap offsets −0.45, 0 and +0.45 px and nine bridges with the same offsets crossed with neck widths 0.6, 1.6 and 3.2 px. All share fitted position and background. For each class average the Poisson likelihoods over its candidates, with equal within-class prior weights. Use the log ratio of those averages as the evidence feature. Since the candidates depend on the initial image this is a heuristic feature, not an independently validated Bayesian posterior.

For each of 105 unobserved angles compare the nine matched pairs by squared distance of square-root means. Select by highest mean or highest minimum distance. Both use only predicted counts. Keep the single-pair selector and random, fixed midpoint, orientation and independent repeat controls. Replay preserved all prior nonprivileged baseline calls. On evaluation observations mean and minimum selectors matched the prior physics angle in 255 and 224 cases respectively.

Two updates separate evidence handling from angle selection. Direct recomputes the cumulative feature and uses the same no-extra-view classifier. ML adds the incremental evidence as a separate feature to ridge logistic regression, trained on the five original policy sources only, separately for each shape representation. Hold the 0.50 cutoff fixed. Secondary review uses 32/320 slots, 5× missed-bridge cost and permutation seed 31704. Added exposures increase incident photons by 1/15 versus reuse. No scan savings claim.

## Findings

| Method | Misses / alarms | Automatic misses / alarms after review | Automatic weighted loss |
| --- | --- | --- | ---: |
| Single pair, reuse | 31 / 31 | 19 / 31 | 126 |
| Mixture, reuse | 38 / 22 | 19 / 22 | 117 |
| Mixture, random ML | 37 / 24 | 18 / 24 | 114 |
| Mixture, original physics ML | 37 / 21 | 21 / 21 | 126 |
| Mixture, mean ML | 37 / 21 | 21 / 21 | 126 |
| Mixture, minimum ML | 37 / 21 | 22 / 21 | 131 |
| Mixture, repeat ML | 38 / 20 | 22 / 20 | 130 |

With 15 views the mixture raised AUC from .891 to .913 and lowered Brier score from .136 to .121 but increased initial misses. Mean selection plus ML changed total errors by −2 versus mixture reuse (paired 95% interval −5 to 0), and −3 versus random ML (−7 to 0). Direct mean updating changed errors by +4 versus mixture reuse (0 to +9). Intervals are 5,000 paired whole-scene percentile draws, seed 31703, conditional on fitted coefficients, with no multiplicity adjustment.

No reliable advantage from selecting a new angle. At the review budget the mean policy traded two extra misses for one fewer alarm versus mixture reuse. Prioritize testing background and localization mismatch and an improved no-extra-view baseline before advancing to learned angle selection. No SAM 3 outputs were used.

## Reproduction

Run src.shape_mix, src.shape_mix_score and src.shape_mix_review in order through .cpu\Scripts\python.exe -m src.log_run with pilot 1 banks available. Outputs under outputs/shape_mix_v1 include features.csv, summary.csv, paired.csv, calls.npz and review.csv. All 30 method variants are retained locally.
