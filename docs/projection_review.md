# Projection verification protocol

Exploratory V2 validation only, seed 42, 40 base scenes, 640 scans. Primary model is the extended image-only CNN, chosen after prior validation review results. Fix connectivity at 0.5 and four neighbors. Review exactly 64 scans (secondary 32 and 128), charging missing seeds first. Keep initial decisions identical across policies within each acquisition experiment.

1. Reuse all measured views for both reconstruction and comparison. Verify initial calls against saved baseline.
2. Withhold indices 1 mod 3 before FBP and inference. Use these counts only for evidence. The other two thirds have unequal angular gaps but equal trapezoidal weights over the periodic orbit. The model sees fewer views than in experiment 1. Compare only within each experiment.

Construct three open and three joined alternatives by editing the inter-center region of the same enhanced image at widths 1.6, 2.6 and 3.6 px. Estimate the weakest location on the line between supplied centers using the image. Compare least-change image fits and Poisson count fits. Positive evidence favors connection. Check binary topology of candidate images. No true gap, width, clean target, twin image or class enters candidate fitting. Assume known centers, flux, blur and geometry. This is a restricted family of edits, not exhaustive shape inference.

Compare absolute connectivity margin, global count mismatch, equal-rank fusion of margin with local image contradiction, and equal-rank fusion with projection contradiction. Rank disagreement above weak support. Keep the original tie permutation. No policy changes an initial call. Primary endpoint is auto-cleared bridges per 320 simulated bridges at matched workload. Report false alarms and correct releases alongside, without assuming a factory cost. Bootstrap complete scenes (5,000 paired draws), recomputing quotas. No formal superiority claim. A withheld-angle benefit requires beating the margin within that arm. No V2 calibration, test or shift data.

## Validation results

The CNN 1 full-view decision rule and margin reviews reproduced the earlier baseline. Within each arm the 64 review slots leave 576 automatic decisions. Denominators are 320 true bridges and 320 open observations, drawn from just 40 independent scene pairs. No mandatory seed failures. Reviewed dispositions are unknown.

| Evidence | Ranking | Missed bridges | False alarms | Correct releases | Automatic error |
|---|---|---:|---:|---:|---:|
| Reused | Margin | 61 | 72 | 214 | 23.09% |
| Reused | Global residual | 66 | 83 | 204 | 25.87% |
| Reused | Margin + image edits | 59 | 77 | 208 | 23.61% |
| Reused | Margin + projection edits | 65 | 75 | 211 | 24.31% |
| Withheld | Margin | 77 | 75 | 209 | 26.39% |
| Withheld | Global residual | 74 | 80 | 208 | 26.74% |
| Withheld | Margin + image edits | 73 | 81 | 203 | 26.74% |
| Withheld | Margin + projection edits | 78 | 72 | 212 | 26.04% |

Projection minus margin missed counts at 10% were +4 (95% paired percentile interval -13 to +15) and +1 (-5 to +9). Bootstrap seed 26407, complete scenes with all scans, re-ranking each resampled cohort. No evidence of reduced misses at the primary budget. This does not establish equivalence. At 20% reused views saw 44 vs 60 misses but 66 vs 49 false alarms. Withheld views saw 71 vs 75 misses and 60 vs 53 alarms. These exploratory tradeoffs cannot justify switching budgets after seeing outcomes.

The projection fit uses the minimum Poisson negative log likelihood under each of three paired edits, relative to the unchanged image. The image comparator uses squared pixel changes. Both edits assume fixed vertical/horizontal extents in local coordinates and ignore shape uncertainty beyond width. Image and projection contradiction ranks are added separately to the margin rank. The global baseline uses mean absolute standardized count mismatch. These scores measure support for a restricted set of alternatives and are not posterior probabilities. Independent angles were excluded from reconstruction, but both arms use the same simulator and assumed parameters. The withheld arm also has a different reconstruction input. Avoid direct arm comparisons.

Next diagnose cases where the two policies disagree and where both proposed shapes fit poorly. Check sensitivity to nuisance background, blur and registration before making any changes to the protocol. Preserve the image margin as the baseline. No independent test or physical performance claim.
