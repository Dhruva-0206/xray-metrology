# Projection verification failure audit

Exploratory diagnosis on the same V2 validation scenes. Preserve CNN 1 predictions, four-neighbor rule, 0.50 cutoff, 64 reviews per 640, tie seed and original margin-plus-contradiction ranking. No selection of a new winner. Work within each acquisition arm. Compare policy swaps, conditional error counts and the proportion of cases where even the best of six edits has higher Poisson negative log likelihood than the unedited image. A worse fit is relative, not a calibrated rejection test.

Perturb one factor at a time in the verification model only. Swap the two detector blur assumptions (0.35 and 0.95 bins), shift predicted counts by either sign of half a detector bin with replicated ends, restrict both hypothesis families to narrow or wide edits, and replace distant pixels beyond radius 24 from the seed midpoint with shared clean background as a diagnostic oracle. This last condition is unavailable at inference and excluded from deployable claims. Measure evidence sign changes, review turnover, missed bridges and false alarms. Analyze thickness, open gap and view count after scoring. No changes to training or held-out data.

## Findings

All 1,280 original likelihood vectors and both 64-case projection review masks reproduced exactly. Full-view policies shared 43 reviews. The 21 margin-only slots caught six misses and four alarms. The 21 replacement slots caught two misses and one alarm. Withheld policies shared 37 slots. The 27 displaced slots caught four misses and two alarms versus three misses and five alarms in the replacements. These are errors intercepted for review, not adjudicated outcomes.

Full-view projection review allocated 7 rather than 18 reviews to one-pixel bridges. This stratum accounts for all four net additional misses (25 vs 21 out of 64). More reviews went to 0.5 and 2 pixel cases without reducing their net misses. Both rules left 72 false alarms in 80 open observations with gaps below 1.5 pixels. Each width has eight independent base scenes, each gap band ten. These are post hoc subgroup observations.

| Verification assumption | Reused misses / alarms | Withheld misses / alarms | Replaced review slots, reused / withheld |
|---|---|---|---|
| Margin comparator | 61 / 72 | 77 / 75 | — |
| Original projection | 65 / 75 | 78 / 72 | 0 / 0 |
| Swapped blur | 61 / 76 | 77 / 72 | 11 / 5 |
| Detector minus half-bin | 64 / 75 | 78 / 72 | 7 / 2 |
| Detector plus half-bin | 65 / 75 | 78 / 72 | 3 / 3 |
| Known distant background | 70 / 68 | 78 / 71 | 12 / 12 |
| Only 1.6 px edits | 65 / 75 | 78 / 72 | 0 / 2 |
| Only 3.6 px edits | 62 / 81 | 77 / 77 | 15 / 11 |

All six edits fit worse than the unchanged image in 418/640 reused and 301/640 withheld scans. Existing images may already be satisfactory or overfit the input views. Importantly the four net extra full-view misses arose among cases where an edit matched or improved the likelihood. Rejecting all worse edits alone would not directly address that pattern. The narrow-only setting replicated the full-view review mask. Replacing distant background changed 70 and 94 evidence signs without reliably reducing misses. The registration perturbations changed few review slots. No tested setting reduced missed bridges below the corresponding margin comparator.

Limitations include shared scenes, fixed CNN and simulator, and post hoc perturbations. Absolute model fit, calibrated probabilities and causal attribution are unresolved. Keep the margin rule as comparator. Next investigate whether the paired count observations themselves can distinguish thin bridges and narrow open gaps under known geometry, as a simulation-only diagnostic before developing more elaborate verification.
