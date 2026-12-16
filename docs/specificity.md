# Specificity of initial bridge calls

Development analysis on frozen CNN 1 validation predictions, five seeds, both count arms. Before elective review, call connected when four-neighbor strength reaches the cutoff. All center caps exceed the 0.60 grid maximum. Compare fixed 0.50 against global and per-view-count fits on 0.00 through 0.60 in steps of 0.01. Use the same four scene folds as the cost study. Fit on 30 scenes and evaluate on 10, keeping twins and all scan variants together.

Minimize fit alarms subject to misses no greater than the fit baseline, or at most 10% or 20% of fit bridges (illustrative limits). Break ties by fewer misses, proximity to 0.50, then lower cutoff. These constraints do not guarantee held performance. Three withheld 15-view fits could not meet 10% even at zero. Blank cutoffs record counts at zero and no held results. Omit the entire incomplete policy in that arm.

## Cross-fitted results before review

Sensitivity / specificity in percent, pooled across seeds and held folds.

| Rule | All counts | Withheld |
| --- | ---: | ---: |
| Fixed 0.50 | 77.75 / 68.44 | 74.00 / 67.69 |
| Global baseline cap | 77.56 / 69.06 | 73.69 / 68.56 |
| Per-view baseline cap | 77.44 / 69.69 | 73.50 / 68.75 |
| Global 10% | 91.00 / 57.31 | 91.00 / 40.31 |
| Per-view 10% | 89.81 / 56.13 | Infeasible |
| Global 20% | 78.88 / 66.00 | 79.81 / 58.88 |
| Per-view 20% | 78.88 / 65.63 | 78.94 / 56.19 |

Assuming unchanged class-conditional rates at 1% prevalence, the all-counts per-view baseline cap moves expected alarms from 3124.69 to 3000.94 and misses from 22.25 to 22.56 per 10,000. Precision moves from 2.43% to 2.52%. Global 10% gives 9 misses and 4226.06 alarms. No fitted rule improved specificity while preserving sensitivity in either arm. Keep 0.50 as reference. No claim of significant differences or performance on unseen boards.

Local outputs/specificity_v2 includes cutoffs.csv, per_seed.csv, summary.csv, curves.csv, curves.png and hashed-input prediction archives. Curves describe fixed grid points only. Precision uses prevalence times sensitivity divided by the predicted positive fraction. Counts are population projections for 0.1%, 1%, 5%, 10%, 25% and 50%, without manual review. The validation scenes have been reused in development.
