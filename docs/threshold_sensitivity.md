# Frozen transfer threshold sensitivity

Prespecified exploratory analysis on V2 development splits only. Sweep 0.35 through 0.65 in increments of 0.05 with four-neighbor connectivity primary and eight-neighbor sensitivity. At each common cutoff count FBP-positive true bridges that become disconnected and FBP-clear open pairs that become connected. Track the same individual flips seen at 0.50. Missing seeds go to review.

Choose one cutoff per method and adjacency on the 200 training scenes before scoring the 40 validation scenes. Minimize incorrect plus unresolved decisions, tie nearest 0.5 then lower. This equal-cost image-only baseline does not calibrate probabilities or reflect asymmetric factory costs. Compare against fixed 0.5 calls and verify exact reproduction. Keep the designated calibration, test and shift data reserved.

## Findings

All 46,080 stored calls at 0.50 were reproduced across the two development splits, six methods and two adjacency rules. The table uses four neighbors on 40 validation scenes with 320 connected and 320 open observations. Each scene contributes eight repeated acquisitions per class. The last two columns count wrong calls plus reviews.

| Method | Train-selected cutoff | Miss | Alarm | Review | Selected total | Fixed 0.50 total |
|---|---:|---:|---:|---:|---:|---:|
| FBP | 0.35 | 51 | 87 | 3 | 141 | 172 |
| Gaussian | 0.35 | 69 | 112 | 0 | 181 | 171 |
| Image | 0.55 | 98 | 73 | 0 | 171 | 168 |
| Boundary | 0.50 | 96 | 73 | 0 | 169 | 169 |
| Projection | 0.65 | 104 | 72 | 0 | 176 | 161 |
| Combined | 0.50 | 105 | 72 | 0 | 177 | 177 |

FBP at 0.35 missed 42 fewer bridges but added 14 false alarms relative to 0.50. The training-selected CNN 3 cutoff worsened validation outcomes relative to 0.50. Selection does not guarantee generalization. Several cutoffs landed at grid boundaries. No validation retuning or claim of an optimal operating point.

Of the original 12 CNN 4 bridge losses, the numbers still flipped at 0.35 through 0.65 were 5, 7, 10, 12, 6, 3 and 0. Total losses were 44, 25, 21, 12, 8, 8 and 3. For eight neighbors the corresponding totals were 50, 36, 23, 12, 8, 9 and 5. A flip requires FBP connected AND CNN disconnected at the same cutoff. A disappearing flip can mean both methods now miss the bridge. Do not interpret this as recovery or physical proof of erasure. CNN 3 produced 3 new connections at 0.50 and 6 at 0.65, with no shared cases.

Use simple threshold tuning as a control in V2 training. Compare methods at matched false-alarm limits and review budgets. Report threshold dependence, geometry-level intervals and intensity changes near the neck before assigning causality. These are exploratory results on the same development cohort used for earlier analysis.
