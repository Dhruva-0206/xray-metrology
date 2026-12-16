# Defect prevalence sensitivity

Exploratory V2 validation only. Hold each class distribution fixed. In each original 10-scene fold give each of 80 defects weight r and each of 80 opens weight 1000−r, where r is prevalence per thousand. Recompute weighted midpoint ranks, queue spill and exact review capacity, splitting mass at the boundary in the original tie order. This estimates population outcomes, not integer outcomes for a small arriving batch. Weights define the simulated population. The rules see no labels. The error model still fits on the other three balanced folds and receives updated ranks without prior correction. Its probabilities may be miscalibrated under shift.

The 50% control reproduced misses and alarms for all 1,200 original seed-level comparisons. Local outputs/prevalence_v2 contains per_seed.csv and summary.csv. Quotas 32, 64 and 128 correspond to 5%, 10% and 20%. Counts and loss are per 10,000 inspections. Loss equals automatic misses times the hypothetical cost ratio plus automatic false alarms. Reviewed cases have unknown final outcomes. The miss fraction uses all defects. The defect fraction among releases uses only automatic passes.

## Lowest mean loss at 10% review and 5× miss cost

All counts, five seeds. Flag-first prioritizes suspected defects using the combined ranking. It was added after observing high false alarms in the initial ten-policy run.

| Prevalence | Rule | Automatic misses | False alarms |
| --- | --- | ---: | ---: |
| 0.1% | Flag-first | 2.23 | 2153.53 |
| 1% | Flag-first | 22.25 | 2129.06 |
| 5% | Combined | 65.63 | 2241.56 |
| 10% | Combined | 131.25 | 2139.38 |
| 25% | Combined | 343.75 | 1806.25 |

At 0.1% and 1%, flag-first had the lowest observed loss across all four costs in both arms. At 0.1% it missed 22.25% of defects versus 13.13% for combined and 9.56% for pass-first with all counts. Even perfect targeting of 1,000 review slots could remove at most 1,000 of 3,153.09 initial false alarms. Test the initial decision threshold and specificity under a miss constraint before further queue tuning.

At 25% and 10× or 20× cost, calibrated and pass-first tied for lowest loss in both arms. Results are descriptive and depend on class mix, threshold and costs. Reweighting adds no independent rare events. No field rates, uncertainty bounds or optimal deployment policy are established.
