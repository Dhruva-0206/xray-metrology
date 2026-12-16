# Cost-sensitive review on V2 validation

For each seed and acquisition arm, fit ridge logistic error probabilities on 30 scenes and predict on 10. Rotate four times with scene permutation seed 26411. Keep all twins and scan variants together. Use initial call, normalized margin-plus-image rank and their interaction. Rank within each 160-case batch. Exclude mandatory reviews from fitting and charge them first. Review the largest predicted error probabilities weighted by the miss cost for apparent passes and one for suspected defects. Initial calls stay fixed.

Compare ten policies using the same 8, 16 or 32 reviews per batch. This differs from a pooled quota across 640 cases in the preceding study. Loss is the cost ratio times automatic misses plus automatic false alarms, summed over four batches and averaged over five seeds. Review outcomes and costs are excluded. The ratios are hypothetical. No deployment threshold was fitted.

## Primary 10% workload

| Miss cost | Lowest mean loss policy | All counts | Withheld |
| --- | --- | ---: | ---: |
| 2 | Combined | 169.2 | 201.4 |
| 5 | Calibrated and pass-first tie | 282.0 | 359.4 |
| 10 | Same tie | 463.0 | 615.4 |
| 20 | Same tie | 825.0 | 1127.4 |

At 2× the calibrated losses were 171.2 and 206.2. At 5× and higher the fitted rule spent all 64 slots on apparent passes. With all counts, misses fell from 45.6 for combined to 36.2 while alarms rose from 78 to 101. The withheld results were 64 to 51.2 and 73.4 to 103.4. The simple pass-first control was added after seeing saturation. Its score is strictly positive and at least 1/321, so multiplying pass scores by 322 puts all passes first with image ranking within each queue.

Mean out-of-fold Brier scores were approximately 0.15 versus 0.20 for a training-fold constant error probability with all counts, and 0.17 versus 0.21 withheld. Better probability prediction alone does not demonstrate reliable calibration or better review decisions. Secondary workload rankings varied. For example, at 5% review and 5× cost the withheld combined rule had lowest loss.

These are exploratory point estimates on reused validation scenes with balanced prevalence. No superiority inference, industrial cost assumption or independent calibration claim. Preserve the simple pass-first control. Define plausible prevalence, tolerable errors and costs before freezing a policy for independent calibration and evaluation.
