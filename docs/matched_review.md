# Matched image and projection verification

Exploratory validation only. Use the five original eight-epoch CNN 1 checkpoints so training budgets match. Score 40 validation scenes under reused and withheld views with the same 12 local fits for both evidence types. The original known localization seeds define initial calls. Fit candidate surfaces using the image alone. No class information or twin geometry enters the fit. Rank using the minimum cost within each class for both modalities. This is a best-fit comparison rather than posterior inference. Both have three open and nine connected candidates. Keep that asymmetry in mind.

Primary test: add projection evidence to the image ranking. Compare margin alone, margin plus fitted image contradiction, margin plus fitted count contradiction, and a combined rank giving the margin half weight and each contradiction one quarter. Use four-neighbor calls at 0.50 and 10% review with mandatory missing centers first. Report 5% and 20% sensitivity. Preserve ties from seed 26405. Use a paired bootstrap over seeds and scenes with quota recomputation. Measure misses and alarms separately. Compare against image plus margin, not just the weaker of the baselines. Prior results used an extended checkpoint and different cost aggregation and are not a matched reference.

## Findings

Mean counts per seed for 64 reviews on 640 observations per arm. Each arm reuses the same 40 validation scenes (320 bridge and 320 open scans). This is one development cohort, not five independent datasets. Automatic error divides misses plus alarms by 576. The image, counts and combined rankings all include the margin.

| Arm | Priority | Misses | False alarms | Automatic error |
|---|---|---:|---:|---:|
| All | Margin | 59.0 | 79.0 | 23.96% |
| All | Image | 45.8 | 81.8 | 22.15% |
| All | Counts | 46.8 | 78.0 | 21.67% |
| All | Combined | 46.4 | 78.0 | 21.60% |
| Withheld | Margin | 72.8 | 81.8 | 26.84% |
| Withheld | Image | 62.8 | 84.0 | 25.49% |
| Withheld | Counts | 68.0 | 74.8 | 24.79% |
| Withheld | Combined | 63.6 | 75.4 | 24.13% |

Image fitting reduced mean misses versus margin alone by 13.2 (95% paired interval 3.0 to 21.4) and 10.0 (3.2 to 17.4) respectively. Adding counts to this stronger comparator changed misses by +0.6 in the all-view arm and +0.8 in the withheld arm, each with interval -3.6 to +4.6. Alarm differences were -3.8 (-7.4 to +2.8) and -8.6 (-13.8 to -2.8). These are unadjusted exploratory percentile intervals using 5,000 paired draws over scenes and seeds, seed 26409. The combined ranking had lower mean overall error but did not demonstrate fewer missed bridges. Withholding changes the initial reconstruction, so compare rankings within each arm.

Keep image fitting as the primary low-cost comparator. The projection signal warrants investigation as a false-alarm reduction tool subject to a predeclared miss limit. No claim of equal safety or improved industrial performance. Seven of 3,200 withheld crops used the flagged fallback and none of the full-view crops did. No data removed. Next separate the review priorities for suspected escapes and false calls and freeze constraints before any independent scoring.
