# Frozen distribution-shift evaluation

17 December 2026. [Method freeze](method_freeze.md) · [Independent test](independent_test.md) · [Decision lock](calibrated_v1.json)

The last V2 holdout contains 40 new matched scenes. Absolute orientations change from at most 18° to 27–45°, the superellipse exponent changes from 1.8–2.6 to 3.6, and rectangular background pads replace circular ones. These change together. This does not isolate their effects or test a new scanner, unknown blur, clinical reliability or production boards. Acquisition settings and the prelocalized pair assumption remain unchanged.

The same five checkpoint hashes, validation fits, decision lock, cost 5×, mandatory-first rule, tie keys and 64/640 review budget were retained. Means are over seeds, with 320 bridges and 320 opens per seed. Only fixed FBP required mandatory reviews (seven per seed, excluded from AUC). Error pairs are misses / alarms. Correct releases are automatic passes on true opens. All methods automated 90%.

| Arm | Method | AUC | Initial errors | Automatic errors | Correct releases |
| --- | --- | ---: | ---: | ---: | ---: |
| All | Fusion | .927 | 35.2 / 57.6 | 13 / 57.6 | 220.6 |
| All | Image | .901 | 30.6 / 113 | 16 / 112.4 | 158.4 |
| All | Counts | .881 | 31.6 / 104.6 | 14.2 / 104.6 | 215.4 |
| All | Fixed CNN | .830 | 76.8 / 91 | 45.8 / 91 | 196 |
| All | Fitted CNN | .830 | 37.6 / 132.4 | 18.8 / 132.4 | 142.4 |
| All | Fixed FBP | .860 | 96 / 67 | 61 / 67 | 225 |
| Withheld | Fusion | .884 | 27.6 / 117.4 | 13.6 / 117.4 | 152.6 |
| Withheld | Image | .856 | 32.8 / 150.2 | 19 / 150.2 | 119.6 |
| Withheld | Counts | .792 | 23.6 / 240.8 | 15.2 / 221.4 | 49.8 |
| Withheld | Fixed CNN | .795 | 74.2 / 109.4 | 46 / 109.4 | 174.8 |
| Withheld | Fitted CNN | .795 | 36 / 162.6 | 17.4 / 162.6 | 112 |

## Frozen comparison

Fusion minus image-only after review, paired 95% percentile intervals from 5,000 joint scene and seed resamples, reranking each draw (26414). Negative favors fusion.

| Arm | Miss difference | Alarm difference |
| --- | ---: | ---: |
| All | −3.0 [−21.2, +15.6] | −54.8 [−88.4, −23.2] |
| Withheld | −5.4 [−13.8, +2.2] | −32.8 [−48.4, −18.6] |

Neither arm met the joint superiority rule. The initial all-view fusion miss fraction was 11% versus the exploratory 10% target. After review 13/320 (4.06%) were missed versus 16/320 (5%) for image-only. The original test found +20.8 more misses with fusion. The sign change is descriptive across distinct scene cohorts and does not establish a shift interaction. The consistent finding is fewer false alarms. No settings changed and neither holdout can confirm a revised policy.

## Reproduction

Use the same Windows and GPU environment as calibration. Run the following from the repository root with a fresh outputs/shift_v1 destination. Commands are ordered. Stop on errors. Only inference and cost scoring use GPU.

~~~powershell
.cpu\Scripts\python.exe -m src.log_run src.independent_prepare --shift
.\gpu.ps1 shift_gpu.py
.cpu\Scripts\python.exe -m src.log_run src.independent_templates --shift
.\gpu.ps1 shift_gpu.py
.cpu\Scripts\python.exe -m src.log_run src.independent_check --shift
.cpu\Scripts\python.exe -m src.log_run src.independent_eval --shift
.cpu\Scripts\python.exe -m src.log_run src.independent_report --shift
~~~

Local outputs include summary.csv, per_seed.csv, paired.csv, scenarios.csv, predictions.npz and comparison.png. CPU replay passed on 76,800 image costs and 480 sampled projection costs (maximum scaled discrepancy 0.000801). Separate audit verified all 55 queues. Secondary weighted scenarios are exploratory.
