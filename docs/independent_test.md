# Independent V2 test

Applied the [frozen method](method_freeze.md) and [calibrated thresholds](calibrated_v1.json) without fitting. Verified file hashes, checkpoint hashes and disjoint scene IDs before scoring. The shift split remains reserved. All results are simulated.

The primary comparison uses all projections. The second arm withholds angles before reconstruction. Each of 40 independent scene IDs contributes two matched states and eight scans per state. The five seeds share these 640 observations. Averages are across models, not 3,200 independent inspections. Initial misses and alarms use 320 bridges and 320 opens. Mandatory cases are excluded from automatic decisions and charged first. The 64 reviews leave 576 automatic calls. No reviewer outcome is assumed.

For fusion minus image-only, negative differences favor fusion. Recompute the review queue per seed on each of 5,000 paired bootstrap draws over 40 whole scenes and five seeds with replacement (RNG 26414). Carry each observation's fixed tie key with it. Report two-sided percentile 95% intervals conditional on the calibration lock. Superiority requires a strictly negative upper bound for misses and a nonpositive upper bound for alarms in the all-projection arm. These are joint requirements. AUC and alternative workloads cannot substitute for this comparison.

Secondary scenarios use the prior adjustment in refinement.md with one weighted cohort of 640 per seed, review fractions 5%, 10%, 20%, cost ratios 2, 5, 10, 20 and prevalences 0.1%, 1%, 5%, 10%, 25%, 50%. Calls stay frozen. Per-10,000 scenarios reweight existing observations and do not create new independent rare defects. At balanced prevalence the primary budget and cost reproduce the exact review mask.

## Outcome

**The primary superiority criterion failed.** Fusion left more missed bridges than image-only in every seed and reduced false alarms in every seed. Fusion's initial miss fraction was 15.19% versus the exploratory 10% target. Image-only reached 11.38%. After review the fractions among all true bridges were 8.0% and 1.5% respectively. Higher fusion AUC did not imply better bridge recall at the locked operating point.

| Arm | Endpoint | Fusion minus image-only | Paired 95% interval |
| --- | --- | ---: | ---: |
| All | Automatic misses | +20.8 | +1.2 to +40.4 |
| All | Automatic alarms | −54.8 | −87.6 to −22.4 |
| Withheld | Automatic misses | +3.6 | −4.6 to +12.4 |
| Withheld | Automatic alarms | −32.4 | −50.2 to −15.0 |

The withheld interval for misses includes both directions. Under the primary 5× cost assumption, mean residual weighted loss for all projections was 193.0 for fusion and 143.8 for image-only, excluding reviewer outcomes. The evidence supports a tradeoff in this simulation. It cannot establish accuracy on physical boards.

## Five-seed means

Error pairs are misses / false alarms. Correct releases count automatically cleared opens after review. Fixed FBP has five mandatory reviews and its AUC excludes them. Other methods have none. All automated coverage values were 90%.

| Arm | Method | AUC | Initial errors | Automatic errors | Correct releases |
| --- | --- | ---: | ---: | ---: | ---: |
| All | Fusion | .924 | 48.6 / 65 | 25.6 / 65 | 214 |
| All | Image preference | .904 | 36.4 / 119.8 | 4.8 / 119.8 | 167.8 |
| All | Count preference | .866 | 45.2 / 106 | 28.2 / 106 | 167 |
| All | Fitted CNN | .854 | 35.2 / 130 | 8.4 / 130 | 152.8 |
| All | Fixed CNN | .854 | 66 / 103.4 | 31.6 / 103.4 | 187 |
| All | Fixed FBP | .869 | 91 / 57 | 57 / 57 | 236 |
| Withheld | Fusion | .902 | 34 / 104.2 | 13.8 / 104.2 | 172 |
| Withheld | Image preference | .879 | 32 / 136.6 | 10.2 / 136.6 | 141.2 |
| Withheld | Count preference | .797 | 32 / 227.4 | 19.6 / 215.4 | 57.2 |
| Withheld | Fitted CNN | .813 | 38 / 147.2 | 15.6 / 147.2 | 131.2 |
| Withheld | Fixed CNN | .813 | 76.2 / 106.6 | 43.8 / 106.6 | 181.8 |

Local outputs/independent_v1 stores per_seed.csv, summary.csv, paired.csv, scenarios.csv, predictions.npz, comparison.png and replay inputs. The independent report checks decisions and masks using a separate sort. Only reporting was repeated for chart layout. The test is now consumed. Do not use it to select new cutoffs.
