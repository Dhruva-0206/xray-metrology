# V2 independent threshold calibration

The [protocol](method_freeze.md) and fitted coefficients were committed at 436d9da and pushed before calibration inputs were loaded. The [decision threshold file](calibrated_v1.json) binds each arm, seed and method to the frozen JSON hash. Threshold SHA-256 is a6b461ab3a43d9658c22a9728932effb413e92d2e9420db44826f679420226d8. Preserve both files for independent scoring.

## Descriptive results

Mean counts over seeds 42–46. Each seed uses the same 40 calibration scenes with 320 bridges and 320 open observations. AUC excludes mandatory cases. Each error pair gives missed bridges / false alarms. Automatic errors exclude 64 reviewed cases. FBP has eight mandatory cases charged first. All other methods have zero. No outcomes are assumed for reviewed cases.

| Arm | Method | AUC | Initial errors | Automatic errors |
| --- | --- | ---: | ---: | ---: |
| All | Fusion | .946 | 32 / 60 | 13.6 / 60 |
| All | Image preference | .913 | 32 / 117.4 | 11.4 / 115.6 |
| All | Count preference | .898 | 32 / 99.6 | 14.4 / 99.6 |
| All | Fitted CNN | .847 | 32 / 128.6 | 6.2 / 128.6 |
| All | Fixed CNN | .847 | 70.6 / 97 | 35.4 / 97 |
| All | Fixed FBP | .867 | 90 / 60 | 59 / 60 |
| Withheld | Fusion | .900 | 32 / 105.2 | 17.6 / 105.2 |
| Withheld | Image preference | .879 | 32 / 137 | 12.4 / 137 |
| Withheld | Count preference | .809 | 32 / 221.6 | 21.8 / 209.6 |
| Withheld | Fitted CNN | .805 | 32 / 149.2 | 15.2 / 149.2 |
| Withheld | Fixed CNN | .805 | 75.6 / 107.8 | 41.4 / 107.8 |

Fusion has the highest ranking AUC and fewer alarms than image preference. It leaves 2.2 more misses with all projections and 5.2 more with withheld angles after review. This runs against the primary superiority hypothesis. No method changes follow. The 32 initial misses arise from the order statistic. Calibration does not validate a future miss ceiling or posterior reliability. Test and shift remain reserved.

## Reproduction

Use the logged order in development_log.md. Local outputs/calibration_v1 contains metrics.csv, predictions.npz (probabilities, calls and review masks), lock copy, inference and scoring logs, reconstructions and candidate caches. The GPU script runs inference before templates.ready and likelihood scoring afterward. Large files stay local. All 76,800 image costs passed CPU double-precision replay. A stratified 480 count costs passed independent CPU projection checks with maximum scaled discrepancy 0.000310. Saved cutoffs, mask sizes and automatic miss totals were checked for all 55 rows.
