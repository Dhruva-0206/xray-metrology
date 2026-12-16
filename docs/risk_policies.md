# Risk-aware review allocation

Exploratory development on frozen CNN 1 validation predictions from seeds 42–46. No training, calibration or final scoring. Reuse the identical 640 calls per seed and arm. Scores use only image and count features, with no outcomes or true dimensions. Fixed decision threshold 0.50. Preserve the original margin-plus-image and combined rankings as unrestricted controls. Mandatory missing-seed reviews consume capacity first.

For the remaining slots, reserve 75%, 50% or 25% for tentative passes, with the rest for tentative defects. Round half up and spill unused slots to the other queue. Rank tentative passes using margin plus image contradiction, and suspected defects with the previous combined image and count ranks. Use equal image-only quotas to isolate the added contribution of the counts. These are illustrative operating preferences, not calibrated probabilities or manufacturing costs.

Primary workload 64/640, secondary 32 and 128. Primary comparison is the 75% policy versus unrestricted image ranking, measuring automatically missed bridges together with added false alarms and lost correct releases. Also compare with image-only queues at the same split. Report all three policies regardless of direction. Five thousand paired bootstrap draws over 40 whole scenes and five matched seeds with quota recomputation, seed 26410. Intervals are exploratory without multiplicity correction. No reviewer accuracy is assumed. No acceptable cost tradeoff or safety margin has been supplied.

## Validation results at 10% review

Mean automatic errors over five seeds. Each cell gives missed bridges / false alarms from 320 bridged and 320 open cases, with 576 decisions automated. Compare policies within each column.

| Policy | All counts | Withheld counts |
| --- | --- | --- |
| Unrestricted image | 45.8 / 81.8 | 62.8 / 84.0 |
| Unrestricted combined | 46.4 / 78.0 | 63.6 / 75.4 |
| Miss first | 40.4 / 89.2 | 57.8 / 90.0 |
| Balanced | 48.4 / 79.2 | 65.4 / 79.4 |
| Alarm first | 60.0 / 67.4 | 74.4 / 69.4 |

Miss first minus unrestricted image, paired 95% percentile intervals in brackets.

- All counts yielded −5.4 misses [−15.6, +3.6] and +7.4 alarms [−3.8, +21.4]. Correct automatic releases fell from 207.6 to 201.8.
- Withheld counts yielded −5.0 misses [−11.4, +1.0] and +6.0 alarms [−2.2, +15.6]. Correct automatic releases fell from 200.4 to 194.0.

The observed reduction in misses is uncertain in both arms. At matched allocations, image-only queues give identical misses by design. Adding counts changed miss-first alarms by −0.4 [−1.8, +2.2] and −0.8 [−3.8, +1.2] respectively. There is no clear incremental benefit from counts. Keep the simpler image-only comparator for further testing. Define an acceptable miss rate and false-alarm cost before selecting a policy. These simulated validation data cannot establish field performance.
