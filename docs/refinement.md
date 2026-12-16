# Classifier refinement and registered FICS profiles

## Candidate for independent calibration

Use both local fit preferences as inputs to ridge logistic regression. Keep the image-only score and fixed CNN as controls. This candidate improved ranking in both arms but exceeded the exploratory 10% miss target on held scenes. Do not claim a validated cutoff. No calibration, test or shift split was opened.

On frozen CNN 1 validation predictions, rotate four scene folds, training on 30 scenes and scoring 10. Within each arm and seed, divide each input by its training median absolute magnitude (floor 1e-6), apply inverse hyperbolic sine, then fit with unit L2 penalty except the intercept. For fitted calls select the positive training score at zero-based index floor(0.1 times positive count), with equality positive. Baselines use 0.50 connectivity. Missing centers require review. AUC is averaged across folds and seeds, so it differs from previously pooled AUC.

| Initial rule | All AUC | Misses | Alarms | Withheld AUC | Misses | Alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed CNN | .830 | 71.2 | 101 | .775 | 83.2 | 103.4 |
| Fitted CNN | .830 | 30.8 | 135.6 | .775 | 32.6 | 180.6 |
| Image preference | .899 | 33.4 | 108 | .852 | 30.8 | 159.8 |
| Count preference | .887 | 35.8 | 106.2 | .809 | 33.8 | 210.8 |
| Both preferences | .924 | 35.6 | 70.4 | .881 | 34 | 125.8 |
| Fixed FBP | .852 | 93 | 73 | — | — | — |

320 bridges and 320 opens per seed before elective review. FBP has six mandatory reviews excluded from initial errors and AUC. Only full-count FBP was available. Against fixed CNN, all-count fusion changed misses by −35.6 (95% interval −76.6 to +3.4) and alarms by −30.6 (−60.2 to −4.6). Withheld fusion changed misses by −49.2 (−75.4 to −24.8) and alarms by +22.4 (+5.6 to +42.4). Intervals condition on fitted predictions, resampling 40 complete scenes and five seeds jointly across methods for 5,000 paired draws, RNG 26413. These exclude refitting uncertainty and reuse validation scenes. No confirmatory inference.

## Review and prevalence

Apply prior odds adjustment from balanced fits under assumed class-conditional stability. Leave calls unchanged. Prioritize mandatory reviews, then descending expected automatic error cost using adjusted probabilities. Every method uses this new review rule including the fixed baselines. Use weighted populations as in the prevalence study, 5%, 10% and 20% workloads, miss costs 2, 5, 10 and 20 times alarm cost, and six prevalences from 0.1% to 50%. These are scenarios with unknown reviewer outcomes and unverified probability calibration.

At 1% prevalence, 10% review and 5× cost per miss, per 10,000 inspections, all-count fusion projects 10.69 misses and 1,235 alarms versus 22.25 and 2,138 for fixed CNN. Withheld fusion projects 10.63 and 2,897 versus 26 and 2,211. The remaining alarm burden and dependence on acquisition require explicit acceptance limits before independent evaluation.

Local outputs/refinement_v1 contains folds.csv, initial.csv, summary.csv, risk.csv, scenarios.csv, paired.csv, roundtrip.csv and held prediction archives. Quotas 32/64/128 are per 640. Archive arrays store probability, call and mandatory status by zero-based seed index.

## FICS extension

One assembly, frontal slices 535–545. Retain four pilot profiles and add eight repeated contact-like regions selected on slice 540. Search integer translations ±5 pixels using normalized cross-correlation of surrounding strips above and below each profile. Reject boundary optima or correlation below 0.70. These are exploratory quality filters. Apply the original five-row profile and half-contrast rule. Local outputs/fics_pilot/registered contains profiles.csv and alignment.png. Cyan denotes measured spans and red denotes unavailable measurements.

Of 132 profiles, fixed coordinates yielded 127 measurements. Registration accepted 122 alignments with 121 measurable gaps (33/44 original, 88/88 additional). Among 121 paired measurements the median absolute change was zero and the 95th percentile was 0.279 px. Excluding 12 reference profiles, 25 of 110 accepted translations moved. Reverse matching returned exactly in 102 cases and within one pixel per axis in all 110. Round-trip consistency cannot establish correct anatomical correspondence. Registration reduced availability. Repeated regions on one board do not validate the synthetic classifier, bridge labels or physical tolerances.
