# Connectivity failures and preliminary FICS profiles

## Validation only

Run src.separability through src.log_run. Local outputs/separation_v2 contains features.csv (AUC and quartiles), paired.csv (intervals versus CNN connectivity), transitions.csv and examples.png (first eligible seed 42 cases). Use 40 scenes with open and bridged twins across eight acquisitions, five CNN seeds. Keep the existing positive evidence direction. AUC counts tied pairs as half. Average within-seed AUCs. Percentile intervals use 2,000 paired resamples of 40 scenes with all repeated scans and five seeds, RNG 26412. Exploratory comparisons on reused data, no multiplicity adjustment.

| Feature | All counts AUC | Withheld AUC |
| --- | ---: | ---: |
| Clean grid connectivity | .9494 | — |
| Filtered backprojection connectivity | .8545 | — |
| CNN 1 connectivity | .8342 | .7766 |
| Local image fit preference | .9062 | .8552 |
| Local count fit preference | .8910 | .8128 |

Image minus CNN AUC was +.0720 (95% interval +.033 to +.112) and +.0786 (+.048 to +.110). Count differences had intervals +.003 to +.102 and −.012 to +.077. Ranking gains do not demonstrate fewer errors at a fixed review budget. Next compare image fit as a primary score with grouped threshold selection and explicit miss constraints.

## Paired changes at 0.50

All counts only. Three observations per class have an unresolved FBP center and are excluded from both paired comparisons. Among 317 comparable observations per class, 48 false alarms and 48 misses persisted from clean raster to FBP. FBP added 25 false alarms and 45 misses and corrected eight misses. Thus rasterization and the decision rule already produce errors before reconstruction.

From FBP to CNN, all 73 false alarms persisted and 28 were introduced. Of 93 misses, 71.2 persisted and 21.8 were corrected on average. No new misses appeared in comparable pairs. This finding applies to these predictions and threshold only.

CNN paired false alarm rates by open gap in pixels were 100% below 1.5, 26.6% from 1.5 to below 4, and zero for both 4–5.5 and 5.5–6.5 bins. Miss rates by neck thickness 0.5, 1, 2, 3 and 5 pixels were 62.5%, 47.8%, 1%, 0% and 0%. False alarms / misses were 34.5% / 24.2% at 15 views versus 31.8% / 22.0% at 120. At 2,000 versus 20,000 photons the corresponding rates were 32.6% / 22.7% versus 31.1% / 22.2%. These are marginal associations with few independent scenes. Gap bin indices 0 through 3 denote the intervals above. Neck is a twin attribute for open samples.

## FICS pilot

Run src.fics_sample once then src.fics_profiles through src.log_run. Local outputs/fics_pilot contains the sampled stack and profiles/measurements.csv and profiles/profiles.png. Keep raw data and images local. Do not infer defect accuracy, true gap size or physical units.

One assembly, frontal TIFFs 535–545. Four manually selected horizontal profiles in two visible regions, zero-based (left, right, row) at (794,809,1386), (809,824,1386), (824,839,1386), (1007,1062,785). Average five rows, use a three-pixel central median as valley reference and the lower anchor as peak. Require 3,000 native gray levels of contrast and one contiguous below-threshold interval. Interpolate the two crossings at half contrast. The visibility rule is exploratory. Green marks indicate crossings and red marks indicate failures. Per-crop display windows do not affect measurements.

| Pair | Visible / 11 | Apparent raw range, px | Median absolute change after Gaussian smoothing, px |
| --- | ---: | ---: | ---: |
| 1 | 8 | 5.79–7.58 | .080 |
| 2 | 9 | 5.59–7.66 | .095 |
| 3 | 11 | 6.09–7.60 | .062 |
| 4 | 11 | 33.99–38.54 | .026 |

Paired shifts at Gaussian sigma one pixel were smaller than changing the raw crossing fraction to 40% or 60% (regional median absolute shifts .47–.56 px). Fixed coordinates can drift across depth and adjacent slices contain genuine geometry variation. This is a preprocessing sensitivity check on selected profiles. No registration, independent reference, or CNN transfer was established.
