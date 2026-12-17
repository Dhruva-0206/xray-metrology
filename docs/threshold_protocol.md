# Threshold-only versus additional measurements protocol

Recorded before generating any scenes for this study. This combines roadmap steps 4–6: separate a decision-rule effect from new information, freeze the revised rule on calibration scenes only, and test it once on disjoint scenes. No earlier key, threshold or holdout outcome is reused for fitting.

## Question

The [equal-photon study](photon_study.md) found that 25 measurements beat the 15-view scan only under geometry shift, while extra photons and adaptive angles added nothing detectable. Does recalibrating the decision threshold of the original 15-view detector recover that benefit without new measurements?

## Design

* Keys, checked against all earlier ranges. Calibration nominal 120000–120199 and shifted 120500–120699. Test nominal 121000–121399 and shifted 122000–122399. Each range uses complete 40-scene cycles of the original geometry factor design, matched open and connected twins and both photon levels (2,000 and 20,000 per bin per view). Seed families 121901 (Poisson counts) and 121902 (random path order).
* Detectors are the unchanged integrated V3 models from lock 74289cec…8819756: the 15-view model for 15-measurement arms and the 25-view model for 25-measurement arms. No model is refitted. Features follow [src/photon_bank.py](../src/photon_bank.py).
* Four acquisition arms share each case's count bank. Scout: the 15 uniform views at flux F. Concentrated: the same 15 angles at 5F/3, equal expected incident photons to 25 views. Repeat: 25 exposures with ten repeats of scout angles. Adaptive: 25 exposures with ten physics-selected new angles.
* Two decision rules per arm. Locked: the original V3 raw cutoffs. Recalibrated: one raw score cutoff per arm chosen only on the pooled calibration scenes (both domains, both fluxes, equal counts) to minimize 5 × misses + false alarms. Candidates are every observed calibration score plus a never-positive cutoff. Ties go to the highest cutoff. Domain labels are never used at inference.
* Order. Generate calibration scenes, fit and hash the four recalibrated cutoffs, record the digest in the development log, then generate the test scenes and score once.

## Endpoints

Decision loss per case is (5 × misses + false alarms) divided by cases, with domains weighted equally. Percentile 95% intervals use 5,000 paired whole-scene bootstrap draws within domain, seed 121903, conditional on the fixed models and cutoffs.

**Primary.** Recalibrated scout minus recalibrated adaptive, pooled. The non-inferiority margin is 0.05 loss units, half the reference price of the ten extra views (10 × 0.01 per view, from the [acquisition cost study](acquisition_cost.md)). An upper limit below 0.05 supports non-inferiority of the threshold-only 15-view rule. An upper limit below zero additionally supports superiority. Otherwise the result is inconclusive.

**Key secondary contrasts**, all pooled and by domain, without multiplicity adjustment:

1. Decision-rule effect: recalibrated scout minus locked scout. Superiority if the upper limit is below zero.
2. Practical comparison: recalibrated scout minus locked adaptive, the earlier best 25-view configuration.
3. Photon effect: recalibrated concentrated minus recalibrated scout.
4. Angle effect: recalibrated adaptive minus recalibrated repeat.

Also report misses, alarms, sensitivity, specificity and half-pixel detection by domain and flux, and loss including 0.01 per extra exposure. Physical dose, scan time and electrical connectivity are not measured.

## Interpretation limits

Non-inferiority within 0.05 does not establish equivalence for smaller differences. The cost weights and balanced prevalence are assumptions. The 25-view detector was trained on adaptive paths, so repeat inputs remain out of distribution, as in the photon study. Results apply to this simulator family only. Retire all keys in this study afterwards.
