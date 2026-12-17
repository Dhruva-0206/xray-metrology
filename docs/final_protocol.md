# Confirmatory holdout: varied-shape patch classifier under stress

Recorded before generating any training, calibration or test scene for this study.

## Development record

The [connectivity study](connect_study.md) showed a large gain on the trained central cut. Transfer to new slit shapes was not confirmed. Development work on keys 150000–160399 then did three things.

1. **Varied training.** A [generator](../src/varied_bank.py) adds random interruptions (offset, tilt, curvature, width, optional second cut). It also adds two families that never enter training: staircase cracks and chains of overlapping round voids threaded on a hairline. At development-set cutoffs with 80% connected sensitivity, held-out shapes were called bridges in 23.7% of nominal cases with the patch classifier, against 52.0% for the locked combined detector.
2. **Arm selection.** A classifier on canonical projection windows (raw line integrals) did worse (43.3%), and fusing it with the patch classifier did not help. The patch classifier on FBP and CNN channels is the method carried forward.
3. **Stress and domain randomisation.** An independently written ray-driven projector, fan-beam geometry, a polychromatic beam with scatter and crosstalk, and 0.5 px joint-centre errors were tested.
   * The patch classifier kept its advantage under the new projectors.
   * It lost it under beam hardening and scatter, where 31% of open pairs were flagged.
   * Training on randomised projector, source distance, spectrum, scatter, crosstalk and centre error restored it. Development held-out alarms were 21–36% across conditions, with open alarms 4–9%.

The exact-likelihood ideal observer showed something unexpected. Within-pair bridge-versus-cut ranking was similar for old and new detectors, at about 75–80% of the ideal advantage. The gain is in scoring consistently across scenes under one threshold. All development keys are retired.

## Design

* **Method, frozen.** The [patch network](../src/connect_train.py) takes FBP and CNN channels plus flux, trained unchanged on the domain-randomised training family (five controls and two varied interruption families per scene), with seeds 0, 1 and 2. The three logits are averaged after four-way flip averaging.
* **Comparators.**
  * Locked combined neck detector, policy 2a742878…2e92ee.
  * The same 47-feature boosted model refitted with its original hyperparameters on this study's training scenes.
  * Locked V3.
* **Conditions.** Each condition has a calibration set of 100 scenes and a test set of 150 scenes.

  |Condition|Settings|Relation to training|
  |---|---|---|
  |standard|Study simulator, nominal geometry|Within range|
  |shift|Study simulator, shifted geometry|Never trained|
  |ray|Independent ray-driven parallel projector|Within range|
  |fan|Fan beam, source at 320 px, magnification 2|Within range (training 250–800)|
  |fan_near|Fan beam, source at 200 px|**Out of range**|
  |physics|Ray projector with the fixed three-bin spectrum, 4% scatter, 0.6 px crosstalk|Within range|
  |physics_strong|Spectrum ratios 2.0/1.0/0.55, 12% scatter, 1.2 px crosstalk|**Out of range**|
  |locate|Study simulator, 0.5 px centre error per axis|Within range|
  |combined|Fan at 320 px with fixed physics and 0.5 px centre error|Within range|

  Comparator detectors do not use joint centres, so centre error affects only the new method.
* **Keys.** Training 161000–163999, all randomised. Calibration 170000 + 1000 i to +99, and test 180000 + 1000 i to +149, where i is the condition's position in the table above. Generator validity failures use key + 100000 × attempt (at most five); the rule never sees outcomes.
* **Operating points.** For each condition and method, use the highest cutoff retaining at least 80% of connected calibration cases from that condition. This models a scanner calibrated on its own reference parts. Lock cutoffs and model digests before generating any test scene.

## Endpoints

Use paired percentile 95% intervals, with 5,000 whole-scene bootstrap draws within each condition (seed 160905), equal condition weights, conditional on fitted models and cutoffs.

**Primary.** Held-out-shape false-positive rate (staircase and void chain, both compensation modes), pooled over the nine conditions: new method minus locked combined detector, at own-condition cutoffs.

**Success requires both.** The primary upper limit is below zero, and the pooled connected-sensitivity difference has a lower limit above −5 percentage points.

**Secondary,** without multiplicity adjustment:

* the same contrasts against the refit and V3;
* each condition separately, including the two out-of-range conditions;
* central and varied interruption alarms;
* open and flank alarms;
* results when every condition uses the standard-condition cutoff (calibration transfer);
* within-pair ranking beside the exact signal-known-exactly ideal observer.

## Limits

Simulated 2D data. Fan-beam data are reconstructed with the parallel pipeline after magnification, as a deliberate geometry mismatch. Physics settings are effective models, not a calibrated scanner. Labels refer to the subpixel lattice. No electrical or production claim. Retire all keys afterwards.
