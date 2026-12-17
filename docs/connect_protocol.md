# Count-domain connectivity classifier protocol

Recorded before generating any training, calibration or test scene for this study.

## Motivation and development pilot

The [threshold study](threshold_study.md) settled the acquisition question, but cut necks are still often called bridges. A privileged per-angle pilot (development keys 130000–130079 and 131000–131079) found that the ideal bridge-versus-cut error bound with the existing 15 views averages about 22% at 2,000 and 9% at 20,000 photons, while ten best-placed extra angles lower it only to about 15% and 5%. The missing performance is in inference.

A second development pilot (training 132000–133199, evaluation 134000–134159 and 135000–135159) trained a small convolutional classifier on canonical patches sampled between the two prelocalized joint centres. At 80% connected sensitivity set on the evaluation data itself (descriptive only), central-cut alarms were 30.6% nominal and 44.1% shifted, against 52.5% and 54.7% for the locked 47-feature combined detector. A channel ablation favoured raw FBP plus CNN image. CNN image alone was worse than FBP alone, so the denoising network appears to discard slit evidence. These pilot keys are development data and are retired. Nothing below was tuned on the sets defined here.

## Design

* **Data.** Matched controls from [material_bank](../src/material_bank.py) (open, bridge, central cut, flank deposit, shaved bridge) at both photon levels, 15 uniform views, independent Poisson seed family 132901. Unseen interruption sets use the [unseen generator](../src/unseen_bank.py) (offset, oblique, wavy and double slits, local and flank compensation, gap bands above 1.5 px).
* **Keys.** Training 140000–142399 nominal. Calibration 143000–143199 nominal. Central-cut test 144000–144199 nominal and 145000–145199 shifted. Unseen-shape test 146000–146149 nominal and 147000–147149 shifted. If a geometry fails a generator validity check, use key + 100000 × attempt for at most five attempts and log the replacement. This rule never looks at outcomes.
* **New method.** For each case sample FBP and the fixed CNN image on a 33 × 81 grid (0.5 px) aligned with the line between the two known joint centres, plus a flux indicator. Train the [pilot network](../src/connect_train.py) unchanged (AdamW, one-cycle 2e-3, 14 epochs, batch 128, class-balanced weights, joint-swap and mirror augmentation) on all five training controls, with seeds 0, 1 and 2. Average the three logits after four-way flip averaging.
* **Comparators.** (a) The locked combined neck detector (policy 2a742878…2e92ee) with unchanged weights. (b) The same 47-feature boosted model refitted with its original hyperparameters on this study's training scenes, isolating data quantity from method. (c) The locked V3 detector.
* **Operating points.** Every method gets the highest score cutoff that retains at least 80% of connected calibration cases (bridge and shaved together, both fluxes), the rule of the [neck study](neck_protocol.md). Lock cutoffs and model hashes before generating test scenes.

## Endpoints

Paired percentile 95% intervals use 5,000 whole-scene bootstrap draws within domain, seed 140903, with equal domain weights, conditional on fitted models and cutoffs.

**Primary.** Pooled false-positive rate on the eight unseen slit cases (four shapes × two compensation modes), new method minus locked combined detector.

**Success requires both.** The primary upper limit is below zero, and the pooled connected-sensitivity difference on the same unseen scenes (new minus combined) has a lower limit above −5 percentage points.

**Secondary**, without multiplicity adjustment: the same contrasts against the same-data boosted refit and against V3; central-cut alarms on the familiar family; ordinary open and flank alarms; sensitivity by domain, flux and neck width including half-pixel necks; within-pair bridge-versus-cut ranking.

## Limits

Simulated data and one projector family. Joint centres are assumed known, as throughout the project. Connectivity labels refer to the simulated subpixel lattice. No electrical or physical claim. Retire all keys afterwards.
