# Targeted projections for the improved connectivity classifier

Recorded before generating any scene for this study.

## Question

Earlier acquisition studies used detectors that largely read material placement. Extra angles then added little beyond a calibrated threshold. With a classifier that reads connectivity, as confirmed in the [stress-tested holdout](final_study.md), do five extra projections help? If they do, does it matter where they point?

The development pilot (keys 130000–131079) located the most informative added angle near the joint axis. Its median distance from the axis was 11.8°, and 73% of cases fell within 20°. The targeted arm below was fixed from that pilot, without using any data from this study.

## Arms

All arms share each scene, interruption and flux level. Each has its own Poisson draws.

|Arm|Projections|Exposures|
|---|---|---:|
|base15|The study's 15 uniform views|15|
|uniform20|20 uniform views, 9° apart|20|
|targeted20|The 15 views plus 5 at −12°, −6°, 0°, +6° and +12° from the joint axis|20|
|repeat20|The 15 views plus 5 repeat exposures of the existing view nearest the axis|20|

The joint axis comes from the prelocalised centres. Targeted views therefore require that localisation, as the classifier does. targeted20 and repeat20 have equal photons and an equal number of exposures; only the angles differ.

## Method

* **Scenes.** The [varied generator](../src/varied_bank.py) on the study simulator, with matched controls, two random interruption families and the held-out staircase and void-chain families. Nominal geometry for training, nominal and shifted for evaluation.
* **Classifier.** Each arm gets its own [patch classifier](../src/connect_train.py) with the same architecture and training, seeds 0 and 1 averaged. Inputs are FBP and fixed-CNN patches reconstructed from that arm's projections. Training uses five controls and the two random families.
* **Keys.** Training 190000–191499. Calibration 192000–192149 (nominal) and 193000–193149 (shift). Test 194000–194199 (nominal) and 195000–195199 (shift). Validity failures use key + 100000 × attempt.
* **Operating points.** Each arm gets the highest cutoff retaining 80% of connected cases on pooled calibration, locked with model digests before generating test scenes.
* **Ideal observer.** Each pair carries the exact Poisson likelihood ratio under that arm's projections. This measures the information each acquisition provides, independent of the classifier.

## Endpoints

Use paired percentile intervals with 5,000 whole-scene draws within domain (seed 190905) and equal domain weights.

**Primary.** Held-out break shapes called bridges, targeted20 minus repeat20 (the value of angle choice at equal dose).
* If the upper limit is below zero, aimed angles help.
* If the lower limit is above zero, they hurt.
* Otherwise, angle choice is not shown to matter.

**Secondary,** without multiplicity adjustment:
* targeted20 minus base15 (total value of five extra exposures);
* uniform20 minus base15;
* targeted20 minus uniform20;
* repeat20 minus base15;
* sensitivity, central, varied and open alarms;
* ideal-observer and classifier within-pair ranking for each arm.

## Limits

Simulated 2D data on the study projector, with known joint pairs and one fixed CNN trained on 15-view reconstructions for every arm. Classifiers differ by arm, so an arm's result includes its training. Retire all keys afterwards.
