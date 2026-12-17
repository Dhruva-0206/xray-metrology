# Stress-tested connectivity classifier: confirmatory holdout

18 December 2026 · [Protocol](final_protocol.md) · [Lock](final_lock.json) · [Summary](results/final-summary.csv) · [Paired contrasts](results/final-paired.csv) · [Development tables](results/README.md#varied-shape-development)

**The prespecified success criterion was met.** The patch classifier was trained on varied interruption shapes with randomised projector and beam physics. Pooled over nine test conditions, it called **25.2 percentage points fewer** held-out break shapes bridges than the locked combined detector, **[−27.2, −23.2]**. Connected sensitivity changed by +1.1 [−0.4, +2.6]. The reduction was significant in every condition, including both settings outside the training range. The cost is a small rise in open-pair alarms, +1.6 points [+0.4, +2.9].

## Question

The [connectivity study](connect_study.md) found a large gain on the trained central cut but did not confirm transfer to new slit shapes. This study asks four things:

1. Does training on varied interruptions transfer to break families never seen in training?
2. Does the gain survive an independently written projector?
3. Does it survive fan-beam geometry reconstructed with the parallel pipeline?
4. Does it survive beam hardening with scatter, and joint-centre error?

## Method

* **Generator.** The [generator](../src/varied_bank.py) keeps the five matched controls (open, bridge, central cut, flank deposit, shaved bridge). It adds two random interruption families per scene, varying offset, tilt, curvature, width and an optional second cut. It also adds two families held out from training:
  * **staircase cracks:** two offset runs joined by a step;
  * **void chains:** overlapping round voids threaded on a hairline, like aligned porosity.

  Every interruption keeps exactly the bridge's material, relocated locally or onto the flanks. Every one is checked to sever the joints under 8-connectivity.
* **Classifier.** A four-layer convolutional network reads FBP and CNN-image patches sampled between the two known joint centres, plus a flux indicator. It is trained on 3,000 scenes, each drawn with a random projector (study, independent ray-driven, or fan beam with source at 250–800 px), a random effective spectrum with scatter and crosstalk in half the scenes, and up to 0.7 px of centre error. Three seeds are averaged.
* **Comparators.**
  * The locked combined neck detector, unchanged.
  * The same 47-feature model refitted on this study's training scenes.
  * The locked V3 detector.
* **Ideal observer.** Each test pair also carries the exact Poisson likelihood ratio of bridge against interruption. This signal-known-exactly observer bounds within-pair ranking.

## Integrity record

* **Development.** Development used keys 150000–160399 and is reported as development only. Banks: 20261217T203202209313Z, 20261217T203313970242Z and 20261217T203422457113Z. Arm comparison: 20261217T203813818161Z and 20261217T205049616240Z. Stress banks: 20261217T204315557862Z to 20261217T204854326441Z, with stress scoring in 20261217T205506023980Z. Randomised training: bank 20261217T205559752764Z, model 20261217T211018533624Z.
* **Protocol.** Protocol and code were committed in 436cd92 before any confirmatory scene existed. Tests passed in 20261217T211829076480Z.
* **Training and calibration.** Training bank 20261217T211845684356Z. Nine calibration banks 20261217T215144129323Z to 20261217T220057624957Z. Models and cutoffs were locked in 20261217T220216905690Z; the lock (SHA-256 5e34d53d…8c8061e32b5) was committed in 0567e70 before the test banks were generated.
* **Test and scoring.** Test banks 20261217T222317291958Z to 20261217T223340496229Z. Single scoring run 20261217T223512707479Z, with no failures and no reruns.
* **Generator replacements.** 11 test scenes and 9 calibration or training scenes needed a replacement geometry under the outcome-blind rule. Every replacement is logged.

## Primary result

Paired percentile 95% intervals come from 5,000 whole-scene bootstrap draws within condition, with equal condition weights. Each method uses its own condition's calibration cutoff at 80% connected sensitivity.

|Pooled over nine conditions|vs locked combined|vs same-data refit|vs V3|
|---|---:|---:|---:|
|**Held-out shapes called bridges**|**−25.2 [−27.2, −23.2]**|−20.3 [−22.1, −18.4]|−37.9 [−40.1, −35.5]|
|Connected sensitivity|+1.1 [−0.4, +2.6]|+1.1 [−0.3, +2.6]|−0.1 [−1.7, +1.3]|
|Central cut called bridge|−24.3 [−26.9, −21.8]|−19.1 [−21.5, −16.6]|−44.1 [−46.8, −41.3]|
|Varied interruptions called bridges|−17.5 [−19.5, −15.5]|−14.8 [−16.7, −12.9]|−20.9 [−22.9, −18.9]|
|Open pair called bridge|+1.6 [+0.4, +2.9]|+2.4 [+1.1, +3.6]|+2.9 [+1.6, +4.0]|
|Flank deposit called bridge|−0.6 [−1.7, +0.6]|+0.3 [−0.7, +1.3]|+0.6 [−0.4, +1.6]|

## By condition

Rates for held-out shapes, new classifier against the locked combined detector, at own-condition cutoffs.

|Condition|Held-out shapes called bridges|Change|Sensitivity change|Open-alarm change|
|---|---:|---:|---:|---:|
|Standard|23.3% vs 46.3%|−23.0 [−29.3, −16.7]|+3.8|+2.3|
|Shifted geometry (never trained)|35.0% vs 60.0%|−25.0 [−31.4, −18.3]|+0.5|+6.7|
|Independent projector|23.7% vs 49.7%|−25.9 [−32.2, −19.5]|+5.7|+3.0|
|Fan beam, source 320 px|22.3% vs 54.7%|−32.4 [−38.9, −25.7]|+0.5|+1.7|
|Fan beam, source 200 px (out of range)|19.3% vs 59.4%|−40.2 [−45.8, −34.2]|−5.0|−1.7|
|Beam hardening and scatter|37.2% vs 60.4%|−23.2 [−29.2, −16.8]|+3.2|0.0|
|Strong hardening and scatter (out of range)|65.6% vs 73.9%|−8.3 [−12.8, −3.8]|+2.0|−2.7|
|Centre error 0.5 px|28.6% vs 53.5%|−24.9 [−31.3, −18.5]|+2.5|+6.3|
|Fan, physics and centre error together|33.7% vs 57.3%|−23.7 [−29.8, −17.4]|−3.2|−1.0|

## Secondary findings

* **Out of range.** The closer fan source gave the largest gain, though it came with 5.0 points lower sensitivity [−9.7, −0.2]. Under strong out-of-range hardening and scatter, every method degraded: the ideal observer's within-pair accuracy fell from 0.97 to 0.92, and all detectors flagged 20–28% of open pairs. The new classifier still called 8.3 points fewer held-out breaks bridges.
* **Open-pair alarms.** These rose most under shifted geometry (+6.7) and centre error (+6.3). Comparators do not use joint centres, so centre error can only affect the new method.
* **Calibration transfer.** Applying the standard-condition cutoff everywhere moved every method's sensitivity, by as much as 25 points under strong physics. The pooled held-out change was then −9.0 [−10.9, −7.1], with sensitivity +11.7. Per-scanner calibration is necessary, and the comparison is only fair at matched sensitivity.
* **Mechanism.** Within-pair ranking was similar for the new classifier and the combined detector: 0.87 against 0.86 for held-out shapes under the standard condition, with the ideal at 0.97. Most of the gain comes from scoring consistently across scenes under one threshold, not from ranking a known bridge against its own break.

## Interpretation

Training on varied interruptions solved the transfer failure from the earlier study. On confirmatory data, about one in four held-out breaks was called a bridge, against about one in two for the locked detector, at the same sensitivity. Randomising the projector and beam physics made the gain survive an independently written projector, fan-beam geometry, beam hardening with scatter and centre error. It also survived two settings outside the randomised range, though strong physics shrank it to about a third. Every interruption family is still simulated. The held-out families test generalisation to new geometry, not to real defects.

## Limits

Simulated 2D data, known joint pairs, effective physics rather than a calibrated scanner. Fan-beam data are deliberately reconstructed with the parallel pipeline. Labels refer to the subpixel lattice. No electrical, physical or production claim. Keys 150000–188149 and their retry ranges are retired.

## Reproduction

    .cpu\Scripts\python.exe -m src.log_run src.varied_bank final_train       (then cal_<condition> for each condition)
    .cpu\Scripts\python.exe -m src.log_run src.final_score --lock
    .cpu\Scripts\python.exe -m src.log_run src.varied_bank test_<condition>   (each condition)
    .cpu\Scripts\python.exe -m src.log_run src.final_score 5e34d53d801b7f80bd7cf4684b534a61aca5bc517d38788a8c15e8c8061e32b5

Conditions: standard, shift, ray, fan, fan_near, physics, physics_strong, locate, combined. Weights and banks stay local. Verify them against the digests in the lock.
