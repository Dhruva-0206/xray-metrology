# Targeted projections for the improved connectivity classifier

18 December 2026 · [Protocol](angle_protocol.md) · [Lock](angle_lock.json) · [Summary](results/angle-summary.csv) · [Paired contrasts](results/angle-paired.csv)

**The prespecified primary criterion was met, but not for the reason the design anticipated.** With five extra exposures at equal dose, aiming them near the joint axis called **12.1 percentage points fewer** held-out break shapes bridges than repeating the existing view nearest the axis, **[−14.5, −9.7]**, at unchanged sensitivity (+0.4 [−1.6, +2.4]). The secondary contrasts show where that difference comes from. Repeating a view made the classifier worse than the 15-view baseline (+12.6 [+10.0, +15.2]). Aimed views gave no net gain over the baseline (+0.5 [−1.8, +2.8]) and cost 3.0 points of sensitivity. Five extra views spread uniformly helped most: −6.8 [−9.2, −4.4] with no sensitivity change. The ideal observer barely separated the four acquisitions.

## Question

The [stress-tested holdout](final_study.md) confirmed a classifier that reads connectivity rather than material placement. Earlier acquisition studies, run with placement-reading detectors, found that extra angles added little. This study asks whether five extra projections help the new classifier, and whether it matters where they point.

## Method

* **Arms.** Every scene, interruption and flux level is shared. Each arm has its own Poisson draws.

  |Arm|Projections|Exposures|
  |---|---|---:|
  |base15|The study's 15 uniform views|15|
  |uniform20|20 uniform views, 9° apart|20|
  |targeted20|The 15 views plus 5 at −12°, −6°, 0°, +6° and +12° from the joint axis|20|
  |repeat20|The 15 views plus 5 repeats of the existing view nearest the axis|20|

  The offsets were fixed from an earlier development pilot (keys 130000–131079) before this study generated any scene.
* **Classifier.** Each arm gets its own patch classifier with the architecture and training of the confirmed method, two seeds averaged, trained on 1,500 nominal scenes reconstructed from that arm's projections. Inputs are FBP and fixed-CNN patches. The CNN is the project's fixed enhancer, trained on 15-view uniform reconstructions, for every arm.
* **Operating points.** Each arm uses the highest cutoff that keeps 80% of connected pairs on pooled nominal and shifted calibration scenes.
* **Ideal observer.** Each pair carries the exact Poisson likelihood ratio of bridge against interruption under that arm's projections. This measures the information each acquisition provides, independent of any classifier.

## Integrity record

* **Protocol.** Protocol and code were committed in 46779aa before any scene for this study existed.
* **Training and calibration banks.** Training 20261217T224240460696Z, nominal calibration 20261217T225255630958Z, shifted calibration 20261217T225354230596Z.
* **Interrupted lock run.** The first lock run, 20261217T225533456849Z, was stopped by hand overnight after six of eight models had been saved. No cutoff or lock had been written. A restart, 20261218T092130622810Z, failed immediately because the code refused to overwrite saved models. Commit 58a6c5f let the lock run reuse saved models; it changes only how an interrupted run restarts. Run 20261218T092210478125Z reused the six saved models, trained the remaining two (repeat20, both seeds) and wrote the lock (SHA-256 5d5371f9…3a3c782e). The lock was committed in 5812545 before the test banks were generated.
* **Test and scoring.** Test banks 20261218T092944613835Z (nominal) and 20261218T093113893330Z (shift). Single scoring run 20261218T093240719552Z, with no failures and no reruns.
* **Generator replacements.** Six test scenes and seven training or calibration scenes needed a replacement geometry under the outcome-blind rule. Every replacement is logged.

## Primary result

Paired percentile 95% intervals come from 5,000 whole-scene bootstrap draws within domain, with equal domain weights. 200 nominal and 200 shifted test scenes.

|Held-out shapes called bridges|Pooled|Nominal|Shifted|
|---|---:|---:|---:|
|**targeted20 − repeat20 (primary)**|**−12.1 [−14.5, −9.7]**|−10.9 [−14.1, −7.8]|−13.4 [−17.2, −9.6]|
|Connected sensitivity|+0.4 [−1.6, +2.4]|−0.8 [−3.2, +1.9]|+1.6 [−1.5, +4.8]|
|Open pair called bridge|−2.6 [−5.1, −0.1]|−3.2 [−7.5, +1.0]|−2.0 [−4.5, +0.2]|
|Ideal observer, held-out pairs|+0.3 [−0.4, +1.0]|+0.5 [−0.6, +1.6]|+0.1 [−0.8, +1.0]|

The upper limit is below zero, so by the protocol's rule aimed angles beat repeated exposures at equal dose.

## All arms

|Pooled over nominal and shifted|base15|uniform20|targeted20|repeat20|
|---|---:|---:|---:|---:|
|Held-out shapes called bridges|35.6%|28.8%|36.1%|48.2%|
|Connected sensitivity|82.1%|82.2%|79.1%|78.7%|
|Ideal observer, held-out pairs|96.6%|96.7%|97.2%|96.9%|

|Change in held-out shapes called bridges|Pooled|Sensitivity change|
|---|---:|---:|
|uniform20 − base15|−6.8 [−9.2, −4.4]|+0.1 [−2.4, +2.4]|
|targeted20 − base15|+0.5 [−1.8, +2.8]|−3.0 [−5.5, −0.6]|
|targeted20 − uniform20|+7.3 [+4.7, +10.0]|−3.1 [−5.5, −0.6]|
|repeat20 − base15|+12.6 [+10.0, +15.2]|−3.4 [−5.9, −1.1]|

## Secondary findings

* **Information was nearly equal.** The ideal observer classified 96.6% to 97.2% of held-out pairs correctly in every arm, and no contrast moved it by more than 0.6 points. Five extra exposures add little information about these breaks, wherever they point. The large differences between arms are differences in how well each classifier uses the data.
* **Repeats hurt.** Repeating one view raised held-out alarms by 12.6 points over the baseline and lowered within-pair ranking (−2.7 [−5.1, −0.2]). The extra exposures carry real photons, so the loss comes from the reconstruction and classifier, not from the data.
* **Aimed views were inconsistent.** Against the baseline, targeted20 was worse on nominal geometry (+7.4 [+4.1, +10.7]) and better on shifted geometry (−6.4 [−9.8, −3.1]), where it also lost 6.5 points of sensitivity. Pooled, the two cancel.
* **Uniform spacing helped in both domains.** uniform20 lowered held-out alarms on nominal (−5.1) and shifted (−8.6) geometry without a sensitivity cost.

## Interpretation

The protocol's primary contrast compared aimed and repeated views because, at equal dose, the only difference is angle. That contrast came out clearly in favour of aimed views. The other arms show that this happened because repeated views degraded the classifier, not because aimed views improved it.

A plausible explanation, not tested here, is reconstruction. Filtered backprojection and the fixed CNN both assume evenly spaced angles. Repeating a view, or clustering five near the axis, makes the angular sampling uneven and adds streaks, and the more uneven the sampling, the worse the classifier did. Uniform spacing keeps the pipeline in the conditions it was built for. Since the ideal observer saw almost no difference in information, a reconstruction that weights angles correctly might remove most of the gap between arms.

For practice, this study supports adding evenly spaced views. It does not support aiming extra views at the joint with this pipeline.

## Limits

Simulated 2D data on the study projector, with known joint pairs. One fixed CNN trained on 15-view uniform reconstructions is used for every arm, which may disadvantage the uneven arms. Each arm's classifier is trained separately, so an arm's result includes its training. The aimed offsets came from a pilot with an earlier detector. No electrical, physical or production claim. Keys 190000–195199 and their retry ranges are retired.

## Reproduction

    .cpu\Scripts\python.exe -m src.log_run src.angle_bank train          (then cal_nominal, cal_shift)
    .cpu\Scripts\python.exe -m src.log_run src.angle_score --lock
    .cpu\Scripts\python.exe -m src.log_run src.angle_bank test_nominal   (then test_shift)
    .cpu\Scripts\python.exe -m src.log_run src.angle_score 5d5371f97991e71cc7972907963d0c831289e78dc99fd701c87339103a3c782e

Weights and banks stay local. Verify them against the digests in the lock.
