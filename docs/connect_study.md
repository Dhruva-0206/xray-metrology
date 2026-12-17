# A count-domain patch classifier for bridge connectivity

18 December 2026 · [Protocol](connect_protocol.md) · [Lock](connect_lock.json) · [Summary](results/connect-summary.csv) · [Paired contrasts](results/connect-paired.csv) · [Strata](results/connect-strata.csv) · [Post hoc check](results/connect-posthoc.csv)

**On fresh scenes with the familiar central cut, the new classifier called 18.5 points fewer cut necks bridges at unchanged sensitivity, and halved ordinary false alarms. The prespecified joint success criterion on held-out slit shapes was not met.** Unseen-shape alarms fell by 3.1 points with an interval crossing zero, while sensitivity rose 6.8 points. A post hoc matched-sensitivity check favoured the new classifier on unseen shapes at every level examined.

## What changed

Earlier detectors read features of a denoised CNN image and fitted templates. Development pilots showed that the 15 existing views carry much more bridge-versus-cut information than those detectors use. The ideal-observer bound averaged about 22% error at 2,000 photons and 9% at 20,000. The locked detector made about 45% errors on the same pairs. Ten best-placed extra angles would only lower the bound to about 15% and 5%. A channel ablation showed that the CNN image alone loses slit evidence that the raw reconstruction keeps.

The new method samples the raw FBP and the CNN image on a 33 × 81 grid aligned with the two known joint centres. It adds a flux indicator and trains a four-layer convolutional classifier on matched open, bridge, central-cut, flank and shaved controls. Three seeds are averaged. Shift geometry and the four new slit shapes never enter training.

## Integrity record

* Protocol and code were committed in fbe629d before generating study scenes. Training 20261217T194800541291Z (2,400 nominal scenes, 24,000 cases). Calibration 20261217T195237140465Z.
* Model training and cutoff lock 20261217T195306356277Z. Lock SHA-256 b371ebf5…b47bab952 was committed in 7e6928b before any test scene existed.
* Test banks 20261217T200208265323Z to 20261217T200352522924Z. No generator replacements were needed.
* Two scoring attempts failed before writing results: 20261217T200450678570Z (a five-variant mask applied to fifteen variants) and 20261217T200529639079Z (CSV columns differed between families). The second printed partial central-family rows to the console before failing. Both fixes touched indexing and file output only. Models, cutoffs and endpoints were unchanged, and the deterministic rerun 20261217T200612863028Z produced the reported results.
* Every method uses the highest cutoff retaining 80% of connected calibration cases. Comparators are the locked combined detector, the same 47-feature model refitted on this study's training scenes, and the V3 detector.

## Prespecified results

Intervals are paired whole-scene percentile 95% intervals (5,000 draws, seed 140903), with domains weighted equally. Changes are in percentage points, new classifier minus the named comparator.

|Endpoint|vs locked combined|vs same-data refit|vs V3|
|---|---:|---:|---:|
|**Primary**: unseen-slit alarms|**−3.1 [−6.5, +0.4]**|−1.4 [−4.6, +1.9]|−8.8 [−12.2, −5.4]|
|Connected sensitivity, unseen scenes|+6.8 [+4.0, +9.6]|+7.1 [+4.5, +9.8]|+3.8 [+0.9, +6.6]|
|**Central-cut alarms, fresh test scenes**|**−18.5 [−22.9, −14.3]**|−17.0 [−21.4, −12.8]|−36.0 [−40.6, −31.4]|
|Connected sensitivity, central scenes|+0.6 [−2.1, +3.4]|+1.8 [−1.2, +4.6]|+2.3 [−0.7, +5.3]|
|Central-cut alarms on unseen-shape scenes|−11.5 [−16.7, −6.3]|−10.2 [−15.2, −5.0]|−41.2 [−46.8, −35.3]|

The primary upper limit is above zero, so the success criterion failed. By domain, the unseen-slit change was −9.2 [−13.7, −4.9] nominal and +3.0 [−2.1, +8.2] shifted. Under shift the new model ran at 78.7% sensitivity against 67.5% for the combined detector. One calibration cutoff translated into a more sensitive operating point there, which inflates its alarm count.

|Central family|Sensitivity|Central cut called bridge|Open alarm|Flank alarm|Half-pixel bridges found|
|---|---:|---:|---:|---:|---:|
|Nominal, new|80.4%|24.5%|4.8%|7.0%|40.6%|
|Nominal, combined|80.9%|52.5%|10.7%|10.0%|35.6%|
|Shift, new|69.0%|22.8%|3.7%|2.5%|28.7%|
|Shift, combined|67.2%|31.8%|7.5%|8.0%|18.1%|

## Post hoc matched-sensitivity check

This analysis was added after scoring. It uses evaluation labels to place every method at 70%, 80% and 90% connected sensitivity on the unseen-shape scenes. Its cutoffs must never be deployed. At 80%, unseen slits were called bridges in 59.9% versus 72.5% of cases nominal, and 64.1% versus 72.8% shifted, new versus combined. The new classifier was lower at all six domain-level combinations.

## Interpretation

* **Clear gain on the trained interruption family.** On fresh scenes the new classifier more than halved central-cut false alarms in nominal geometry, from 52.5% to 24.5%, without losing sensitivity. The gain persisted under shift and against a same-data refit, so it reflects the representation, not data quantity.
* **Partial transfer to new shapes.** Offset, oblique, wavy and double slits remain hard. About 60% are still called bridges at 80% sensitivity. The confirmatory endpoint is inconclusive, and the descriptive check points in favour. Training on varied interruption shapes is the obvious next step, but that needs its own fresh test.
* **Mechanism.** The denoising network removes slit evidence. Keeping the raw reconstruction in the classifier recovers part of what the ideal observer says is available.

## Limits

Simulated 2D data, one projector and known joint centres. Connectivity labels refer to the simulated subpixel lattice. No electrical, physical or production claim. Retire keys 130000–147149 and their retry ranges.

## Reproduction

    .cpu\Scripts\python.exe -m src.log_run src.connect_bank train
    .cpu\Scripts\python.exe -m src.log_run src.connect_bank calibration
    .cpu\Scripts\python.exe -m src.log_run src.connect_score --lock
    .cpu\Scripts\python.exe -m src.log_run src.connect_bank central_nominal   (then central_shift, unseen_nominal, unseen_shift)
    .cpu\Scripts\python.exe -m src.log_run src.connect_score b371ebf5a318c7902fb366d44263d8d2629ddb9fa2e896970e195c1b47bab952
    .cpu\Scripts\python.exe -m src.log_run src.connect_posthoc

Model weights and banks stay local. CPU training is deterministic given the seeds, threads and library versions recorded in the run logs. Verify the file digests in the lock.
