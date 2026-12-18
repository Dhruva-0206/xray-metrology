# 3D cone-beam ideal-observer check

18 December 2026 · [Protocol](cone_protocol.md) · [Lock](cone_lock.json) · [Summary](results/cone-summary.csv) · [Intervals](results/cone-intervals.csv)

**The prespecified primary criterion was met on both counts.** On held-out break shapes in 3D, the learned classifier ranked a bridge above its matched break in **96.3%** of pairs, against **99.6%** for the exact ideal observer. The gap of **3.3 points [2.5, 4.1]** is above zero, so the classifier leaves measurable information unused. It is also below the 9.9-point gap measured in 2D. The classifier kept **0.93 [0.92, 0.95]** of the ideal's advantage over chance, against 0.79 in 2D. At the locked cutoff it called **6.4%** of held-out breaks bridges, at 81.1% sensitivity. A placement baseline called 92.8% of them bridges.

## Question

All earlier studies worked on 2D slices. Real boards are 3D, and a break can run out of the plane of a slice. This study asks:

* How much information do 15 circular-orbit cone-beam views carry for telling a bridge from a matched break?
* How much of it does a learned 3D classifier keep on break shapes it never saw?

## Method

* **Volumes.** 64³ voxels. Each scene has two superellipsoid joints and a rectangular neck tilted up to ±15° out of the orbit plane. There are eight versions with equal solder volume: open, bridge, shaved bridge, a central cut, two random cut families, and the held-out staircase and void-chain families. Severing is checked with 26-connectivity.
* **Acquisition and reconstruction.** 15 views over 360° at 2,000 and 20,000 photons per detector bin. FDK reconstruction, sampled on a patch aligned to the known joint centres.
* **Domains.** Mid-plane: the pair sits within 2 voxels of the orbit plane. Off-plane: it sits 10–14 voxels away, where cone-beam sampling is incomplete. 300 test scenes each.
* **Detectors.**
  * A 3D classifier: two convolution blocks and a position-aware linear read-out, three seeds averaged, trained on 1,200 mixed scenes using controls, central cuts and two random cut families.
  * A placement baseline: mean reconstructed density in the neck core.
  * Each detector uses the highest cutoff keeping 80% of connected cases on 300 calibration scenes.
* **Ideal observer.** The exact Poisson likelihood ratio of bridge against each matched break, from the noiseless expected counts.

## Integrity record

* **Protocol.** The protocol and code were committed in cf965a2 before any confirmatory scene existed. Development used throwaway keys 200000–200899. It replaced a globally pooled 3D network that never left the base rate, and the protocol records that change.
* **Training and calibration.** Training bank 20261218T104529973706Z, calibration bank 20261218T111500521815Z.
* **Lock.** Lock run 20261218T112237335002Z wrote the lock (SHA-256 aa55d758…20b56f9f), committed in e966171 before the test banks were generated.
* **Test and scoring.** Test banks 20261218T113233099087Z (mid-plane) and 20261218T113940612339Z (off-plane). Single scoring run 20261218T114656075832Z, with no failures and no reruns.
* **Generator replacements.** 202 scenes needed a replacement geometry under the outcome-blind rule: 126 training, 33 calibration and 43 test. 186 came from the two random cut families, mostly because the material put back near the neck reconnected it. Every replacement is logged.

## Primary result

Percentile 95% intervals come from 5,000 whole-scene bootstrap draws within domain, with equal domain weights.

|Held-out shapes|Pooled|Mid-plane|Off-plane|
|---|---:|---:|---:|
|Ideal observer, pairs ranked correctly|99.6% [99.3, 99.8]|99.8%|99.4%|
|Classifier, pairs ranked correctly|96.3% [95.5, 97.1]|96.5%|96.1%|
|**Gap (primary)**|**3.3 [2.5, 4.1]**|3.3 [2.2, 4.5]|3.3 [2.2, 4.6]|
|Fraction of the ideal's advantage kept|0.93 [0.92, 0.95]|0.93 [0.91, 0.96]|0.93 [0.91, 0.96]|

The lower limit is above zero, so the 3D classifier leaves measurable information unused. The upper limit is below 9.9, the 2D gap in the [stress-tested holdout](final_study.md) under its standard condition. By the protocol's rule the gap is smaller than in 2D, and that comparison is descriptive.

## Classifier against placement

|Pooled|Classifier|Placement|Difference|
|---|---:|---:|---:|
|Gap to the ideal, held-out shapes|3.3|9.0|−5.7 [−7.3, −4.1]|
|Fraction of the ideal's advantage kept|0.93|0.82|n/a|
|Held-out breaks called bridges|6.4%|92.8%|−86.4 [−88.8, −83.9]|
|Connected sensitivity|81.1%|78.0%|+3.1 [+0.1, +6.3]|
|Open pairs called bridges|4.5%|34.6%|n/a|
|Gap to the ideal, central cut|6.2|16.3|n/a|

## Secondary findings

* **The 3D task carries more information than the 2D one.** With 15 views, the ideal observer missed fewer than 1 in 100 held-out pairs. Off-plane joints lost almost nothing: 99.4% against 99.8% mid-plane. On these scenes, incomplete cone-beam sampling barely limits the information available.
* **Ranking and threshold agree.** In 2D, the classifier ranked pairs well but needed a consistent threshold across scenes to reduce alarms. In 3D it did both: held-out breaks called bridges fell from 92.8% for placement to 6.4%, with higher sensitivity.
* **Off-plane joints cost some sensitivity.** At the shared cutoff, sensitivity was 83.7% mid-plane and 78.5% off-plane. Held-out alarms were 5.7% and 7.2%.
* **Training families were harder than held-out ones.** The random cut families the classifier trained on left a larger gap (8.5 and 10.1 points mid- and off-plane, point estimates) than the held-out staircase and void-chain shapes. Some random cuts are hairline slits a few voxels across, near the resolution of a 64³ volume.

## Interpretation

The main result is that a learned 3D classifier comes close to the ideal on break shapes it never saw. It keeps about 93% of the ideal's advantage over chance, and the remaining gap is 3.3 points.

Two cautions apply to the comparison with 2D:

* **Different simulators.** The 2D and 3D simulators differ in more than dimension: volume size, the neck's cross-section, reconstruction, and the classifier's design. The comparison shows that the gap need not grow in 3D. It does not isolate why the gap is smaller.
* **Easier task.** The ideal observer is near its ceiling in 3D, so the task is easier, and the placement baseline also keeps more of the ideal's advantage (0.82) than the 2D classifier did (0.79). A larger 3D share is partly an easier task, not only a better detector. The fraction of the ideal's advantage adjusts for the ceiling, but it cannot remove that difference.

## Limits

* Simulated 3D data on a coarse 64³ grid: monochromatic, no scatter, no board, idealised FDK geometry.
* Known joint centres. One break per scene, and one circular orbit.
* The classifier architecture was changed during development, as recorded above.
* No electrical, physical or production claim.
* Keys 200000–203799 and their retry ranges are retired.

## Reproduction

    .cpu\Scripts\python.exe -m src.log_run src.cone_bank train        (then cal)
    .cpu\Scripts\python.exe -m src.log_run src.cone_score --lock
    .cpu\Scripts\python.exe -m src.log_run src.cone_bank test_mid     (then test_off)
    .cpu\Scripts\python.exe -m src.log_run src.cone_score aa55d758d6119b5bddcded387db0f86124326aa5f6a6eb7cf145eb7a20b56f9f

Weights and banks stay local. Verify them against the digests in the lock. Generation uses six worker processes; more can run out of memory on a 16 GB machine.
