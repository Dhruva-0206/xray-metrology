# 3D cone-beam ideal-observer check

Recorded before generating any confirmatory scene for this study.

## Question

Every earlier study used 2D slices. In 2D, the [stress-tested holdout](final_study.md) found a gap between the patch classifier and the exact ideal observer on held-out break shapes. Under the standard condition the classifier ranked a bridge above its matched break in 0.868 of pairs, against 0.967 for the ideal, so it kept 0.79 of the ideal's advantage over chance.

Real boards are 3D, and a slice can miss a break that runs out of plane. This study asks two things:

* With 15 circular-orbit cone-beam views, how much information is there to tell a bridge from a matched break?
* How much of it does a learned 3D classifier keep on break shapes it never saw?

## Simulation

[src/cone_bank.py](../src/cone_bank.py):

* **Volumes.** 64³ voxels with 3× supersampled occupancy per axis. Two superellipsoid joints are joined by a rectangular neck of random width and thickness. The joint axis is tilted up to ±15° out of the orbit plane.
* **Matched versions.** Each scene has eight versions with equal solder volume, checked to the voxel: open, bridge, shaved bridge, a central cut, two random cut families, and the held-out staircase and void-chain families. Severing is checked with 26-connectivity. The material removed for an open joint or a cut is placed back in the flanks or near the neck, as in 2D.
* **Acquisition.** 15 views over 360°, source 100 voxels from the rotation centre, 72 × 72 detector of 1-voxel bins at the centre. Ray integrals use trilinear samples every 0.5 voxel. Attenuation is 0.04 per voxel of solder, the detector blur σ is 0.5 bins, and Poisson counts are drawn at 2,000 and 20,000 photons per bin.
* **Domains.** Mid-plane: the joint pair sits within 2 voxels of the orbit plane. Off-plane: it sits 10–14 voxels above or below it, where cone-beam sampling is incomplete. Training and calibration mix both.
* **Reconstruction.** FDK with a Ram-Lak filter, sampled on a 13 × 33 × 81 patch aligned to the two known joint centres (0.5-voxel spacing across and along the neck).
* **Ideal observer.** The exact Poisson log-likelihood ratio of bridge against each matched break, computed from the noiseless expected counts. It bounds within-pair ranking.

## Detectors

[src/cone_score.py](../src/cone_score.py):

* **Learned classifier.** Two 3D convolution blocks with a position-aware linear read-out, on a 9 × 17 × 33 crop around the neck, plus a flux channel. Training: 12 epochs of AdamW (learning rate 10⁻³, weight decay 10⁻²) with random joint swaps. Training versions are the three controls, the central cut and the two random cut families, the same split as 2D. Three seeds are averaged, with a joint-swap average at test time.
* **Placement baseline.** Mean reconstructed density in the neck core. It reads where material sits, not whether it connects.
* **Development.** Throwaway keys 200000–200899 (runs 20261218T094945438946Z, 20261218T100056178807Z and 20261218T100259049605Z). A 3D version of the 2D network with global pooling never left the base rate, so I replaced it with the head above. With one seed and cutoffs set on the evaluated sets (run 20261218T104321254402Z), it kept 0.92 of the ideal advantage on held-out shapes, against 0.79–0.81 for placement. No confirmatory key was used in development.

## Keys and operating points

* Training 201000–202199 (1,200 scenes, mixed). Calibration 202500–202799 (300, mixed). Test 203000–203299 (mid-plane) and 203500–203799 (off-plane).
* Geometry validity failures use key + 100000 × attempt.
* Each detector gets the highest cutoff keeping 80% of connected cases on calibration. Cutoffs, calibration-score hash and model digests are written to `docs/cone_lock.json` and committed before any test scene is generated.

## Endpoints

Use percentile intervals from 5,000 whole-scene draws within each domain (seed 203999), with mid-plane and off-plane weighted equally.

**Primary.** On held-out break shapes, ideal within-pair accuracy minus the learned classifier's (the gap).
* If the lower limit is above zero, the 3D classifier leaves measurable information unused.
* If the upper limit is below 0.099, the gap is smaller than in 2D. This is a descriptive comparison with a fixed published number, not a paired test.

**Secondary,** without multiplicity adjustment:
* the fraction of the ideal's advantage kept, (2AFC − 0.5)/(ideal − 0.5), against 0.79 in 2D;
* the same quantities for the placement baseline, and the classifier minus placement;
* the central-cut gap;
* sensitivity, held-out breaks called bridges, and open joints called bridges at the locked cutoffs;
* each result by domain, to see whether the off-plane cone-beam loss matters.

## Limits

* The simulator is simple: monochromatic, no scatter, no board, idealised FDK geometry and known joint centres.
* The volume is coarse (64³), and the 2D and 3D simulators differ in more than dimension, so the 2D comparison is descriptive.
* Because of the development change, the classifier architecture differs from 2D.
* Retire all keys afterwards.
