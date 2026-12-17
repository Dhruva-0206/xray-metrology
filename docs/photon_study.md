# Equal-photon acquisition on fresh simulated scenes

18 December 2026 · [Protocol](photon_protocol.md) · [Per-domain and flux results](results/photon-summary.csv) · [Paired intervals](results/photon-paired.csv)

The experiment did not establish that buying ten adaptive angles improves weighted classification loss over ten repeated exposures at the same expected incident photon budget. This comparison addresses the V3 acquisition policy. The interrupted-neck detectors remain a separate 15-view study.

## Measurement and controls

Protocol commit 960701f preceded generation. Keys 110000–110159 and 111000–111159 cover 160 nominal and 160 shifted geometries. Both open/connected twins and both fluxes stay together, giving 1,280 paired cases from 320 independent clusters. Each domain contains 320 bridges and 320 opens. The shift changes orientation, body shape and surrounding pads together.

Every arm starts from the same 15 uniform views with expected incident fluence F of 2,000 or 20,000 photons per detector bin per view. Matched arms spend exactly 25F (50,000 or 500,000 per bin). The 15F scout is an unmatched context control. These are expectations before transmission. Actual Poisson counts, absorbed dose, motion and scan times may differ.

* Repeat buys independent counts at ten distinct existing scout angles, spread around the half-turn with phase rotating by scene. The repeated columns enter separately. No previously measured photons are copied into the added observations.
* Adaptive selects ten previously unseen angles sequentially from the template separation forecast. Uniform splits widest gaps. Static keeps the original ranking. Random uses one seeded permutation per case. Strategies use shared counts when purchasing the same new angle.
* Concentrated adds independent expected fluence 2F/3 to every scout direction, pools the counts and reconstructs again using 5F/3. This changes the input flux and uses the locked 15-view detector. Flux settings differ from its exact fitting conditions. Treat this comparison as secondary.
* All 25-exposure policies share the initial reconstruction, fitted template library, 25-view boosted classifier and cutoff. The original integrated lock reconstructs historical models from original banks and verifies the fit. No new cases entered fitting or calibration. No confidence stops, price penalty or manual reviews. The model was trained on adaptive paths, so controls can suffer distribution mismatch. Repeated observations may reduce signal uncertainty without adding angle diversity.

## Results

Loss equals (5 × misses + false alarms) divided by cases. Pooled estimates give both domains equal weight. Values below use all 1,280 cases.

|Strategy|Distinct angles|Budget|Misses|Alarms|Loss|
|---|---:|---:|---:|---:|---:|
|Scout only|15|15F|142|78|.6156|
|Concentrated|15|25F|144|75|.6211|
|Repeat|15|25F|122|111|.5633|
|Adaptive|25|25F|123|107|.5641|
|Uniform|25|25F|142|76|.6141|
|Static|25|25F|121|98|.5492|
|Random|25|25F|130|83|.5727|

**Primary contrast.** Adaptive minus repeat was +0.00078 [−0.03828, +0.03828] per case. The extra miss cost five units and four fewer alarms saved four. The net difference was one unit. Nominal difference +0.00938 [−0.03750, +0.05938]. Shifted difference −0.00781 [−0.06875, +0.04688]. Paired percentile 95% intervals use 5,000 whole-scene draws within domain. No equivalence margin was specified.

The adaptive versus uniform contrast was −0.0500 [−0.0961, −0.0070]. Versus static it was +0.01484 [−0.00391, +0.03438]. These secondary comparisons are unadjusted. The static policy had the lowest observed pooled loss. Do not reselect a policy from this evaluation. An improvement over the lower-fluence scout cannot uniquely establish a benefit from selecting angles. The next study should isolate threshold choice using fresh keys and distinct calibration scenes.

## Reproduction

Use the existing CPU environment, integrated checkpoint lock and verified historical artifacts. Run from the D-drive repository root in a fresh outputs/photon_v1 location.

    .cpu\Scripts\python.exe -m src.log_run src.photon_bank
    .cpu\Scripts\python.exe -m src.log_run src.photon_score
    .cpu\Scripts\python.exe -m src.log_run tests

The two local banks contain feature arrays, ordered angle indices, keys, calls and truth. Validation checks common scouts, paths, actual allocated input flux, unique new angles, repeat indices, twin labels and scene identities. Keys are now retired. Keep the original independent V3 report unchanged.
