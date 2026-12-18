<h1 align="center">Sparse-View X-ray Inspection of Solder Bridges</h1>

<p align="center">
  <strong>How many projections does a reliable inspection need?</strong><br>
  <em>Defect sensitivity, acquisition cost and the limits of apparent connectivity</em>
</p>

<p align="center">
  <a href="https://github.com/Dhruva-0206">Dhruva Chakrabarty</a><br>
  Independent undergraduate research · Computational imaging and hardware assurance
</p>

<p align="center">
  <a href="#abstract">Abstract</a> ·
  <a href="#method">Method</a> ·
  <a href="#results">Results</a> ·
  <a href="#controls">Controls</a> ·
  <a href="#transfer">Transfer</a> ·
  <a href="#physical">Real images</a> ·
  <a href="#reproduce">Reproduce</a> ·
  <a href="docs/README.md">Research notebook</a>
</p>

![A simulated solder-joint pair, 15 X-ray projections, filtered backprojection and a close-up of the reconstructed gap](docs/figures/inspection.png)

*Figure 1. A synthetic pair with a three-pixel bridge, imaged at 15 angles. The sinogram shows the central 88 of 128 detector bins. The last panel enlarges the filtered backprojection before neural enhancement. The input and measurements come from the same simulated case.*

<a id="abstract"></a>
## Abstract

A thin connection between adjacent solder joints can disappear during reconstruction. A narrow interruption can also look continuous. Both errors matter when an inspector has to decide whether to release a part or acquire another X-ray view.

This project studies that decision for a prelocalized pair in a two-dimensional CT simulation. A residual convolutional network enhances the reconstruction. A classifier combines the shape of the gap with evidence from the measured projections. On **800 previously unseen geometries**, a fixed 15-view detector achieved **79.0% sensitivity** and **87.25% specificity**. Its estimated inspection cost was lower than that of adaptive scanning with a 95% confidence stop, but the paired interval included zero.

A separate experiment exposed a more fundamental limitation. When a simulated bridge was cut and its material redistributed beside the opening, the detector still reported a connection in **644 of 960 cases**. A follow-up detector trained on interrupted bridges reduced false alarms on unfamiliar breaks, but it also missed more connected pairs. The [transfer study](#transfer) quantifies this tradeoff.

[Study protocol](docs/final_v3_protocol.md) · [Independent evaluation](docs/final_v3.md) · [Equal-material controls](docs/material_controls.md) · [Critical review](docs/final_referee_review.md)

### Key findings

| Question | Answer on fresh, locked-protocol test scenes |
|---|---|
| Do 25 views beat 15? | **No.** With a cost-calibrated threshold, 15 views beat 25 adaptively chosen views: loss −0.032 [−0.056, −0.008]. The apparent benefit of extra views was a threshold effect worth about ten times any angle or photon effect. Miss reduction is bought with lower specificity. [Study](docs/threshold_study.md) |
| Why are interrupted bridges called connected? | The 15 views carry far more bridge-versus-cut information than earlier detectors used. The denoising network discards part of it. [Study](docs/connect_study.md) |
| Can a detector recover that information? | **Largely, on familiar breaks.** A classifier on raw and enhanced reconstruction patches more than halved nominal central-cut false alarms (52.5% → 24.5%) at unchanged sensitivity. Trained on the central cut alone, it did not confirm transfer to new slit shapes. [Study](docs/connect_study.md) |
| Does it work on unseen break shapes and realistic conditions? | **Yes, in simulation.** Trained on varied break shapes with randomised projector and beam physics, it called 25.2 points fewer never-seen break types bridges [−27.2, −23.2] at unchanged sensitivity. The gain held across nine conditions: an independent projector, fan beam, beam hardening with scatter, joint-centre error and two out-of-range settings. [Study](docs/final_study.md) |
| Do aimed extra views help that classifier? | **No net gain.** At equal dose, five views aimed near the joint beat five repeats of one view (−12.1 points [−14.5, −9.7]), but only because repeats hurt. Aimed views matched the 15-view baseline. Five uniformly spaced extra views helped most (−6.8 [−9.2, −4.4]). The ideal observer barely separated the four acquisitions. [Study](docs/angle_study.md) |
| Does the gap to the ideal observer carry over to 3D? | **No, it narrows.** With 15 cone-beam views on simulated 3D volumes, a learned 3D classifier ranked 96.3% of held-out pairs correctly against 99.6% for the ideal. That keeps 0.93 [0.92, 0.95] of the ideal's advantage, against 0.79 in 2D, and the gap is 3.3 points [2.5, 4.1]. It called 6.4% of held-out breaks bridges at 81% sensitivity. The 3D task is also easier, so the comparison is descriptive. [Study](docs/cone_study.md) |

> **Scope.** Bridge labels come from the synthetic generator. FICS and SegPCBX supply physical X-ray images for separate localization and measurement studies. Electrical continuity on manufactured boards remains unverified.

## Research questions

| Question | Experiment | Finding |
|---|---|---|
| When are extra projections worth buying? | [Fixed and sequential policies](docs/acquisition_cost.md) | The answer changes with the geometry distribution and assumed cost of a miss. |
| What happens when the joint geometry changes? | [Independent nominal and shifted cohorts](docs/final_v3.md) | Fixed-view sensitivity fell from 85.6% to 72.4%. |
| Can the detector distinguish a bridge from a narrow break? | [Five matched configurations](docs/material_controls.md) | A central cut triggered far more false alarms than the same material placed on the flanks. |
| Do better masks produce better gap measurements? | [PCB9 boundary ablation](docs/hybrid.md) | On 299 shared pairs, SAM 3 refinement reduced mean absolute error by only 0.024 pixels. |
| Is angle choice or photon count worth more? | [Equal-photon comparison](docs/photon_study.md) | Ten adaptive angles were no clearly better than ten repeat exposures of the same views. |
| Can a calibrated threshold replace extra measurements? | [Threshold-only decisions](docs/threshold_study.md) | Yes. With a cost-calibrated cutoff, 15 views beat 25 adaptive views, at lower specificity. |
| Can a classifier recover connectivity evidence? | [Count-domain patch classifier](docs/connect_study.md) | Central-cut false alarms fell from 52.5% to 24.5% at unchanged sensitivity. Transfer to new slit shapes was not confirmed. |

<a id="method"></a>
## Method

### 1. Generate matched inspection cases

Each scene contains a pair of curved joints, nearby pads and a trace. An open pair and its bridged twin share the same underlying geometry. The simulator checks connectivity at subpixel resolution before rendering a 128 × 128 attenuation image. Bridge width, separation, orientation, blur and photon count vary across cases.

The forward model rotates the image and integrates attenuation along parallel rays. It converts line integrals to transmission, applies detector blur and draws Poisson counts. Each scan starts with 15 projections spaced 12° apart over a half-turn. The candidate grid contains 120 angles.

[Scene generator](src/bridge_v2.py) · [Projection and reconstruction operators](src/pilot.py) · [Matched measurement bank](src/stopping_bank.py)

### 2. Make a bridge decision

| Stage | Computation | Implementation |
|---|---|---|
| Reconstruct | Ramp-filtered backprojection followed by a residual CNN | [Reconstruction](src/pilot.py) · [CNN](src/train.py) |
| Estimate geometry | Fit opposing surfaces using intensity profiles away from the possible connection | [Surface fit](src/fit_surfaces.py) |
| Predict measurements | Project 12 candidate shapes covering three gap offsets and four connection states | [Shape mixture](src/shape_mix.py) |
| Combine evidence | Use 26 inputs including gap shape, image preference, count evidence and scanner settings | [Features](src/sensitivity_bank.py) · [Ablations](docs/sensitivity.md) |
| Decide | Apply a gradient-boosted classifier with a locked operating threshold | [Checkpoint models](src/integrated.py) · [Selected detector](src/selected_detector.py) |

The **primary method stops after 15 views**. Its raw decision threshold is 0.46954. Temperature scaling is used to report confidence. The thresholds were set on separate calibration scenes. The final test never selected a new threshold.

### 3. Compare acquisition policies

The adaptive controller forecasts how differently an open and a connected joint would appear at each unused angle. It chooses the largest predicted separation, reads that projection and updates the weights assigned to plausible shapes. The initial reconstruction and fitted surfaces stay fixed. The classifier can reconsider its call at 15, 16, 17, 18, 20 and 25 views.

The controls include uniform gap splitting, random unused angles and a physics ranking fixed after the first scan. All policies share the same noisy measurement for a given case and angle. The checkpoint models were trained on adaptive trajectories, which may favor that strategy.

[Controller](src/adaptive.py) · [Causal read interface](src/integrated_bank.py) · [Stopping study](docs/stopping.md) · [End-to-end evaluation](docs/integrated.md)

### 4. Freeze the comparison

A development sweep compared 33 policies under 210 combinations of prevalence, miss penalty and acquisition price. The selection rule favored fewer views within one paired standard error of the lowest estimated cost. It selected the initial 15-view scan. The rule, model hashes and final evaluation protocol were recorded before generating the holdout.

| Evaluation property | Specification |
|---|---|
| Independent units | 400 nominal and 400 shifted geometries |
| Cases per geometry | Open and connected twins, each at 2,000 and 20,000 photons per bin per view |
| Total | 3,200 inspection cases, 1,600 per domain |
| Shift | Larger absolute orientation, changed joint shape and rectangular neighboring pads |
| Primary contrast | Cost of 15 views minus cost of adaptive 95% stopping |
| Uncertainty | 5,000 paired resamples of whole geometries within each domain |

[Selection record](docs/acquisition_selection.json) · [Protocol](docs/final_v3_protocol.md) · [Evaluation code](src/final_v3_score.py)

<a id="results"></a>
## Independent synthetic results

![Sensitivity by bridge width for nominal and shifted cases, with a paired cost interval crossing zero for the pooled comparison](docs/figures/holdout.png)

*Figure 2. Sensitivity declined most sharply for narrow bridges under geometry shift. In the cost panel, negative values favor the fixed scan. The pooled interval spans zero.*

| Domain | Policy | Mean views | Missed bridges | False alarms | Sensitivity | Specificity |
|---|---|---:|---:|---:|---:|---:|
| Nominal | **Fixed 15** | 15.00 | 115 | 125 | 85.63% | 84.38% |
| Nominal | Adaptive 95% | 19.76 | 125 | 124 | 84.38% | 84.50% |
| Nominal | Adaptive 25 | 25.00 | 125 | 124 | 84.38% | 84.50% |
| Shifted | **Fixed 15** | 15.00 | 221 | 79 | 72.38% | 90.13% |
| Shifted | Adaptive 95% | 19.52 | 186 | 123 | 76.75% | 84.63% |
| Shifted | Adaptive 25 | 25.00 | 185 | 127 | 76.88% | 84.13% |

Each row includes 800 connected and 800 open cases. Under shift, adaptive 95% stopping caught **35 additional bridges** and produced **44 additional false alarms**. The fixed detector identified only 47 of the 160 shifted half-pixel bridges. Its ROC AUC remained 0.918, illustrating why a ranking metric alone can obscure failures at the operating threshold.

### What does an extra view buy?

The reference scenario assigns one loss unit to a false alarm, five to a missed bridge and 0.01 to each projection beyond the common initial scan. These are hypothetical costs. The two domains and both classes receive equal weight.

$$
L = \frac{5N_{\mathrm{miss}} + N_{\mathrm{alarm}}}{N_{\mathrm{cases}}}
+ 0.01(\overline{V} - 15)
$$

| Pooled comparison | Fixed 15 | Adaptive 95% |
|---|---:|---:|
| Misses | 336 | 311 |
| Alarms | 204 | 247 |
| Additional projections across all cases | 0 | 14,861 |
| Mean loss per case | 0.5888 | 0.6096 |

The **primary result** was an estimated cost difference of **−0.0208** with a paired 95% interval of **[−0.0553, +0.0140]**. The experiment was inconclusive on cost superiority. The fixed scan uses 40% fewer projections than a 25-view scan. Physical dose and scanner time were not measured.

[All 33 policies](docs/results/v3-summary.csv) · [Paired comparisons](docs/results/v3-paired.csv) · [Width and flux breakdowns](docs/results/v3-strata.csv) · [Cost interpretation](docs/final_referee_review.md)

<a id="controls"></a>
## Does the detector recognize connectivity?

Adding a bridge also adds attenuating material. A classifier could exploit that correlation. To investigate, a separate stress test used **480 fresh geometries and 4,800 scans**, with five configurations per geometry and two photon levels.

![Five simulated variants and their positive-call rates. The disconnected central cut was classified as a bridge in 67.1 percent of cases.](docs/figures/controls.png)

*Figure 3. The intact bridge, central cut and flank deposit have equal integrated attenuation. The open pair and shaved bridge form a second equal-material comparison. Images show one example. Rates summarize 960 cases per configuration.*

The central cut increased false alarms by **55.31 percentage points** relative to ordinary open pairs (95% interval 51.15–59.48). Moving the same material to the flanks produced a 12.1% false-alarm rate, close to the original 11.8%. Total material alone cannot explain the calls. The detector is particularly vulnerable to disconnected structures that resemble an intact neck.

A secondary ideal-observer analysis found that some failures occurred even when the simulated measurements could distinguish two fully specified alternatives. The observer was given the exact candidate shapes. A practical inspector lacks that information.

[Control protocol](docs/material_protocol.md) · [Generator](src/material_bank.py) · [Analysis and limitations](docs/material_controls.md) · [Paired score comparisons](docs/results/material-contrasts.csv)

<a id="transfer"></a>
## Can a detector learn to recognize a break?

The central-cut failure motivated two changes. First, a new image feature measures the strongest continuous path through the reconstructed gap. A path is only as strong as its weakest pixel. Second, the detector compares measured counts against templates of both intact and interrupted connections. Together these changes extend the feature set from 26 to 47. Hard-negative training adds interrupted examples that look connected but have no continuous path on the simulation grid.

### Training and calibration

Four boosted classifiers separated the effects of the new features and hard negatives. The study used 320 fitting scenes, 120 calibration scenes and 320 evaluation scenes. Every detector received the same 15 projections. Thresholds targeted 80% sensitivity on calibration data. The original V3 holdout stayed closed.

![False alarms for disconnected cuts at equal observed sensitivity, alongside performance at locked calibration thresholds](docs/figures/neck.png)

*Figure 4. The left panel uses evaluation labels for a descriptive comparison at 80% sensitivity. The right panel applies locked calibration thresholds. Only the latter measures transfer of the operating point.*

With locked thresholds, the combined model flagged **293 of 640** central cuts, down from **380** for recalibrated V3. The paired reduction was 13.59 percentage points (95% interval 9.06–18.28). Sensitivity increased from 70.94% to 75.86%, while false alarms on ordinary opens increased from 6.56% to 11.09%.

[Training protocol](docs/neck_protocol.md) · [Feature design and ablations](docs/neck_study.md) · [Model lock](docs/neck_lock.json) · [Results](docs/results/neck-summary.csv)

### Transfer to unfamiliar interruptions

A second experiment used the saved detectors and cutoffs on **300 new geometries and 9,000 scans**. Each included two photon levels, five familiar configurations and ten controlled variants. The primary comparison covered 4,800 disconnected cases with offset, oblique, wavy or double cuts. The material removed from each slit was restored locally or on the flanks. The centered width control was excluded from the primary endpoint.

![False alarms on four unseen slit geometries and a centered reference, comparing recalibrated V3 with the combined model](docs/figures/unseen.png)

*Figure 5. Each example shows the same simulated joint geometry. Rates average both material redistribution strategies. Parent gaps were restricted to 1.5–6.5 pixels so the slits fit between the joint bodies.*

| Locked detector | False alarms on unseen cuts | Sensitivity on connected pairs | Intact score higher than cut |
|---|---:|---:|---:|
| Original V3 cutoff | 74.83% | 80.75% | 67.57% |
| Recalibrated V3, primary comparator | 71.17% | 77.25% | 67.57% |
| Hard negatives only | 66.02% | 75.25% | 71.40% |
| New features and hard negatives | 67.31% | 74.67% | 73.34% |

The combined detector produced **185 fewer false alarms and 31 additional misses** than recalibrated V3. The pooled false-alarm reduction was 3.85 percentage points (95% interval 1.40–6.23). The shifted-domain interval included zero. Even a narrower centered slit caused frequent errors. The results leave open whether the detector can distinguish unfamiliar interruptions reliably enough to justify replacing the frozen baseline.

[Transfer protocol](docs/unseen_protocol.md) · [No-retraining evaluation](docs/unseen_study.md) · [Paired intervals](docs/results/unseen-paired.csv) · [Live inference](src/neck_live.py)

<a id="physical"></a>
## Physical X-ray studies

The physical branch asks whether candidate locations and apparent gaps remain measurable when image conditions change. It does not provide training labels for the synthetic bridge detector.

| Study | Evaluation | Observation |
|---|---|---|
| FICS | 12 regions across 81 reconstructed slices | Registered measurement coverage fell from 91.7% near the reference to 55.2% at offsets of 16–40 slices. |
| SegPCBX localization | Two spatial folds across six PCB9 images and 422 solder annotations | Intensity filtering matched 387 annotations among 595 proposals, giving 91.7% recall and 0.761 F1. |
| SegPCBX metrology | 618 annotated neighbor edges | Filtering retained 535 edges. On the 531 pairs shared with the disk baseline, both methods had 1.608 px mean absolute error. |
| SegPCBX depth | Mutual nearest locations on aligned TIFFs | 464 of 610 eligible measurements survived a one-slice offset. Only 157 survived four slices away. |

SAM 3 was evaluated separately using text, visual examples and negative prompts. In a matched comparison of 299 filtered pairs, mask refinement changed gap error from 1.716 to 1.692 px. Improvement varied across adjacent depths. These results motivated reporting measurement coverage alongside conditional error.

[Physical validation](docs/physical_validation.md) · [SAM 3 prompts](docs/sam3_visual.md) · [Prompt robustness](docs/sam3_negative_results.md) · [Depth analysis](docs/depth.md) · [Recovery study](docs/recovery.md)

## How the research evolved

| Stage | Question that changed the approach |
|---|---|
| [V1 · Clearance metrology](docs/measurement_results.md) | How much error comes from the measurement algorithm? Linear interpolation reduced CNN 1 clearance errors from 48 to 3 in the pilot. These were separate joints with positive gaps. |
| [V2 · Bridge verification](docs/independent_test.md) | Does projection evidence improve decisions under a review limit? Fusion reduced alarms but increased automatic misses. The primary criterion failed. |
| [V3 · Acquisition](docs/final_v3.md) | When does the decision benefit justify another projection? The frozen 15-view policy was competitive, with a clear sensitivity tradeoff under shift. |
| [Equal-material stress test](docs/material_controls.md) | Would a narrow break still trigger a bridge call? The observed failure motivated explicit interrupted-neck controls. |
| [Connectivity and transfer](docs/unseen_study.md) | How much of the training gain survives a change in slit geometry? The combined detector reduced false alarms on average but lost sensitivity. |
| [Photons versus angles](docs/photon_study.md) · [Threshold only](docs/threshold_study.md) | Is the acquisition benefit really about measurement? Most of it came from the decision threshold. |
| [Count-domain classifier](docs/connect_study.md) | Is connectivity evidence lost in reconstruction? An ideal-observer analysis and a patch classifier showed that the existing views carry much more of it than earlier detectors used. |
| [Varied shapes and stress tests](docs/final_study.md) | Does the classifier transfer to unseen break shapes and other scanner physics? Training on varied shapes with randomised physics confirmed it across nine conditions. |
| [Targeted angles](docs/angle_study.md) | Do extra views help once the detector reads connectivity? Evenly spaced views helped; aimed and repeated views did not, although they carried the same information. |
| [3D cone-beam check](docs/cone_study.md) | Does the gap between information and detector performance carry over to 3D? A 3D classifier came within 3.3 points of the ideal observer on unseen break shapes, mid-plane and off-plane alike. |

## Interpretation and related work

Task-adaptive angle selection, sequential stopping and few-shot interconnect segmentation have prior literature. The contribution here is the paired comparison of inspection decisions and cost, together with controlled tests of where the detector fails. The [novelty assessment](docs/final_novelty.md) and [evidence matrix](docs/evidence_matrix.md) place the experiments alongside the closest work.

Three limitations shape the conclusions.

1. **Generalization.** The detector assumes an already located joint pair in a 2D simulation. Geometry shift changes several factors simultaneously. Real boards introduce additional scanner and material variation.
2. **Acquisition.** The equal-photon and threshold-only studies separated angle choice, photon count and the decision rule. Those conclusions assume the stated 5:1 miss cost and this simulator.
3. **Physical evidence.** Repeated slices share sites. Component masks and apparent gaps cannot establish physical dimensions or electrical continuity without independent reference measurements.

<a id="reproduce"></a>
## Reproduce and inspect the evidence

### Check the reported numbers

From the repository root, the following command uses only Python's standard library and the committed [aggregate tables](docs/results/README.md).

```bash
python tools/check_results.py
```

It checks the arithmetic for all 66 policy–domain rows, primary contrast, selected subgroups, material controls and both interrupted-bridge studies. The bootstrap distributions and model predictions require the original experiment inputs.

### Regenerate the figures and run tests

The recorded environment used Python 3.14.2 on Windows. Use a dedicated environment with the [active dependencies](requirements-active.txt). The overview figures use original simulated examples and aggregate CSVs.

```bash
python -m pip install -r requirements-active.txt
python -m src.readme_figures
python -m src.neck_plot
python -m src.unseen_plot
python -m unittest discover -s tests -v
```

The latest recorded suite passed **215 tests**. The [same-machine replay](docs/physical_validation.md) checked 17 artifacts from the V3 and physical studies. This replay predates the equal-material extension. Complete experimental runs also need local checkpoints, historical fitting banks and authorized datasets. The [replay manifest](docs/replay_manifest.json) records checksums and environment details.

### Repository guide

| Location | Contents |
|---|---|
| [Research notebook](docs/README.md) | Topic index, protocols, results and reviews |
| [Aggregate results](docs/results/README.md) | Downloadable CSV evidence and field definitions |
| [Figures](docs/figures/) | Five reproducible illustrations used above |
| [Source guide](src/README.md) · [Tests](tests/) | Simulation, acquisition, measurement and validation code |
| [Development log](docs/development_log.md) | Run identifiers, checks and methodological changes |
| [Research roadmap](docs/revised_plan.md) | Original questions, decisions and remaining experiments |

## Status and extensions

The planned experiments are complete. The [stress-tested holdout](docs/final_study.md) met its prespecified criterion. The [targeted-angle study](docs/angle_study.md) found that evenly spaced extra views help the classifier and aimed ones do not. The [3D cone-beam check](docs/cone_study.md) found the classifier closer to the ideal observer in 3D than in 2D. Natural extensions include real labelled bridge and break scans, polychromatic 3D physics, board backgrounds, and finer volumes for hairline cuts.

**Long-form research report** · A thesis-style Word document is planned. The research notebook contains the current detailed record.

## License

Code and documentation written for this project are released under the [MIT License](LICENSE). Third-party datasets and images used in the physical studies, including FICS PCB and SegPCBX, are not redistributed here and remain under their original terms.

<!-- Link the completed Word report here. Refresh the overview at critical milestones or on explicit request. -->
