# Novelty assessment

16 December 2026 · [Review](literature_review.md) · [Evidence and references](evidence_matrix.md) · [Proposed falsification tests](hypotheses.md)

## Working title

**Near-threshold clearance decisions in sparse-view X-ray CT of simulated solder-joint pairs**

## Primary research question

At equal review workload, does adding local projection evidence to a calibrated subpixel gap estimate reduce false passes on unseen joint geometries without an unacceptable increase in false fails?

## What is already established

| Proposed claim | Closest prior evidence by matrix ID | Verdict |
|---|---|---|
| Inspecting solder joints with X-rays and machine learning | 1–4 | Established application. |
| Measuring the separation of facing surfaces in CT | 5–7 | Established metrology problem. |
| Applying learned artifact suppression to improve dimensions | 9 | Direct industrial precedent. |
| Demonstrating that fidelity metrics can disagree with task performance | 10–11 | Established observation in imaging. |
| Using boundary losses or forward models | 12–16 | Established ingredients. Keep the four-model comparison as a control. |
| Deferring uncertain measurements or testing angular disagreement | 17–22, 24 | Established approaches. Incremental value has to be demonstrated. |
| Choosing CT angles for industrial defect detection | 23 | Established direction. Optional extension. |

## Candidate contribution

In the selected literature I did not identify a study that jointly isolates pixel phase, enhancement and edge extraction for minimum horizontal clearance in prelocalized solder-like pairs, then compares local pass-versus-fail evidence against a calibrated gap-only review policy at equal workload. The conjunction is a gap to investigate. Lack of a match is not proof of priority.

The contribution would be knowing **when additional projection information changes the right decision**. Merely combining three losses, applying a familiar method to a new component or reporting another accuracy figure is weak. If the local method fails, a precise analysis of where quantization dominates and where projection evidence is uninformative can stand on its own.

## Why the pilot motivates this question

Source: [local experiment record](../EXPERIMENT.md) and prior read-only validation diagnostics. The 512 scans represent 64 pairs under eight conditions. CNN 1 made 48 errors and CNN 4 made 49. CNN 4 corrected three CNN 1 errors and introduced four. The difference is one scan, with no established statistical advantage.

All 47 CNN 1 false passes were estimated at exactly six pixels. Of its 48 errors, 32 also occurred on the clean-reference extraction. Rounding exact gaps alone gives six errors across 64 geometries, equivalent to 48 repeated scan decisions. Equal counts do not imply the same errors or a hard accuracy limit. Quantization and the inclusive cutoff can concentrate wrong decisions on the passing side.

A particularly important control follows from the pilot. The generator excludes gaps closer than 0.1 pixels to six. It assigns pass and fail by ID parity and preferentially samples near the threshold. Remove the blind interval in the next stress set, keep filenames and IDs out of predictive features, and report results by true margin. The balanced synthetic prevalence cannot predict a factory escape rate.

## Claim language

**Supported now.** In one controlled simulation, improvements in mean image error did not produce proportional gains in clearance accuracy. A substantial fraction of validation decision errors persisted on clean images.

**To establish.** A measurement-aware review policy provides incremental benefit over a calibrated margin under changes in geometry, noise and blur.

**Unsupported.** A first-of-its-kind algorithm, a validated manufacturing tolerance, industrial defect detection accuracy, physical micrometre accuracy or reliable 3D solder-joint inspection.

## Positioning for a research discussion

We began with four controlled enhancement variants and found that several methods made similar inspection decisions despite different image errors. The pilot exposed a sensitivity to how edges are discretized. We now propose to separate that measurement effect from enhancement errors and test whether projections can identify unsafe releases that a gap-only rule misses. The real PCB scan is a separate feasibility check.
