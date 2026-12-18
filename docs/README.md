# Research notebook

Use the [project overview](../README.md) for the current claims and the [aggregate tables](results/README.md) to check the numbers. Earlier notes preserve decisions as they were made. A proposal in a historical note may have been superseded.

## Reading paths

| Question | Start here | Evidence |
|---|---|---|
| Where is the whole story in one place? | [Research report](report/xray_solder_bridge_report.pdf) | [Word version](report/xray_solder_bridge_report.docx) |
| What is the main result? | [Confirmatory protocol](final_protocol.md) | [Stress-tested holdout](final_study.md) · [Lock](final_lock.json) |
| What did the acquisition study find? | [Frozen protocol](final_v3_protocol.md) | [Holdout](final_v3.md) · [Selection record](acquisition_selection.json) |
| Does the model recognize a broken bridge? | [Control design](material_protocol.md) | [Equal-material experiment](material_controls.md) |
| What was measured on real boards? | [PCB9 archive](segpcbx_audit.md) | [Physical validation](physical_validation.md) · [Replay checksums](replay_manifest.json) |
| What is original and what remains open? | [Critical review](final_review.md) | [Novelty update](final_novelty.md) · [Next steps](revised_plan.md) |

## 01 · Question and prior work

[Original project](project.md) · [Pilot record](../EXPERIMENT.md) · [Pilot setup](pilot_archive.md) · [Critical review](critical_review.md) · [Literature review](literature_review.md) · [Evidence matrix](evidence_matrix.md) · [Research gap](research_gap.md) · [Applicability](applicability.md) · [Active inspection precedents](active_prior_art.md) · [Hypotheses](hypotheses.md)

## 02 · Reconstruction, geometry and verification

[Measurement audit](measurement_results.md) · [Bridge protocol](bridge_protocol.md) · [CNN training](bridge_training.md) · [Detectability protocol](detectability_protocol.md) · [Ideal observer](ideal_observer.md) · [Projection review](projection_review.md) · [Matched review](matched_review.md) · [Fitted geometry](fitted_geometry.md) · [Robustness](robustness.md)

## 03 · V2 inspection decisions

[Risk policies](risk_policies.md) · [Cost audit](cost_audit.md) · [Prevalence](prevalence.md) · [Specificity](specificity.md) · [Failure analysis](failure_analysis.md) · [Feature separation](separation.md) · [Refinement](refinement.md) · [Threshold sensitivity](threshold_sensitivity.md) · [Method freeze](method_freeze.md) · [Model hashes](frozen_v1.json) · [Calibration](calibration.md) · [Calibration lock](calibrated_v1.json) · [Independent test](independent_test.md) · [Shift](shift_evaluation.md)

## 04 · Real-image localization and measurement

[SAM 3 text prompts](sam3_zero_shot.md) · [Visual prompts](sam3_visual.md) · [Negative-prompt protocol](sam3_negative_protocol.md) · [Exemplar robustness](sam3_negative_results.md) · [Hybrid segmentation](hybrid.md) · [Depth and ablation](depth.md) · [Gap correction](correction.md) · [Layer 4 recovery](recovery.md) · [Extended validation](physical_validation.md)

## 05 · V3 sequential inspection

[First pilot](active_pilot.md) · [Shape mixtures](shape_mix.md) · [Horizon](horizon.md) · [Localization uncertainty](localization_study.md) · [Evidence interpretation](interpretation.md) · [Angle policies](adaptive.md) · [Stopping and calibration](stopping.md) · [Defect sensitivity](sensitivity.md) · [Integration](integrated.md) · [Acquisition costs](acquisition_cost.md) · [Final V3](final_v3.md)

## 06 · Project records

[Development log](development_log.md) · [Research roadmap](revised_plan.md) · [Aggregate results](results/README.md) · [Source](../src/) · [Tests](../tests/)

The thesis-style Word report will be linked from the main README when complete. The development log is the chronological record for routine changes.

## 07 · Connectivity-aware development

[Central-cut protocol](neck_protocol.md) · [Hard-negative study](neck_study.md) · [Model lock](neck_lock.json)

[Unseen geometry protocol](unseen_protocol.md) · [Transfer evaluation](unseen_study.md)

## 08 · Equal photon budgets

[Protocol](photon_protocol.md) · [Adaptive angles versus repeat exposures](photon_study.md)

## 09 · Threshold-only decisions

[Protocol](threshold_protocol.md) · [Calibration lock](threshold_lock.json) · [Threshold versus added measurements](threshold_study.md)

## 10 · Count-domain connectivity classifier

[Protocol](connect_protocol.md) · [Model lock](connect_lock.json) · [Patch classifier versus locked detectors](connect_study.md)

## 11 · Stress-tested varied-shape classifier

[Protocol](final_protocol.md) · [Lock](final_lock.json) · [Confirmatory holdout under nine conditions](final_study.md)

## 12 · Targeted projections

[Protocol](angle_protocol.md) · [Lock](angle_lock.json) · [Aimed, uniform and repeated extra views](angle_study.md)

## 13 · 3D cone-beam check

[Protocol](cone_protocol.md) · [Lock](cone_lock.json) · [Learned 3D classifier against the exact ideal observer](cone_study.md)
