# Can AI Enhancement Hide Solder Bridges? A Sparse-View X-Ray CT Simulation Study

**Project record · 16 December 2026 · Independent undergraduate research**

Historical snapshot. See the [revised plan](revised_plan.md) for the current direction. The completed pilot studied clearance between separate objects. V2 now includes matched synthetic bridges and a frozen-model detectability study. Review policies and V2 retraining remain proposed. The earlier clearance documents below preserve the reasoning that led to this decision.

## Description

Study when AI enhancement removes a visible simulated solder bridge or creates an apparent connection between separated joints. Determine whether the measured X-ray projections help identify those wrong calls more reliably than a calibrated image-only rule at the same inspection workload.

## Brief

An inspection engineer sees a possible connection between two neighboring joints. Automatically releasing a defective pair risks a missed bridge. Flagging every uncertain pair consumes review time. The project asks which image-based calls deserve a second look when only a limited number of X-ray views are available.

The unit of analysis is a prelocalized pair in a simulated two-dimensional cross-section. The research output is a detectability map and a paired comparison of review policies. For instance, the map should show where a thin bridge becomes unresolvable as the view count falls. A simple review policy that matches a projection-based method is a useful outcome. A physical 3D connection or electrical short requires independent evidence.

## How the question changed

1. The initial shortlist included retrieval assistance, few-shot segmentation, acquisition planning and measurement reliability. A controlled gap experiment offered known geometry and a decision whose errors could be counted. [Original context, local only](../UF_SCAN_Lab_Codex_Handoff.md).
2. V1 asked whether boundary and projection losses preserved the minimum horizontal gap. The combined CNN reduced absolute signed bias but did not improve the decision count against the image-only CNN.
3. The reviewer audit exposed substantial quantization effects. The literature review showed prior work on opposing interfaces, measurement uncertainty and task-based evaluation. A calibrated gap margin became the comparator for an uncertainty study.
4. The industrial review found direct demand for bridge detection and verification of suspected defects. We found no basis for treating six pixels as a manufacturing tolerance. Bridge presence is the proposed primary outcome. Positive clearance remains a diagnostic for separated cases.

## Reading order

| Record | Purpose |
|---|---|
| [Pilot protocol and model results](../EXPERIMENT.md) | Original controls, run commands, loss weights and validation scores |
| [Technical setup and early alignment tests](../README.md) | Environment, pilot and reproduction instructions |
| [Reviewer report](critical_review.md) | Numeric audit, criticisms, outstanding evidence and readiness |
| [Literature synthesis](literature_review.md) and [25-source matrix](evidence_matrix.md) | 23 research works, one guidance document and one dataset description |
| [Original novelty assessment](research_gap.md) and [clearance hypotheses](hypotheses.md) | Historical V1 questions and proposed controls |
| [Industrial need, updated novelty and data feasibility](applicability.md) | Why the application changed and what remains unverified |
| [Bridge study protocol](bridge_protocol.md) | Proposed V2 steps, comparisons, decision rules and stopping criteria |
| [Local FICS audit](../outputs/fics/review.md) and [inventory](../outputs/fics/manifest.csv) | Acquisition details, images, limitations and missing export. These files stay local. |

## Evidence ledger

| Asset | What exists | Limits |
|---|---|---|
| Synthetic V1 | 640 geometries × 8 scans. Train 448, validation 64, calibration 64, test 64 geometries. | All pairs are separated. Calibration and test are reserved for evaluation. The generator recorded baseline measurements for all splits. |
| Training | RTX 5050 through Docker on D drive, PyTorch 2.8 CUDA 12.8. Four residual CNN checkpoints, nine passing tests at the last run. | One seed and eight epochs. Windows native GPU import blocked by application control. |
| 2DeteCT | Slice 04531, three scan modes, 16 TIFFs decoded and checked. | Fan-beam pipeline resource. No bridge labels. |
| FICS | One Rasp Pi Zero Battery assembly. Outer ZIP and five nested archives verified. 1,001 projection TIFFs, 1,001 JPGs, eight previews, 3,123 reconstructed TIFFs and 25 VG Studio files. | No independent gaps or confirmed bridges identified. No model results on this assembly. |
| SegPCBX | Access requested. Annotated solder balls described by UF. | No download verified. Masks alone do not establish bridging. |
| Alternative data | XPACT access was unresolved at handoff. The production data in the 2026 bridge paper are confidential. | No verified external labeled bridge test set yet. |

The original FICS ZIP was retrieved from UF using a direct link. Registration requests were reported for FICS and SegPCBX. Access confirmation and redistribution terms have not been verified. Keep archives, contact sheets and local results out of public releases. The FICS ZIP was finalized after the WinRAR test. The original Python error concerned Deflate64 on the README.

## Provenance

The private [repository](https://github.com/Dhruva-0206/xray-metrology) contains the pilot at 344f4f6, 7979850, bb8ebf4, 23b4789 and 57276c9. AI assistance was used for implementation, analysis and literature synthesis. Git attribution alone does not describe project ownership. Review the methods and verify cited sources before presenting the work. See the [development log](development_log.md) for the [measurement audit](measurement_results.md), V2 generation and [detectability study](detectability_protocol.md). Links to data, outputs and the original handoff require local files.
