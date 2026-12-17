# Source guide

[Research overview](../README.md) · [Methods and evidence](../docs/README.md) · [Tests](../tests/)

Run Python modules from the repository root. The source files share a package because the studies reuse the forward model, fitting procedures and calibration artifacts. The following paths provide a reading order. They are not a batch script.

## Follow a single inspection

| Stage | Entry points |
|---|---|
| Shape and connectivity | [Matched phantom generator](bridge_v2.py) · [Forward and inverse projection](pilot.py) |
| Initial reconstruction | [Residual CNN](train.py) · [Checkpoint validation and acquisition](integrated_bank.py) |
| Physical evidence | [Opposing surfaces](fit_surfaces.py) · [Template projections](shape_mix.py) · [Shape and count features](sensitivity_bank.py) |
| Acquisition decision | [Angle scheduling](adaptive.py) · [Checkpoint detector and stopping](integrated.py) · [15-view interface](selected_detector.py) |
| Evaluation | [Frozen bank](final_v3_bank.py) · [Scoring](final_v3_score.py) · [Cost scenarios](acquisition_cost.py) |
| Failure analysis | [Matched-material interventions](material_bank.py) · [Decision contrasts](material_score.py) · [Ideal observer bound](material_oracle.py) |

## Follow a physical measurement

| Stage | Entry points |
|---|---|
| FICS | [Sample slices](fics_sample.py) · [Registration](fics_register.py) · [Depth extension](physical_fics.py) |
| PCB9 | [Archive audit](audit_segpcbx.py) · [Localization](pcb_localize.py) · [Spatial folds](pcb_spatial.py) · [Depth transfer](physical_pcb.py) |
| Segmentation | [Visual prompts](sam3_visual.py) · [Exemplar controls](sam3_negative.py) · [Hybrid segmentation](hybrid.py) |
| Measurements | [Boundary analysis](depth.py) · [Correction](correction.py) · [Candidate recovery](recovery.py) |

## Verify the record

* [Aggregate arithmetic](../tools/check_results.py) reads only the tracked CSVs.
* [Overview figures](readme_figures.py) uses those tables and a deterministic simulated geometry.
* [Run logger](log_run.py) records commands, versions and source digests in local run folders.
* [V3 replay](reproduce_v3.py) and [spatial replay](check_spatial.py) require the original local inputs. See the [audit](../docs/physical_validation.md) before running them.

Earlier experiments remain available through the [chronological development log](../docs/development_log.md). Preserve the holdout splits and do not fit new policies on retired keys.
