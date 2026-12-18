# Research development log

[Project overview](project.md) · [Critical review](critical_review.md) · [Bridge protocol](bridge_protocol.md)

Keep an entry for each change, including failed runs. Record date, research question, data version, exact command, environment, assumptions, controls, metrics with denominators, limitations, artifacts and next decision. Never put access tokens, private source data or restricted images in Git.

## 16 December 2026 — earlier work reconstructed from saved records

- Storage moved to D drive. The system CPU environment works. Windows application control blocked native CUDA PyTorch and scikit-image imports. SciPy replaced the blocked projector. Docker Desktop with D-drive disk and CUDA PyTorch 2.8 passed GPU training. [Setup and pilot](../README.md).
- V1 CT pipeline and geometry splits, four eight-epoch CNN runs, loss choices, decision errors and model comparisons are preserved in [EXPERIMENT.md](../EXPERIMENT.md). Last pushed pilot revision 57276c9. Read the model history CSVs in outputs/*_v1. Earlier runs do not have complete console transcripts.
- FICS transfer resumed after connection drops. WinRAR and nested CRC checks passed after Python encountered Deflate64. One exported XY slice missing. Local audit (`outputs/fics/review.md`, local only). Access requests and data limitations are recorded in the project overview.
- [Literature review](literature_review.md), [prior art](evidence_matrix.md), [research gap](research_gap.md), [hypotheses](hypotheses.md) and [industry review](applicability.md) motivated a shift from experimental clearance to bridge verification. No universal six-pixel tolerance was established.
- V1 extractor audit reused frozen validation predictions. [Commands and results](measurement_results.md). The first attempt to write the report failed due to a concatenated shell argument. Corrected and verified the file. The six-pixel advantage is threshold sensitive. No V1 bridge claims.

## 16 December 2026 — V2 matched scenes, first generation

**Goal.** Isolate changes due to adding a bridge and quantify connectivity changes during sampling alone. No model optimization or test performance evaluation.

**Commands** from the project root with D-drive cache and CPU interpreter, in order.

1. `.\.cpu\Scripts\python.exe -m src.bridge_v2` — 360 files in 23.4 seconds. Refuses to overwrite the dataset. Four workers. See generation log (`outputs/bridge_v2/generation.log`, local only).
2. `.\.cpu\Scripts\python.exe -m src.audit_bridge_v2` — audit (`outputs/bridge_v2/audit.json`, local only) and sampling table (`outputs/bridge_v2/sampling.csv`, local only).
3. `.\.cpu\Scripts\python.exe -m unittest discover -s tests -v` — all 18 passed (`outputs/bridge_v2/tests.log`, local only).
4. `.\.cpu\Scripts\python.exe -m src.log_run tests` — verify the persistent run logger. For future local Python runs use the same prefix followed by a project module and arguments. It stores UTC times, status, command, revision, source and manifest hashes and stdout/stderr in a unique outputs/runs directory. GPU runs and external actions require separate logging. Version result directories before repeating experiments. The logger preserves console records but does not snapshot mutable model files.

**Design.** Config (`data/synthetic_v2/config.json`, local only) and SHA-256 manifest (`data/synthetic_v2/manifest.csv`, local only). Seed 26401. Python 3.14.2, NumPy 2.4.0, SciPy 1.17.1. The 360 scene IDs split into 200 training and 40 each validation, calibration, test and shifted-shape stress test. Each file contains an open and connected twin in shuffled order. Keep metadata, slot and scene identifiers out of prediction features. 720 clean targets, 5,760 scans, 638,469,360 bytes in NPZ files. Groups are scenes, not individual scans.

**Geometry.** Prelocalized 128-square 2D superellipses. Local-axis separation ranges from 0.35 to 6.5 pixels, including a continuous band around six. The added tapered, curved neck has minimum transverse width 0.5, 1, 2, 3 or 5 pixels. Check connectivity on a separate local 16 samples/pixel grid before rendering area coverage with 8 × 8 subpixels per pixel. The fine grid uses the same geometry equations, not independent physical truth. Shift cases change orientation, shape exponent and pad shape together. No single-factor attribution for that split.

**Acquisition.** 15, 30, 60 or 120 uniform views over 180 degrees. Ideal line integrals converted to transmission with scale 0.04. Detector blur sigma 0.35 or 0.95 bins assigned per scene. Poisson counts with 2,000 or 20,000 incident photons per detector bin per view. Independent count draws for twins. Fixed per-view exposure means total dose differs by view count. No fixed-dose claim. FBP uses negative log normalized counts clipped at one then divides by scale. V1 linear projection loss needs modification for this noise/blur model.

**File schema.** The first axis of clean, ideal, counts and FBP is the shuffled twin index. bridge contains the matching binary truth. counts_V_F and fbp_V_F use view count V and flux F. Counts are detector by view. Angles are theta[::120//V]. centers_yx gives common seeds. gap_px is the open twin parameter and neck_px the connected twin parameter. Calibration, test and shift were checked structurally only.

**Audit and findings.** All files passed hash, unique open-image, label ordering, monotonic material addition, dimensions and finite FBP checks. All 16 scans of one training scene reproduced their stored reconstructions. On clean targets at 0.5, four-neighbor connectivity disconnected 31/200 training bridges and connected 26/200 open pairs. Eight-neighbor counts were 24 and 32. Validation figures were 7/40 and 6/40 for four neighbors, 2/40 and 7/40 for eight. These are failures of the sampled representation plus rule. Avoid assigning them to AI. No V2 training.

**Next decision.** Audit by neck width and gap, then compare clean vs FBP vs frozen V1 outputs on identical scans. Predefine a fixed connectivity comparator and retain the alternative as sensitivity analysis. Report conditional losses, rescues, and unresolved cases separately. Plan an independently simulated mismatch set and justify sample size before confirmatory evaluation.


## 16 December 2026 — V2 frozen transfer and detectability

[Protocol](detectability_protocol.md). Ran .\gpu.ps1 frozen_transfer.py with PyTorch 2.8 CUDA in offline Docker. Saved prediction arrays, console and checkpoint SHA-256 metadata under outputs/detectability_v1. No retraining. Scored training and validation separately. No calibration, test or shift cases read for inference or evaluation.

CPU commands used .\.cpu\Scripts\python.exe -m src.log_run followed by the module below. UTC run folders in outputs/runs are the record of parameters, source hashes, exit status and console.
- tests 062038695682Z passed. src.detectability 062042511427Z stopped because six validation FBP calls had missing seeds. Preserved calls and failure log. Initial code assumed no reviews. Updated bootstrap endpoint to error OR review, recording this post hoc change. Raw outcome counts remain separate.
- src.detectability 062108598284Z passed. src.detectability_figures 062157892123Z passed. tests 062159623237Z passed all 20. Folder prefix 20261216T. Figures inspected. Examples are first matching validation cases, not prevalence estimates.

Validation only, four neighbors, 40 scenes × 2 twins × 8 conditions. Each method has 320 true bridges and 320 open cases. Lost and recovered refer to bridges called correctly then missed or missed then corrected. Invented and cleared refer to open pairs. Transitions from missing seeds are excluded from those four columns.

| Method | Miss | Alarm | Review | Lost / 224 | Recovered / 93 | Invented / 244 | Cleared / 73 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FBP | 93 | 73 | 6 | — | — | — | — |
| Gaussian | 90 | 81 | 0 | 2 | 5 | 9 | 1 |
| Image | 94 | 74 | 0 | 3 | 2 | 2 | 1 |
| Boundary | 96 | 73 | 0 | 5 | 3 | 1 | 1 |
| Projection | 86 | 75 | 0 | 1 | 8 | 3 | 1 |
| Combined | 105 | 72 | 0 | 12 | 1 | 0 | 1 |

All 12 combined losses were also connected in clean targets, across four base scenes. All three new projection-model false connections had clear clean targets, across two scenes. Thresholded connectivity changed. The result does not establish destruction of physical material. FBP misses by thickness 0.5/1/2/3/5 px were 51/39/3/0/0 of 64 each. The narrowest gap group accounted for 72/73 FBP false alarms. All six reviews occurred at 15 views and flux 2000. See summary.csv for blur, flux, gap, width, angle budget and eight-neighbor sensitivity. Paired_deltas.csv reports exploratory 10,000 paired scene resamples, seed 26402, percentile 95% intervals in percentage points. CNN 3 vs FBP bridge miss-or-review difference -3.125 pp [-5.938,-0.938]. No multiple-comparison adjustment. Do not infer superiority from this selected comparison.

Limitations include known centers, shared simulation, training only on open V1 pairs, small strata and fixed exposure per view. Next check intensity cutoff sensitivity and contrast with a calibrated image-only baseline before V2 training.

## Repository workflow

After each major completed milestone, update this log, run relevant tests and push the reviewed source, tests and documentation to the repository. Verify the project owner's GitHub identity as sole author and committer, omit attribution trailers, and check remote attribution after pushing. Keep datasets, model weights, generated outputs, raw logs, personal files, credentials and environments local.

## 16 December 2026 — frozen threshold sensitivity

[Protocol and findings](threshold_sensitivity.md). Ran .\.cpu\Scripts\python.exe -m src.log_run src.threshold_sweep (20261216T062652765402Z) and .\.cpu\Scripts\python.exe -m src.log_run tests (20261216T062719789668Z). Both passed, 24 tests. Stored train and validation calls, selected.json and validation.csv in outputs/threshold_v1. Calls axes are acquisition, adjacency (4,8), method, threshold. Metadata columns are key, views, flux, slot, truth. Existing output folders are protected against overwrite. No weights changed. No reserved splits scored. FBP gained the most from cutoff selection, with a false-alarm tradeoff. Treat apparent bridge erasure as threshold-dependent. Next train bridge-aware baselines using V2 training only.
Git whitespace check flagged a trailing blank line in the new test module. Removed it before commit.

## 16 December 2026 — paired V2 training, seed 42

[Protocol and outcomes](bridge_training.md). Ran .\gpu.ps1 train_bridge.py with offline CUDA PyTorch. Saved outputs/bridge_models/training.log and 42/run.json, history.csv, best weights per method and predictions. Verified count residuals at 15/30/60/120 views on the first 40 entries per budget, mean absolute standardized residual 0.798–0.799 rounded, finite nonzero gradients. Reloaded all four checkpoints and reproduced validation L1. Only training and validation used.

Logged CPU suite with python -m src.log_run tests. Run 063227011170Z failed due to direct-script import during package loading. Run 063243963536Z found integer center input unsupported. Added package-aware import and cast to target dtype. The running GPU process used direct imports and float32 centers. Its recorded source hash therefore precedes these two compatibility edits. Run 063258084812Z passed 27 tests including SciPy count prediction and edge localization. Run 063402753373Z via python -m src.log_run src.score_bridge matched sample identities with the previous cutoff study and saved 42/validation.csv and calls.npz. Prefix 20261216T. Keep outputs/bridge_models/42 intact. Use distinct seed directories for future replication.

## 16 December 2026 — five-seed replication and ROC comparison

[Results and definitions](robustness.md). Seed 42 preserved. Ran .\gpu.ps1 repeat_bridge.py for 43–46. See outputs/bridge_models/repeat.log and seed folders with hardware, code hash, UTC timestamps, histories, predictions and checkpoints. All 20 runs completed and best-checkpoint image L1 reproduced. No use of calibration, test or shifted geometry images.

Logged CPU modules via python -m src.log_run. UTC prefix 20261216T. src.connection_scores with seeds 42/43/44/45/46 at 063723994376Z, 063915681825Z, 064141095708Z, 064426610380Z and 064651198699Z. Verified exact correspondence with previous seed 42 and control four-neighbor calls over seven thresholds. Tests 063844226812Z (32 passed), src.robustness 064701839023Z, src.plot_robustness 064715951936Z. Outputs under outputs/robustness_v1 include seed arrays, convergence.csv, operating_points.csv, summary.csv and replication.png. New seed arrays are write-once. Next investigate convergence and simple review controls before a projection-based verification claim.

## 16 December 2026 — paired training horizon and review baseline

[Protocol and results](horizon.md). Ran .\gpu.ps1 long_bridge.py on seed 42 with matched batches. Separate outputs/horizon_v1/42 stores eight checkpoints, history, predictions, metadata and comparison tables. All four count checks and all eight reloaded validation scores passed. Original runs preserved. Combined stopped after epoch 14, others reached 20. Logged CPU suite via python -m src.log_run tests (20261216T065533195630Z, 36 passed), then src.review_baseline (20261216T070103468338Z). Tables horizon.csv, review.csv and previous_seeds.csv cover paired horizons, 5/10/20 percent budgets and original 20 runs respectively. No calibration, test or shift scoring. Next compare local projection-based review against the margin baseline.

## 16 December 2026 — projection-supported verification

[Protocol, metrics and limitations](projection_review.md). CPU runs via python -m src.log_run with prefix 20261216T. src.withheld 070424919299Z, offline .\gpu.ps1 projection_review_gpu.py, src.score_review 070523828936Z, tests 070612950308Z (41 passed), src.check_evidence 070616510310Z. Results under outputs/verify_v1 include gpu.log, gpu.json, review.csv and paired raw scores, reconstructed images and decision masks. Each scores file stores global mismatch, signed count and image evidence, six count costs then six image costs. Decisions contain [strength, seed cap, global, count evidence, image evidence]. Run order matters. Archive these outputs before rerunning.

All 1,280 candidate sets verified for topology. A perturbation test confirmed withheld counts cannot influence reduced FBP. Independent SciPy calculation across 16 scans compared 96 relative Poisson costs with GPU values. Maximum absolute difference divided by one plus absolute CPU cost was below 0.00012. Both 10% primary comparisons failed to improve misses. Only validation used. No training, calibration or final scoring.

## 16 December 2026 — paired failure audit

[Results and stress table](failure_analysis.md). Ran .\gpu.ps1 failure_gpu.py offline, then .\.cpu\Scripts\python.exe -m src.log_run tests (20261216T071028190125Z, 45 passed) and src.failure_audit (20261216T071031274037Z, passed). The outputs/failure_v1 directory contains GPU log, two cost archives, cases.csv, strata.csv, swaps.csv and stress.csv. Score order follows verify_v1. Gap bins split at 1.5, 4 and 5.5 px. Replayed both arms exactly and evaluated 14 settings. No retraining or reserved data used. Clean background beyond 24 pixels used only in the explicitly marked oracle diagnostic. Do not publish generated arrays.

## 16 December 2026 — known-pair diagnostic and dataset feasibility

[Results](ideal_observer.md). Logged modules via python -m src.log_run, UTC prefix 20261216T. src.ideal_observer 071407174252Z, tests 071504260160Z (49 passed), src.template_control 071507495387Z. Files under outputs/ideal_v1 include observations.csv, pair_rates.csv, summary.csv, templates.csv and stages.csv. Write-once outputs. CPU simulation used only validation examples. Template comparison was added after the initial raw score, as an exploratory control. No reserved split scoring.

Metadata only. UF's [SegPCBX page](https://physicaldb.ece.ufl.edu/index.php/segpcbx-dataset/) maps to pcb9.zip (51,750,514,231 bytes). Its component sizes are 3,281,491 bytes annotations, 3,992,330 bytes layer images, 11,872,077,712 bytes aligned reconstructions, 28,182,463,528 bytes projections and 11,688,465,316 bytes VG Studio. [CT ground truth](https://physicaldb.ece.ufl.edu/index.php/pcb-x-ray-ct-ground-truth-dataset/) is 94,646,547,556 bytes and covers copper and netlist features. Both pages specify registration. No dataset contents retrieved in this check. Favor annotations and layer images first after access confirmation. No independent bridge labels established.

## 16 December 2026 — fitted surface study and SegPCBX transfer

[Record](fitted_geometry.md). CPU src.log_run modules src.prepare_fits 125949899145Z, tests 130107172810Z (52 passed), src.evaluate_fits 130112723624Z. UTC prefix 20261216T. Ran .\gpu.ps1 fitted_gpu.py between preparation and scoring, offline. Outputs in outputs/fitted_v1 contain 12 templates per image, fit parameters, image/count scores, review decisions and results.csv. Full and withheld CNN 1 validation predictions reused. Checked sampled equality separately. No reserved splits scored.

Started a resumable transfer of the requested UF pcb9.zip into the D-drive project root. Expected 51,750,514,231 bytes. Until full-size and WinRAR checks pass it stays a .part file. Logs in outputs/pcb9.log and outputs/pcb9.headers. Registration had been requested earlier. Approval and redistribution rights have not been confirmed. No archive contents tracked in Git.

## 16 December 2026 — matched verification over seeds 42–46

[Protocol and results](matched_review.md). Run gpu.ps1 review_replicas.py, CPU src.fit_replicas, gpu.ps1 matched_gpu.py, CPU src.matched_review and src.check_matched. CPU via src.log_run, UTC prefix 20261216T. Fits 132008274632Z, tests 132150784947Z (57 passed), scoring 132345753215Z. Initial independent replay 132344709251Z failed strict float32 image sum comparison (maximum observed absolute discrepancy 1.91e-6 in first failing batch). Revised check 132427146003Z recomputed all image costs in float64 (rtol 2e-6, atol 1e-7), reproduced every review mask exactly and compared 480 count costs to SciPy (max scaled difference 0.000198). No scoring changes. Outputs in outputs/verification_v2 include checkpoint hashes, logs, arrays, per_seed.csv and summary.csv. Only development validation scenes used. SegPCBX curl resumed after a slow-transfer timeout, archive still unverified.

## 2026-12-16 — Risk-aware inspection

Added three review allocations and matched image-only controls. Ran .cpu\Scripts\python.exe -m src.log_run src.risk_audit (20261216T132716572799Z) and .cpu\Scripts\python.exe -m src.log_run tests (20261216T132755451984Z, 63 passed). Local outputs/risk_v1 contains 240 per-seed rows across two arms, three workloads and eight policies, plus masks, summaries and paired contrasts. See [protocol and findings](risk_policies.md). At 10% review the miss-first allocation averaged 5.4 fewer misses and 7.4 more false alarms with all counts versus unrestricted image ranking. Both intervals crossed zero. No policy selected. Calibration, test and shift splits remain reserved.

## 2026-12-16 — Cost scenarios and grouped calibration

Ran .cpu\Scripts\python.exe -m src.log_run src.cost_audit on validation. Initial run 20261216T133707854186Z (outputs/cost_v1) showed pass-queue saturation. Added a fixed pass-first comparator and repeated in 20261216T133744903440Z (outputs/cost_v2). Local CSVs hold per-seed costs, summaries and calibration diagnostics. NPZs retain folds, probabilities and input hashes. Ran .cpu\Scripts\python.exe -m src.log_run tests in 20261216T133746341697Z, 68 passed. [Results](cost_audit.md) show no incremental loss reduction from calibration at the primary workload over the best available comparator at each ratio. Reserved splits untouched.

## 2026-12-16 — Prevalence sensitivity

Ran .cpu\Scripts\python.exe -m src.log_run src.prevalence in 20261216T134134808161Z (outputs/prevalence_v1), then added flag-first and reran in 20261216T134216158016Z (outputs/prevalence_v2, 7,920 rows including balanced controls). Ran .cpu\Scripts\python.exe -m src.log_run tests in 20261216T134221986136Z, 72 passed. [Methods and results](prevalence.md) show a false-alarm burden beyond the primary review capacity at low prevalence. Reserved splits untouched.

## 2026-12-16 — Constrained specificity sweep

Ran .cpu\Scripts\python.exe -m src.log_run src.specificity. Initial 20261216T134503726308Z stopped on an infeasible fit. Preserved partial outputs/specificity_v1. Added explicit infeasibility logging and exclusion of incomplete policies. Run 20261216T134536648639Z completed in outputs/specificity_v2. Ran .cpu\Scripts\python.exe -m src.log_run tests in 20261216T134538287306Z, 77 passed. [Findings](specificity.md) retain 0.50 because neither fitted baseline cap preserved held sensitivity. No reserved split used.

## 2026-12-16 — Failure analysis and first FICS profiles

Used .cpu\Scripts\python.exe -m src.log_run with src.fics_sample (20261216T134957718596Z), inspected scout crops, then src.fics_profiles (20261216T135059008019Z). Measured 39/44 raw profiles. Ran src.separability (20261216T135130342172Z), replaced an empty new-miss example with a corrected miss, added paired bootstrap intervals and repeated (20261216T135232979030Z). Verified both final sheets visually. Tests 20261216T135229182578Z passed 82/82. [Results and interpretation](separation.md). Local image fits merit evaluation as the primary score. No reserved synthetic split used. FICS files remain local.

## 2026-12-16 — Classifier refinement and FICS registration

Ran .cpu\Scripts\python.exe -m src.log_run for src.fics_register (20261216T135607844650Z), src.refine (20261216T135634006250Z), src.refine_checks (20261216T135718225499Z) and tests (20261216T135720032262Z, 87 passed). Inspected the alignment sheet and compared paired errors. [Methods and results](refinement.md). Carry image-plus-count fusion forward as a candidate. The 10% fit target did not hold on validation. No independent split scored. Local scans, figures and predictions remain on D.

## 2026-12-16 — Method freeze and independent calibration

Ran .cpu\Scripts\python.exe -m src.log_run src.freeze (20261216T141242719029Z), verified checkpoint hashes and pushed 436d9da before calibration. Ran src.calibration_prepare (20261216T141336154695Z) with 40 scene hashes checked. Ran .\gpu.ps1 calibration_gpu.py for inference, src.calibration_templates (20261216T141427798825Z), then the same GPU command for scoring. Torch 2.8.0+cu128 on RTX 5050 Laptop GPU. Tests 20261216T141524479377Z passed 91/91. CPU replay src.calibration_check (20261216T142052868246Z) passed before src.calibration_lock (20261216T142118738732Z). Verified all 55 rows from the saved predictions. [Calibration report](calibration.md). No retuning. Neither test nor shift scenes were opened.

## 2026-12-16 — Independent test

Used .cpu\Scripts\python.exe -m src.log_run with src.independent_prepare (20261216T142745738705Z), .\gpu.ps1 independent_gpu.py for inference, src.independent_templates (20261216T142806760815Z), then the same GPU command for costs. Reused calibration kernels with explicit test paths. CPU replay src.independent_check (20261216T143103002032Z) verified 76,800 image costs and 480 sampled projection costs. Ran src.independent_eval once (20261216T143132062112Z). Audited 55 masks and metrics with src.independent_report (20261216T143138278112Z, repeated for plot layout 20261216T143159848616Z). Tests passed 96/96 (20261216T142858405909Z and 20261216T143201227636Z). [Independent results](independent_test.md). Superiority failed. Locks unchanged and shift reserved.

## 2026-12-17 IST — V2 shift closure and active research planning

Used the same locks and GPU kernels with an explicit --shift path, keeping independent test outputs separate. UTC run IDs for prepare 20261216T185033915646Z, templates 20261216T185100637195Z, CPU replay 20261216T185354239753Z, evaluation 20261216T185416855464Z and report 20261216T185422362201Z. Ran gpu.ps1 shift_gpu.py before and after templates. Verified 55 queues and reviewed the plot. [Shift results](shift_evaluation.md) did not satisfy superiority.

Ran src.audit_segpcbx via src.log_run (20261216T185227661445Z), then measured annotation rounding and repeated sites (20261216T185307159039Z) and stored per-label deviations (20261216T185354572517Z). Reviewed the six mask overlays. [PCB9 audit](segpcbx_audit.md). Tests passed 99/99 in 20261216T185356566557Z. Completed [prior-art review](active_prior_art.md) and [revised plan](revised_plan.md). Only aggregate notes enter Git. No new model trained.

## 2026-12-17 — Active inspection pilot 1

Local D-drive runs via src.log_run, UTC IDs. src.one_view 20261216T190551016688Z, src.pcb_localize 20261216T190702958312Z, src.one_view_score 20261216T190751196198Z, src.one_view_diagnostic 20261216T190849686560Z. Reviewed the query overlay. Official gated checkpoint metadata returned 401 without local authentication. Initial src.sam3_smoke 20261216T190850373408Z failed due to missing torchvision. Installed torchvision 0.26.0+cpu from the PyTorch CPU index in .cpu. Repeat 20261216T190931300812Z passed with fabricated logits only. Tests 20261216T191005747860Z passed 104/104. [Methods and results](active_pilot.md). No real SAM inference, tuning on original holdouts or upload of data.

## 2026-12-17 — Geometry mixture pilot

Runs in UTC order via src.log_run on D. src.shape_mix 20261216T191508583253Z, src.shape_mix_score 20261216T191558473529Z, src.shape_mix_review 20261216T191635652208Z. Tests 20261216T191636585478Z passed 107/107 including cropped projection replay, likelihood signs, additive costs and selector scope. [Findings](shape_mix.md). No changes to existing banks or locks. SAM 3 request pending per user screenshot.

## 2026-12-17 — Localization and exterior sensitivity

Logged CPU runs via src.log_run (UTC). First localization_study 20261216T191917853090Z. Tests 20261216T192050217219Z caught a shared array in the privileged pose diagnostic. Initial scoring 20261216T192115703472Z and plot 20261216T192117494188Z are superseded. After correcting the generator, complete rerun 20261216T192137309067Z, scoring 20261216T192319127717Z, plot 20261216T192320565092Z, tests 20261216T192321426769Z (111 passed), review reranking 20261216T192334880469Z. Verified the reference predictions and compared all feature rows across runs. [Final study](localization_study.md). No SAM weights or original holdouts used.

## 2026-12-17 — Fresh 15-view ML development

Logged UTC runs on D via src.log_run. interpret_bank 20261216T192610972069Z, interpret_features 20261216T192700414589Z, interpret_score 20261216T192825245140Z, post hoc interpret_controls 20261216T192909225972Z, interpret_plot 20261216T192942859394Z, tests 20261216T192943767747Z, interpret_export 20261216T193021438539Z, final tests 20261216T193023749494Z (116 passed). Inspected figure, verified all three model outputs after local reload. [Study](interpretation.md). Basic boosting showed promise. Explicit uncertainty did not consistently reduce loss. Original holdouts untouched.

## 2026-12-17 — Pretrained SAM 3 zero-shot run

Authenticated download to D. Resumed interrupted ranges at chunk 375, verified full digest. GPU dependencies packed to a local tar and unpacked into RAM. Offline CUDA probe returned no detections. Normalized empty native-size mask arrays, checked nonempty dimensions. CPU hash verification 20261217T081244558937Z, tests 20261217T081248365714Z (118 passed). Ran sam3_gpu.ps1 and src.sam3_compare 20261217T081632130341Z. Verified 336 tiles and inspected the overlay. [Report](sam3_zero_shot.md). No matched detections on the fixed text prompt. No weights, account information or board data in Git.

## 2026-12-17 — SAM 3 visual prompts

Offline sam3_gpu.ps1 -Visual on D. Fixed support strip, four prompt conditions, 192 tiles, visual.log in outputs/localize_v1. Verified the support overlay and inspected the final sheet. Tests 20261217T085015600517Z and 20261217T085505391450Z passed 121/121. src.sam3_visual_score 20261217T085815629437Z checked manifest identity, prompt coverage and mask matching. src.sam3_visual_errors 20261217T085822285475Z mapped unmatched centers to component labels. [Report](sam3_visual.md). Only local caches contain masks and images.

## 2026-12-17 — SAM 3 robustness and confidence optimization

Ran sam3_gpu.ps1 -Negative offline and checked library.png. Three positive exemplar orders × three shot counts × two negative settings on 72 tuning and 192 query tiles. Tests 20261217T094728007166Z passed 125/125. Tuned with src.sam3_negative_score --tune (20261217T095006329936Z), committed protocol 9b11b15 before scoring query labels and verified threshold SHA-256. Query run 20261217T095613543163Z and paired audit src.sam3_negative_report 20261217T095629927219Z passed. Reviewed chart and all 12 summaries. [Findings](sam3_negative_results.md). No model training or new board data.

## 2026-12-17 — Hybrid segmentation and gap evaluation

Reused the three cached one-shot orders. Ran src.hybrid 20261217T100133369751Z and verified the disk baseline, seven summaries and paired layer differences. Tests 20261217T100211181509Z passed 129/129. [Protocol, outputs and limitations](hybrid.md).

## 2026-12-17 — Depth and feature ablation

Initial run 20261217T100611339076Z. Standardized paired CSV columns across layers. Tests 20261217T100658361747Z passed 133/133. Final src.depth run 20261217T100702229681Z reproduced 24 baseline rows. Checked paired counts and all eight variants. [Study and interpretation](depth.md).

## 2026-12-17 — Measurement correction and selective review

Offline sam3_gpu.ps1 -Strip completed six images and 30 tiles, peak GPU allocation 5250 MiB. Tests 20261217T101202797460Z passed 138/138. src.correction 20261217T101304437956Z used 305 development edges. Checked per-image coverage, constant control and review tradeoffs. [Results and reproducibility](correction.md).

## 2026-12-17 — Layer 4 diagnosis and review ranking

Initial recovery run 20261217T125836376969Z. Added per-site peak, overlap and classifier diagnostics. Tests 20261217T125918278330Z passed 141/141. Final src.recovery run 20261217T125923452557Z reproduced baseline strip coverage and evaluated two detectors across four budgets. [Results and limitations](recovery.md).

## 2026-12-17 — Sequential acquisition controller

Bank 20261217T130212065656Z generated 320 development scenes. Replay 20261217T130308290702Z logged 13 trajectories per case. Initial score 20261217T130359184328Z. Added online stopping callback. Tests 20261217T130439557561Z passed 145/145. Final scoring 20261217T130446089173Z. Verified first-crossing decisions against 25-view calls for every policy. [Methods and results](adaptive.md).

## 2026-12-17 — Confidence calibration and stopping robustness

Generated disjoint banks 20261217T131004421824Z. Locked temperatures 20261217T131114737971Z before evaluation 20261217T131146323810Z. Added callback parity and early miss reporting without changing calibration. Tests 20261217T131230050797Z passed 150/150. Final score 20261217T131234080470Z verified all 7,680 scaled 95% stopping traces. [Protocol and results](stopping.md).

## 2026-12-17 — Bridge sensitivity and missed defects

Feature bank 20261217T131546724129Z and historical diagnosis 20261217T131614840418Z. Policy locked 20261217T131722358787Z. Tests 20261217T131742992335Z passed 155/155. Evaluation 20261217T131812144773Z checked locked thresholds, matched alarm rates, ablations and width strata. [Study and limitations](sensitivity.md).

## 2026-12-17 — End-to-end acquisition and stopping

Bank 20261217T132044810935Z. Verified prior features to float32 equality after observing floating-point summation differences. Locked readouts and calibration 20261217T132233989540Z. Tests 20261217T132259508156Z and 20261217T132330573708Z passed. Initial score 20261217T132342511244Z. Added post hoc 15-view comparison. Final tests 20261217T132424238842Z and evaluation 20261217T132428294960Z passed. [Results and live interface](integrated.md).

## 2026-12-17 — Cost-sensitive policy evaluation and selection

Run 20261217T133016232871Z compared 33 policies across 210 scenarios. Selected initial 15 at the reference price. Added explicit view cap with unchanged defaults. Tests 20261217T133116166463Z passed 163/163. Live run 20261217T133120367903Z verified all 24 traces. [Method, assumptions and results](acquisition_cost.md).

## 2026-12-17 — Independent V3 synthetic evaluation

Recorded protocol 47d8685 before bank run 20261217T133417748336Z. Regression tests 20261217T133540663585Z passed 167/167. Scoring 20261217T133631096043Z verified both hashes and 24 live paths. Plot 20261217T133639457334Z inspected. Checked all 66 costs and 210 scenarios. No retuning. [Results, limits and retirement](final_v3.md).

## 2026-12-17 — Extended physical validation and reproducibility

FICS 20261217T134022349703Z and PCB9 depth 20261217T134107794422Z. Replay 20261217T134203736554Z matched 15 artifacts. Two-way spatial study 20261217T134313121438Z repeated in 20261217T134436463781Z with two matching tables. Tests 20261217T134523580127Z passed 171/171. [Report, dependency caveat and scope](physical_validation.md).

## 2026-12-17 — Final internal critical review and novelty reassessment

Reviewed through ea023a8. Checked primary loss arithmetic against archived aggregates and compared the original hypothesis with implemented inputs, controls and endpoints. Refreshed the literature search. No model changes or tuning. [Review and revisions](final_review.md) · [Prior art](final_novelty.md).

## 2026-12-17 — Equal-material controls and shortcut analysis

Protocol f1f75fa. Bank 20261217T135614779586Z and frozen scoring 20261217T135727725345Z passed all 60 live checks. Post hoc ideal-observer bound and figure 20261217T135822179825Z. Test run 20261217T135907054316Z incorrectly expected exact L1 conservation after subpixel averaging. Corrected that test to an upper bound, preserving exact integrated mass checks and all experimental outputs. Final tests 20261217T135929341682Z passed 176/176. [Results and caveats](material_controls.md).

## 2026-12-18 — Research overview and navigation

Organized the README around research questions, the frozen evaluation, matched controls and separate physical evidence. Preserved the early pilot in pilot_archive.md. Added the research notebook index, aggregate results, local figures and an arithmetic check. Update the main README at critical milestones or by explicit request. Routine runs belong here. Link the Word research report when complete.
Verification run 20261217T184537935099Z passed. Regenerated the three figures and ran tools/check_results.py with site packages disabled.

## 2026-12-18 — Connectivity-aware detection and hard negatives

Protocol fbee0fc. Capacity failures 20261217T185051041461Z and 20261217T185111456229Z are described in the study. Training and calibration 20261217T185257821793Z. Bank completion 20261217T185333047917Z. Locked scoring 20261217T185410929934Z and live replay 20261217T185412556527Z. Figure 20261217T185520012496Z. Final tests 20261217T185520720199Z passed 182/182. [Study and limitations](neck_study.md).

## 2026-12-18 — Unseen interruptions without retraining

Protocol 0e259ef. Bank 20261217T185932643014Z. Tests 20261217T190048655037Z passed 186/186. Locked scoring 20261217T190141483795Z included 180 live traces. Figure 20261217T190151726267Z inspected. Saved policy and bundle hashes matched before and after. [Results](unseen_study.md).

## 2026-12-18 — README milestone

Linked the locked training and no-retraining studies with their figures. The standard-library checker verifies the two central-cut counts and paired changes on unfamiliar interruptions. The original V3 decision stands.

## 2026-12-18 — Equal incident photon budgets

Protocol 960701f. Fresh banks 20261217T191221191299Z. Tests 20261217T191308512100Z passed 190/190. Paired scoring 20261217T191412312892Z. The primary adaptive versus repeat contrast was inconclusive. [Report](photon_study.md).

## 2026-12-18 — Threshold-only decisions versus added measurements

Combined roadmap steps 4–6. Protocol and code bd06f4e. Calibration bank 20261217T193057810815Z. Cutoff lock 20261217T193245076376Z (SHA-256 0dbb84bce98feab2b026a0e9b094cf36bf144997a47d376119a888fe47c01bae), committed in 61df318 before test generation. Test bank 20261217T193251287520Z. Single scoring run 20261217T193629720039Z. Tests 20261217T193734293092Z passed. Primary recalibrated scout minus recalibrated adaptive −0.0319 [−0.0556, −0.0084], meeting the 0.05 non-inferiority margin and superiority. Specificity fell to 49.4% nominal and 66.0% shifted. Extended tools/check_results.py to verify the photon and threshold tables. [Report](threshold_study.md).

## 2026-12-18 — Count-domain connectivity classifier

Development pilots: per-angle ideal-observer analysis 20261217T193835248738Z (keys 130000–131079) and patch classifier pilot banks 20261217T193952558906Z, 20261217T194017136864Z and 20261217T194037809722Z with training 20261217T194142236768Z (keys 132000–135159). Protocol and code fbe629d. Tests 20261217T194749295696Z passed. Training bank 20261217T194800541291Z, calibration 20261217T195237140465Z, models and lock 20261217T195306356277Z (SHA-256 b371ebf5a318c7902fb366d44263d8d2629ddb9fa2e896970e195c1b47bab952), committed in 7e6928b before test generation. Test banks 20261217T200208265323Z, 20261217T200233558689Z, 20261217T200258897209Z and 20261217T200352522924Z. Scoring failed twice on output bugs (20261217T200450678570Z boolean mask length, 20261217T200529639079Z CSV columns, partial central rows printed). Fixed indexing and output only. Rerun 20261217T200612863028Z. Post hoc matched-sensitivity check 20261217T200701897935Z. Tests 20261217T200816738033Z passed. Primary unseen-slit alarm change −3.08 [−6.52, +0.35], not met. Central-cut alarms −18.5 [−22.9, −14.3] at unchanged sensitivity. [Report](connect_study.md).

## 2026-12-18 — Varied-shape classifier and stress-tested holdout

Development (keys 150000–160399): banks 20261217T203202209313Z, 20261217T203313970242Z and 20261217T203422457113Z, with arm comparison 20261217T203813818161Z. The patch classifier beat the projection-window and fusion arms. Stress banks 20261217T204315557862Z, 20261217T204504754687Z, 20261217T204658712218Z and 20261217T204854326441Z. Retrain with saved models 20261217T205049616240Z, stress scoring 20261217T205506023980Z. Beam hardening and scatter broke the first model, with 31% of open pairs flagged. Randomised training bank 20261217T205559752764Z and model 20261217T211018533624Z restored performance. Refactored conditions reproduced the development banks exactly. Protocol 436cd92. Tests 20261217T211829076480Z passed. Training 20261217T211845684356Z, calibration 20261217T215144129323Z to 20261217T220057624957Z, lock 20261217T220216905690Z (SHA-256 5e34d53d801b7f80bd7cf4684b534a61aca5bc517d38788a8c15e8c8061e32b5) committed in 0567e70 before test generation. Tests after scoring 20261217T223848709475Z passed. Test banks 20261217T222317291958Z to 20261217T223340496229Z; 11 outcome-blind replacements. A single scoring run, 20261217T223512707479Z, met the success criterion: held-out shape alarms −25.2 [−27.2, −23.2], sensitivity +1.1 [−0.4, +2.6]. [Report](final_study.md).

## 2026-12-18 — Targeted projections

Protocol and code 46779aa. Banks: training 20261217T224240460696Z, calibration 20261217T225255630958Z (nominal) and 20261217T225354230596Z (shift). Lock run 20261217T225533456849Z stopped by hand after six of eight models were saved, before any cutoff or lock was written. Restart 20261218T092130622810Z failed because the code refused to reuse saved models; 58a6c5f added a resume path. Lock 20261218T092210478125Z reused six models and trained two (SHA-256 5d5371f97991e71cc7972907963d0c831289e78dc99fd701c87339103a3c782e), committed in 5812545 before test generation. Test banks 20261218T092944613835Z and 20261218T093113893330Z. Single scoring run 20261218T093240719552Z. Tests 20261218T093620990106Z passed 207/207. Thirteen outcome-blind geometry replacements, all logged. Primary met (−12.1 [−14.5, −9.7]); uniform spacing helped most. [Report](angle_study.md).

## 2026-12-18 — 3D cone-beam check

Development on throwaway keys 200000–200899: banks 20261218T094945438946Z, 20261218T100056178807Z and 20261218T100259049605Z (the first attempt ran out of memory with 14 workers; generation now uses six). Globally pooled 3D networks stayed at the base rate (20261218T100523179609Z, 20261218T100827241917Z); a position-aware read-out trained (20261218T104321254402Z). Protocol and code cf965a2. Tests 20261218T104505377452Z passed 215/215. Training bank 20261218T104529973706Z, calibration 20261218T111500521815Z. Lock run 20261218T112237335002Z (SHA-256 aa55d758d6119b5bddcded387db0f86124326aa5f6a6eb7cf145eb7a20b56f9f), committed in e966171 before test generation. Test banks 20261218T113233099087Z (mid-plane) and 20261218T113940612339Z (off-plane). Single scoring run 20261218T114656075832Z. 202 outcome-blind geometry replacements, all logged. Primary met: held-out gap to the ideal 3.3 points [2.5, 4.1], fraction kept 0.93 [0.92, 0.95]. Tests after scoring 20261218T114854427433Z passed. Extended tools/check_results.py to verify the 3D tables. [Report](cone_study.md).

Demo and rounding. Added Figure 5 (2D against 3D) to the demo, with a tables-only refresh (`python -m src.demo_export --tables`) that rewrites results.js and the static tables from the committed CSVs without regenerating images. The export now rounds halves up, as the written reports do, so the demo shows 23.3 and 46.3 for the standard condition, matching final_study.md. The same rule corrected two report values: beam hardening and scatter 37.3% (exact 0.3725) in final_study.md and the targeted arm's ideal observer 97.3% (exact 0.9725) in angle_study.md.

## 2026-12-18 — Claims audit

Checked every relative link in tracked Markdown and the demo; links to unpublished local files under `outputs/` and `data/` are now plain paths marked local only, and a link to a private planning file was removed (the file was never committed; its ignore rule is now a pattern). Removed an interview-preparation paragraph from the critical review. Re-derived the README key findings, the V3 headline (79.0% sensitivity, 87.25% specificity), the threshold, connectivity, stress-test, angle and 3D numbers from the committed CSVs, and every number in the demo's prose from the study reports; all matched after the half-up rounding fix. Scanned for novelty, endorsement and competition wording: UF sources are cited only as research context, each with an explicit no-endorsement note. Renamed the README's "Next experiments" section, since none are pending. `tools/check_results.py` passes.

## 2026-12-18 — Long-form research report

Added a 31-page report synthesising every study (`docs/report/`, Word and PDF). Its three new figures come from the committed CSVs (`python -m src.report_figures`) and its text is built by `tools/report/build_report.js`; every number was rechecked against the results tables, rounding halves up. The check found two half-down roundings in the stress-tested holdout's condition table (independent projector 23.8%, fan beam 54.8%), now corrected to match the CSVs, the README and the demo. No study was rerun and no endpoint changed.
