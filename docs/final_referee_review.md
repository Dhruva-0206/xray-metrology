# Final independent-style referee report

17 December 2026 · Reviewed through commit ea023a8 · [Novelty reassessment](final_novelty.md) · [Frozen protocol](final_v3_protocol.md) · [Held-out results](final_v3.md) · [Physical evidence](physical_validation.md)

This is an internal adversarial review of the code, records and aggregate outcomes. It is not external peer review. No model, evaluation case, decision threshold or primary endpoint was changed during review.

## Recommendation

**Reject the current broad industrial or new-method paper. Encourage a substantially narrower empirical submission after major revision.** The engineering and evaluation discipline are strong for an undergraduate research project. The core algorithmic advance is modest. The project has a useful result about tradeoffs and a much weaker case for improved industrial inspection. A focused workshop paper or research report is realistic. A claim of a validated inspection system would fail review.

**Suggested title**

*When Are Extra X-ray Views Worth Acquiring? A Paired Simulation Study of Solder-Bridge Detection Under Geometry Shift*

**Question the experiments actually answer**

For a known pair in a 2D phantom, how do fixed and sequential scanning policies trade missed connections against alarms and extra exposures as geometry changes?

**Answer in one paragraph**

Across 800 new simulated geometries, the frozen 15-view classifier used fewer exposures than sequential scanning. Its prespecified pooled cost advantage over adaptive 95% stopping was inconclusive. Under geometry shift, adaptive stopping caught 35 additional bridges and raised 44 additional false alarms. The 15-view method detected only 47 of 160 shifted half-pixel bridges. Separate physical image studies documented localization and apparent-gap instability. They cannot establish electrical defect detection performance.

## What deserves credit

* The project retained earlier failures, including the V2 miss penalty. The progression from discrete clearance to connected twins addresses a real validity problem.
* The final protocol was committed locally before generating the V3 holdout. Model, threshold and temperature checks, disjoint keys, shared counts across strategies and paired scene resampling reduce common sources of optimistic bias.
* The simple 15-view control was allowed to win development selection. Causal reads, hidden-count tests and 24 live checks support the implementation. The [replay audit](replay_manifest.json) increases confidence in the numbers.
* The real-data work reports coverage as well as error, and isolates repeated sites. The impact of missing measurements is scientifically useful.

## Evidence by work package

|Work|Finding that survives review|Boundary on interpretation|
|---|---|---|
|[V1 CNNs and metrology](measurement_results.md)|For CNN 1, changing integer extraction to linear interpolation reduced six-pixel decision errors from 48 to 3 across 512 validation scans.|All gaps were positive. The scans reused 64 geometries and the study excluded cases very near six pixels. This is evidence of an estimator confound.|
|[V2 frozen fusion](independent_test.md) and [shift](shift_evaluation.md)|At fixed review workload, all-view fusion left 20.8 more automatic misses and 54.8 fewer false alarms on average than image-only. The primary criterion failed.|AUC, fewer alarms or a favorable shift subset cannot rescue a failed joint endpoint. The outcomes of manual review are unknown.|
|[SAM 3 prompts](sam3_negative_results.md) and [hybrid boundaries](hybrid.md)|The support-tuned one-box cutoff transferred poorly. For 299 filtered pairs, refinement reduced gap MAE from 1.716 to 1.692 px while positive bias increased.|The prompt orders reuse one board. Segmentation overlap does not validate clearance. SAM 3 does not supply the final V3 bridge classifier.|
|[Correction](correction.md) and [recovery](recovery.md)|Correction reduced matched MAE on 23 pairs. A compact-array rule restored 12 missing pairs after failure inspection.|The strip is development data. Restoration of all pairs there is a targeted rescue. The 39.2% result excludes missed pairs.|
|[Angle pilot](adaptive.md), [stopping](stopping.md) and [integration](integrated.md)|A controller can acquire sequentially and often stop early. Other angle policies produced comparable savings.|The previous zero-change finding belongs to an earlier detector. It cannot be carried forward as a guarantee.|
|[Sensitivity study](sensitivity.md)|The improved 25-view readout reduced misses at calibrated operating points on a separate development comparison.|The shifted improvement weakened at a common 0.50 threshold. The final primary method uses 15 views. The earlier 34.4% miss reduction is not the final result.|
|[Cost selection](acquisition_cost.md) and [V3 holdout](final_v3.md)|The frozen baseline had a lower pooled cost estimate and higher pooled specificity, with lower pooled sensitivity than adaptive 95%.|The primary cost interval includes zero. No superiority, equivalence or noninferiority conclusion follows.|
|[FICS and PCB9](physical_validation.md)|Registered FICS coverage fell from 91.7% to 55.2% across depth bands. On PCB9, the two spatial folds gave .761 detection F1. Both methods produced 1.608 px MAE on 531 shared edges.|These are apparent gaps and component measurements. At four slices away only 157/610 eligible measurements survived. One assembly or board cannot establish board-level generalization.|

## Primary arithmetic audit

Recomputed from the archived V3 summary during review, without rescoring or searching for a new policy. Across 3,200 cases there were 1,600 positives and 1,600 negatives. Only 800 geometry clusters are independent simulation units.

|Method|Misses|Alarms|Extra views beyond 15|Reference cost per case|
|---|---:|---:|---:|---:|
|Frozen 15|336|204|0|0.58875|
|Adaptive 95%|311|247|14,861|0.60957|

Adaptive prevented 25 net misses but added 43 alarms. The miss penalty of five gives 125 avoided loss units. After alarms, the advantage is 82 units before charging for views. The reference acquisition price adds 148.61 units. Thus the primary difference (15 minus adaptive) is −66.61 / 3,200 = −0.02082, with paired 95% interval [−0.05528, +0.01400].

**Post hoc interpretation only.** The observed break-even price is 82 / 14,861 ≈ 0.00552 alarm units per extra view at the prespecified prevalence and penalty. The sign changes below that price. This is an estimate from the two fixed arms, without a confidence interval. Do not adopt it as a new threshold. The 195/210 grid count compares 15 with adaptive 95% only. It is not the probability of choosing the best policy.

Under shift the 15-view detector achieved 72.38% sensitivity and 90.13% specificity. Adaptive 95% achieved 76.75% and 84.63%. The corresponding 15-minus-adaptive differences were −4.38 percentage points [−6.38, −2.50] and +5.50 [3.88, 7.25]. Treat these as descriptive secondary contrasts. A higher shifted ROC AUC for the 15-view method (.918 versus .911) coexists with lower sensitivity at its chosen cutoff. This makes a threshold-only explanation plausible. The study does not establish why the policies differ.

## Major objections, ordered by impact

### 1. No physical validation of the primary endpoint

The real scans lack independent bridge labels and a validated projection-to-volume map for this simulator. SegPCBX masks cannot identify open versus conducting connections. FICS depth variation measures a changing cross-section. Applying the same 2D model to those rays without calibration would compound the problem. Remove production-readiness language. For industrial claims obtain independently verified defects and hard negatives across boards, match geometry and exposure settings, and hold out boards or lots. Use electrical tests for continuity and an independent structural reference for dimensional claims. State which endpoint each label verifies.

### 2. The simulator may reward a shortcut

The clean bridge twin adds material to an otherwise matched shape in [the generator](../src/bridge_v2.py). Projection signatures may respond to additional attenuation or a familiar neck profile even without learning connectivity. Connectivity is checked in local high-resolution masks. The classifier sees rasterized observations. These facts do not prove a shortcut, but leave one plausible. The simulator and forecast also share projection physics and known scan settings. A strong follow-up would compare equal-mass disconnected deposits, very narrow open gaps and bridge-like clutter, then vary the projector, blur knowledge and detector response independently.

### 3. The value of an extra measurement is confounded

The original [roadmap](revised_plan.md) asks whether localization uncertainty can direct one extra view at equal workload. The final [controller](../src/adaptive.py) uses model-predicted count separation with nuisance weights. It has no SAM mask uncertainty input or review-queue objective. Its static and adaptive scores are identical for the first extra view by construction. V3's primary comparison changes the number of views, total incident photons, the checkpoint classifier and the threshold. New angles do not update the original CNN image or fitted geometry. These are legitimate policy comparisons, but they cannot identify the isolated value of angle selection. Compare repeat exposures, uniform and adaptive angles at equal total photons and matched false-alarm rates. Include a 15-view threshold-only comparator and a reconstruction updated with every purchased view.

### 4. Detector and comparator fairness

[Checkpoint training](../src/integrated.py) uses adaptive paths only. Applying these readouts to uniform and random paths tests one shared pipeline but may disadvantage controls. There is one random trajectory per holdout case. The final comparator set lacks a strong task-trained image-only and projection-only model under identical splits and tuning budgets. The earlier ablations answer narrower development questions. Evaluate policy-specific and mixed-policy training, repeat random paths and include a task-adaptive literature baseline before claiming a better acquisition algorithm. An additional modeling objection is that fitted image templates and count evidence reuse the initial observations. Avoid describing the resulting scores as independent confirmation or a calibrated Bayesian posterior.

### 5. Statistical and economic limits

A paired scene bootstrap was preferable to case-wise independence. Uncertainty remains conditional on the chosen CNN, training sample and simulator. The balanced cohort and equal nominal/shift mix are assumptions. The grid holds calls fixed and assumes stable within-class behavior. A constant-pass or constant-flag policy can expose how unrealistic the implied utility is at extreme prevalence. Such policies are analytical controls only. Report sensitivity constraints, actual acquisition and motion costs, and uncertainty in prevalence before recommending an operating policy. The synthetic per-pair policy also cannot price a shared board exposure that benefits many joints simultaneously. No evidence supports equating view savings with time or dose savings.

### 6. The repository is easier to replay than to reproduce independently

The same-machine replay matched 17 artifacts. It inherited source weights, fitting inputs and local archives. The earlier audit recorded unrelated environment conflicts. A clean machine test, redistributable simulation-only path from seeds to checkpoints, versioned release instructions and aggregate tables suitable for peer inspection would make this a credible benchmark artifact. Do not imply that private code or a checksum alone enables external replication.

## What to submit and what to cut

**Defensible manuscript:** a simulation-led benchmark with a mixed primary result. Lead with the frozen comparison. Show cost intervals, misses and alarms together, then width-stratified failures. Place the real-data study in a separate feasibility section or appendix with denominators and no defect accuracy inference. Move CNN history, SAM prompting, exploratory threshold sweeps and the compact-array rescue to supplementary material. Keep V2's failed endpoint visible in the development history. Avoid a single architecture diagram connecting branches that do not exchange data.

**Minimum revision for a workshop:** state the experimental unit and frozen chronology, include the break-even derivation as exploratory, supply aggregate comparison tables and a runnable simulation example, and state all limitations above. A negative result is acceptable if the methods and uncertainty are clear.

**For a stronger methods paper:** prioritize matched-photon and threshold-only controls plus equal-mass hard negatives. Then repeat with a genuinely different imaging model and new test cases. For a physical inspection paper, independent labeled boards take priority. Retire the existing V3 keys permanently from model selection. If new work changes an endpoint, disclose it as a new study.

**Bottom line:** the strongest evidence is that the preferred inspection policy depends on the error budget and the geometry distribution. The work does not establish general superiority of adaptive acquisition, reliable subpixel detection or a physical bridge detector. Its credibility depends on keeping those distinctions intact.
