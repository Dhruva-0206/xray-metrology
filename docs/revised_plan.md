# Physics-guided active X-ray inspection of electronic interconnects

Revised research plan · 17 December 2026 · Independent undergraduate research

**Can a system use uncertainty in solder localization to choose one extra X-ray projection that reduces missed bridges without increasing false alarms at the same inspection budget?**

[Original project](project.md) · [Test](independent_test.md) · [Shift](shift_evaluation.md) · [PCB9 audit](segpcbx_audit.md) · [Novelty review](active_prior_art.md) · [Development log](development_log.md)

## Evidence and scope

V2 closes the passive inspection study. Reconstruction and enhancement changed connectivity decisions. At matched workload, adding projection evidence consistently reduced false alarms relative to the local image comparator. The all-view independent test also found more misses. Shift did not demonstrate a reliable miss reduction. Preserve both outcomes. The current 2D prelocalized benchmark, single-board pilot and PCB9 labels cannot establish industrial defect performance. Advanced packaging inspection is a target application.

The proposed contribution is a controlled comparison of localized physical hypotheses, uncertain masks and the value of an additional observation when review capacity is limited. SAM 3 localization and ML are experimental components. See the prior-art review for existing work and limits.

## Work packages and decisions

1. **Closed.** Preserve the V2 train/validation/calibration/test/shift record and independent locks. Reuse the projector, Poisson model, CNNs, surface hypotheses, review scheduler and scene-clustered statistics. Never tune V3 on V2 test or shift outcomes.
2. **Initial audit complete.** PCB9 has six mapped layer images and 422 solder annotations. Before model runs, freeze repeated-site groups and prompt/query boundaries. Check annotation completeness and protect originals. Verify raw-to-aligned transforms separately before replay.
3. **Localization.** Start with classical thresholding and a U-Net control. Compare native-scale tiled SAM 3 without updates, text/box prompts and one/five support examples on disjoint regions. No query ground-truth prompts in automatic evaluations. Use oracle boxes only as a diagnostic. Add LoRA only after a memory check and evidence of a correctable failure. Measure instance precision/recall, merges, splits, boundary distances, neighbor recovery and downstream errors. Include missed localizations in end-to-end denominators. Test robustness to tile edges. Hold neighboring depths together.
4. **Uncertainty.** Compare simple margins against disagreement across five CNNs, prompt perturbations, gap estimates, residuals and image/count preferences. Fit regularized logistic and boosted-tree baselines using out-of-fold development predictions. Assess Brier score, reliability, error recall at fixed review and confident errors. Separate localization failures from ambiguous geometry.
5. **First feasibility gate, runnable alongside localization.** Generate fresh synthetic development scenes with a single consistent 120-angle noise bank per case. Reveal 15 uniform views, hide 105, commit to zero or one extra view before reading counts. Log seeds and visible indices. Invariance test by changing hidden data before selection. Compare improved inference on the same observations, repeat exposure, random, uniform largest gap, orientation, physics separation and a privileged diagnostic ceiling. Keep the same downstream update. Advance only if the diagnostic ceiling shows useful room and a deployable selector shows promise over a strong simple baseline. Otherwise document the null and prioritize inference.
6. **Conditional adaptive method.** Fit open and connected candidates under multiple plausible boundary perturbations. Predict noisy next measurements, update evidence and estimate current expected loss minus expected loss after reranking the batch, less movement and acquisition cost. Account for review displacement. Fit a lightweight regressor to development-only simulated gains. Compare against direct physics scoring and uncertainty-only selection. Stop if no positive gain remains, the budget is exhausted or review is preferable. Evaluate 1, 2, 3, 5 and 10 extra views separately. Multi-joint shared views require a new joint forward model. Reinforcement learning is optional.
7. **New independent evaluation.** Generate disjoint V3 development, calibration, test and shift families with new seeds and varied shapes, clutter, blur and misalignment. Split by board/geometry before scan variants. Use pilot discordance to size the study. Before confirmation freeze the minimum useful miss reduction, allowable false-alarm increase, photon and travel budgets, model, cutoffs and review policy. Proposed primary comparison is versus the strongest development-selected simple selector at 10% review and equal total incident photons. Report paired scene/seed intervals, correct releases, unresolved cases, false alarms, missed bridges, exposures, latency and movement. Keep risk ratios and prevalence scenarios explicitly hypothetical. No claim of dose or throughput savings from view count alone.
8. **Physical evidence.** Use PCB9 for within-board localization and FICS for stability. Validate detector corrections, correspondence and projection consistency before any retrospective selection. Keep measured and simulated defects separate. Require independent bridge truth and additional boards for real defect accuracy.
9. **Dissemination.** Publish code and aggregated evidence within dataset terms. Prepare a reproducible report, confidence-interval plots, interactive replay with acquisition history, professor presentation and technical defense notes. Preserve failures and compare methods under the same budgets.

## Milestone tracking

The passive benchmark and first data and literature audits are complete. [Pilot 1](active_pilot.md) covers spatially separated localization, an offline SAM 3 interface check, and the first one-view experiment. [SAM 3 zero-shot inference](sam3_zero_shot.md) ran on GPU after access approval. The fixed text prompt yielded zero matches. [Visual prompting](sam3_visual.md) recovered solder masks with one, three and five positive boxes. Vary support sets and evaluate negative via and pad prompts before fine-tuning. No deployable angle advantage was established. Investigate template and update errors before scaling to learned acquisition.

[Localization and background study](localization_study.md) found sensitivity to gap and exterior errors with few decision changes from angle reselection. Test current-view scoring robustness before learning a scheduler.

[Fresh 15-view interpretation study](interpretation.md) evaluated boosted evidence models and error-aware review. Preserve keys 20000–20479 as development only. Next compare nuisance-aware training against the simpler boosted controls.

[Negative prompts and robustness](sam3_negative_results.md) evaluated three orders and six locked confidence cutoffs. Negative via and pad boxes suppressed true matches along with false positives. Keep fixed-cutoff controls and obtain independent regions before further selection.

[Hybrid evaluation](hybrid.md) completed on PCB9. Independent clearance validation remains open.

[Depth analysis and feature ablation](depth.md) completed. Retain intensity-only selection as a control and evaluate refinement reliability on fresh regions.

[Correction pilot](correction.md) completed on a separate PCB9 strip. Investigate layer-4 coverage and validate uncertainty rankings before acquisition decisions.

[Layer 4 recovery and review ranking](recovery.md) completed on development data. Keep both risk controls and verify compact-array behavior on independent pitches and via arrays.

[Sequential controller study](adaptive.md) compared uniform, random, static and adaptive scanning. Angle superiority remains unsupported. Validate stopping under shift before escalating scheduler complexity.

[Stopping stress test](stopping.md) completed. Preserve both raw and scaled controls. Investigate full-scan misses before confirmatory work.

[Full-scan sensitivity study](sensitivity.md) completed. Revalidate earlier checkpoints before combining the improved readout with stopping. Retain the frozen comparator and track thin bridges and alarm rates under shift.

[End-to-end checkpoint evaluation](integrated.md) completed on fresh synthetic cases. Keep the 15-view and full controls. Quantify false-negative costs and validate selected policies independently.

[Acquisition policy selection](acquisition_cost.md) froze the improved 15-view detector for independent testing. Preserve adaptive 90%, 95% and 25-view comparators. Keep the 61000 and 62000 series as development evidence.

[Final V3 holdout](final_v3.md) closed. The primary cost contrast was inconclusive. Retire keys 70000–70399 and 71000–71399. Keep future physical validation separate.

[Physical image studies and same-machine V3 replay](physical_validation.md) completed. Independent physical bridge labels and scanner correspondence remain unresolved.

[Final referee review](final_referee_review.md) and [novelty update](final_novelty.md) distinguish the original active-inspection hypothesis from the frozen benchmark. Preserve retired holdouts and separate physical feasibility from synthetic defect outcomes.

[Equal-material controls](material_controls.md) completed. Retire keys 80000–80239 and 81000–81239. New experiments should distinguish interrupted-neck structure from total attenuation while preserving the V3 lock.

[Connectivity-aware development](neck_study.md) completed. Preserve the combined candidate and earlier baseline for unseen interruption geometries. Do not tune on the 92000 and 93000 evaluation blocks.

[Unseen interruption study](unseen_study.md) complete. Retire 100000–100149 and 101000–101149. Carry the locked hard-negative and combined models forward without selecting a winner here. Next compare matched total photon budgets.

[Equal-photon evaluation](photon_study.md) complete. Retire 110000–110159 and 111000–111159. Next compare threshold-only changes against additional measurements on fresh scenes.

[Threshold-only study](threshold_study.md) complete. A calibration-fitted cost cutoff on the original 15 views beat recalibrated 25 adaptive views, −0.032 [−0.056, −0.008], at the price of lower specificity. Retire keys 120000–122399. Next test whether a projection-domain connectivity statistic reduces cut false alarms at locked sensitivity.

[Connectivity classifier](connect_study.md) complete. A canonical-patch classifier on raw FBP and CNN channels cut central-cut false alarms by 18.5 points [14.3, 22.9] at unchanged sensitivity on fresh scenes. The held-out slit-shape primary was inconclusive (−3.1 [−6.5, +0.4]) with 6.8 points higher sensitivity. Retire keys 130000–147149. Next train on varied interruption shapes and confirm on fresh held-out families with a different projector.

[Stress-tested holdout](final_study.md) complete, and the prespecified criterion was met. Pooled over nine conditions, held-out break shapes called bridges fell by 25.2 points [23.2, 27.2] against the locked combined detector, with sensitivity +1.1 [−0.4, +2.6]. The fall was significant under every condition, including an independent projector, fan beam, beam hardening with scatter, centre error and two out-of-range settings. Open alarms rose by 1.6 points. Retire keys 150000–188149. Next: targeted neck-aligned angles with the improved detector, then a 3D cone-beam ideal-observer check.

[Targeted-angle study](angle_study.md) complete. The primary contrast met its rule: at equal dose, aimed views called 12.1 points fewer held-out breaks bridges than repeated views [9.7, 14.5]. The secondary arms show this came from repeats degrading the classifier. Aimed views gave no net gain over 15 views and cost 3.0 points of sensitivity, while five uniformly spaced views lowered held-out alarms by 6.8 points [4.4, 9.2] at unchanged sensitivity. The ideal observer differed by at most 0.6 points between arms. Retire keys 190000–195199. Next: the 3D cone-beam ideal-observer check.

[3D cone-beam check](cone_study.md) complete, and the prespecified criterion was met. On held-out break shapes, a learned 3D classifier ranked 96.3% of pairs correctly against 99.6% for the exact ideal observer, a gap of 3.3 points [2.5, 4.1], against 9.9 in 2D. It kept 0.93 of the ideal's advantage against 0.79 in 2D, and called 6.4% of held-out breaks bridges at 81% sensitivity. The 3D task is easier, so the comparison is descriptive. Retire keys 200000–203799. The planned experiments are complete; next is the claims audit, repository cleanup and the long-form report.
