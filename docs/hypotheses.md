# Proposed hypotheses and evaluation decisions

Planning document only · 16 December 2026 · [Rationale](research_gap.md)

## Primary test

For prelocalized pairs, compare two review policies using the same reconstructed input, same subpixel extractor, same initial pass/fail calls and same eligible scans. Policy A ranks review priority from a calibrated signed distance to the clearance threshold. Policy B adds the difference in noise-normalized projection fit between constrained passing and failing geometries. Fit nuisance parameters symmetrically with equal budgets. Avoid using true masks or simulated reference gaps at inference. Constrain the evidence comparison to rays sensitive to the local pair while accounting for background attenuation.

An example of appropriate evidence is a provisional pass for which the best passing and failing shapes both explain the observation within calibrated tolerances. The result should trigger review only if the policy improves decisions compared with the margin alone. If neither fits, flag model mismatch rather than silently accepting the closer fit.

| Hypothesis | Paired contrast | Evidence against the hypothesis |
|---|---|---|
| H1. Fractional localization reduces quantization effects. | Integer vs linear interpolation vs profile fitting on the same continuous pairs at multiple subpixel offsets. | Error and phase sensitivity persist or increase on clean data. |
| H2. Image fidelity is an unreliable proxy for decision quality. | Within each scan, record changes in image error, gap error and decision relative to FBP. | Improvements consistently track better measurements and decisions across prespecified conditions. |
| H3. Facing-edge supervision benefits specific degraded conditions. | CNN 2 vs 1 and CNN 4 vs 3 under planned blur and view-count strata. | Edge L1 improves but gap error and false passes do not. |
| H4. Projection evidence improves triage beyond gap margin. Primary. | Policy B vs A at matched review workload with false fails constrained. | No meaningful reduction in wrong releases, unacceptable false fails, or collapse under plausible mismatch. |
| H5. A selected extra view can resolve more ambiguous cases. Optional. | One selected vs one fixed or random view for identical unresolved cases. | More wrong resolutions or no useful gain at equal acquisition cost. |

## Decisions to freeze before final scoring

1. Use the V1 six-pixel threshold for continuity. Treat it as experimental. Include exact equality and both sides of the near-zero margin. Represent unmeasurable cases as mandatory reviews charged to the same budget. Report any infeasible budget.
2. Choose the primary model and extractor on development data. Preserve V1 as exploratory. Hold geometry families out before generating scan variants. Separate development, calibration and final evaluation. Do not select policies using final outcomes.
3. Proposed primary workload is 10% reviewed, with 5% and 20% secondary. For a batch study use identical integer quotas and a fixed tie rule independent of labels and geometry IDs. In a prospective simulation freeze calibration cutoffs and report achieved coverage. Distinguish the two designs.
4. Primary outcome is automatic passes among all truly failing cases, including deferred failures in the denominator. Report automatic fails among true passes, review by class, correct passes, errors among automatic calls and class counts. Also report the fraction of released parts that truly fail, which depends on prevalence. Never use these denominators interchangeably.
5. Set a minimum worthwhile decrease in false passes and the maximum acceptable increase in false fails before test access. Use paired differences with geometry-clustered intervals and variation across training seeds. Size the evaluation using discordant geometries. Wide intervals mean inconclusive evidence, not equivalence.
6. Compare a global residual, angular-subset disagreement and local competing fits. Separate reused views from genuinely withheld views. Withhold before reconstruction and keep acquisition budgets identical across methods. Stress-test blur error, alignment and shapes outside the fitting family.
7. Treat FICS as a separate stability study unless independently calibrated dimensional references are obtained. Restrict the primary claim to simulated horizontal clearance. Reserve extra-view acquisition for a separate analysis.

No hypotheses here are confirmed. No new training, calibration or test-set evaluation was performed for this review.
