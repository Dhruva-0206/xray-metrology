# Localization and surrounding-material sensitivity

17 December 2026 · [Geometry mixture pilot](shape_mix.md) · [Active inspection roadmap](revised_plan.md)

## Design

Use the identical 320 development observations from scenes 80–159, 160 open and 160 bridged, two photon levels and one seed-42 CNN. Reconstruct the original reuse and pooled ML update fits only from scenes 0–79 using the stored pilot features. Verify both reference probability vectors against pilot 2 before analysis. No refitting per perturbation. No new test cases, SAM masks, hidden-angle access by selectors or tuning of original V2 models.

For each of 12 open and bridged candidates, intervene on the fitted local geometry or the exterior used by the forward projector. The observations, reconstructed image and label stay fixed. This isolates sensitivity to errors in the inspection model, not robustness to newly acquired noisy scans.

- Shift the fitted coordinate frame ±1 pixel along the estimated interconnect axis or its perpendicular. Preserve estimated curvature, relative offset and gap.
- Change the fitted gap by ±1 pixel before applying template offsets, flooring the central estimate at 0.25 px. These are intentional errors, not proposed threshold changes.
- Outside a disk of radius 20 px about the crop center, multiply reconstructed attenuation by 0.9 or 1.1 or clip to [0,1]. The exterior includes adjacent material and portions of the two main bodies. This is not an isolated clutter perturbation. Check that the exterior never overlaps the template edit. The image-fit feature remains unchanged for exterior perturbations.
- Swap assumed detector blur between 0.35 and 0.95 px without regenerating counts.
- Privileged diagnostics substitute the true origin and orientation, add the true gap, substitute only the clean exterior, or combine these corrections. No true neck thickness is supplied. Both twins have exactly the same exterior. These diagnostics are unavailable at deployment. Altered features may be miscalibrated under fixed coefficients.

The 15-view comparator uses existing observations. The two 16-view variants use either the original selected angle or the perturbed selector's choice. The selector maximizes mean square-root count separation over nine matched pairs. Count angle changes exactly, including neighboring bins. Use the same 0.50 cutoff and 32 of 320 mandatory-first expected-loss reviews with a 5× miss cost and tie seed 31704. The cases have no mandatory exclusions. Weighted loss excludes reviewer outcomes.

The paired error intervals use 5,000 whole-scene percentile draws with replacement (31705), retaining both twins and fluxes. For post-review inference use reranked.csv, which rebuilds the queue in every draw. The post-review columns in paired.csv condition on fixed queues. Intervals are exploratory, conditional on fitted models and unadjusted for multiple comparisons.

## Results

Median / 90th percentile absolute fitted center displacement was 0.142 / 0.408 px, gap error 0.469 / 0.993 px and exterior attenuation RMSE 0.086 / 0.102. Three fits used the weak-fit fallback. A one-pixel translation is a stress test beyond the typical center error. No SAM 3 error distribution has been measured.

Each row uses its own selected 16th angle. Changes count different angle indices relative to the reference. Errors are misses / alarms, before and after the 32 reviews. Loss is five times automatic misses plus automatic alarms.

| Variant | Angle changes | Initial errors | Automatic errors | Loss |
|---|---:|---:|---:|---:|
| Reference | 0 | 37 / 21 | 21 / 21 | 126 |
| Axial −1 | 137 | 25 / 63 | 12 / 63 | 123 |
| Axial +1 | 123 | 30 / 48 | 13 / 48 | 113 |
| Transverse −1 | 65 | 45 / 21 | 27 / 21 | 156 |
| Transverse +1 | 62 | 50 / 16 | 30 / 16 | 166 |
| Gap −1 | 32 | 58 / 10 | 39 / 10 | 205 |
| Gap +1 | 56 | 7 / 75 | 2 / 75 | 85 |
| Exterior −10% | 24 | 28 / 29 | 13 / 29 | 94 |
| Exterior +10% | 10 | 59 / 14 | 40 / 14 | 214 |
| Clip exterior | 10 | 40 / 19 | 23 / 19 | 134 |
| Swapped blur | 63 | 41 / 37 | 25 / 37 | 162 |
| Known pose | 45 | 39 / 18 | 20 / 18 | 118 |
| Known pose and gap | 56 | 18 / 52 | 8 / 52 | 92 |
| Known exterior | 159 | 46 / 15 | 27 / 15 | 150 |
| All three known | 183 | 27 / 29 | 19 / 29 | 124 |

Overestimating exterior attenuation increased automatic misses by 19 [10, 27]. Narrowing the estimated gap increased them by 18 [9, 27]. Widening it reduced misses but increased false alarms from 21 to 75. Do not use deliberately biased geometry as a fix. Axial −1 raised total pre-review errors by 30 [17, 44]. Wrong blur raised them by 20 [8, 32].

Holding each perturbed geometry fixed, changing from the original angle to the new choice flipped just one pre-review call in the axial −1 variant and none in the nine other nonprivileged variants. Review ranks can still change. Even privileged pose, gap and exterior together gave 56 versus 58 initial errors, with a difference interval spanning zero. This implicates the current scoring/update pipeline as a priority for further study but cannot establish that better angle policies are futile.

## Reproduction and decision

Run src.localization_study, src.localization_score, src.localization_plot and src.localization_review through .cpu\\Scripts\\python.exe -m src.log_run on D with the pilot 1 and 2 banks present. Use outputs/localization_v2 only. It contains 4,800 feature rows, 45 evaluation rows, probabilities, paired intervals, review reranking and sensitivity.png. The first run in localization_v1 is superseded. A generator yielded mutable pose parameters that later inherited the true gap. Copying before yielding fixed the problem. Recomputed all features and verified exactly 319 changed rows, all known_pose.

Next compare an uncertainty-weighted current-view scorer with the original mixture using matched fits and independent development scenes. Prioritize residual background modeling and gap uncertainty, then revisit the value of an extra angle. Avoid fitting a scheduler to these reused observations.
