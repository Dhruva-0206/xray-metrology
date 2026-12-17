# Acquisition costs and final methodology selection

17 December 2026. **Freeze the improved 15-view detector for independent evaluation.** Retain adaptive 90% and 95% stopping as cost and sensitivity comparators, alongside the full adaptive scan. No independent validation is claimed. The [integrated study](integrated.md) development outcomes were already visible when this analysis was designed.

## What is frozen

The [selection record](acquisition_selection.json) binds the choice to the integrated model lock. Use the 15 uniform indices 0, 8, …, 112 (12° spacing), seed-42 CNN, original template fit and 26-feature shape and projection detector. The count increment at this checkpoint is zero. The raw bridge threshold is 0.46954309423565055. Temperature 0.8527356754146693 scales reported confidence. Stop at 15 regardless of confidence. No extra measurements are bought. Other acquisition experiments retain their original defaults.

This comparison selects among existing policies at frozen detection thresholds. It does not optimize all possible thresholds, assign a cost to human review, or assume a free perfect reviewer. The controller can still run separate adaptive experiments.

## Decision rule

Compare the common initial scan with four strategies (adaptive, uniform, one seeded random path and static physics) at five further fixed budgets (16, 17, 18, 20, 25 total) and three confidence levels (90%, 95%, 99%). This gives 33 policies. Recompute and verify stored scores from the locked models. Each domain contributes 240 synthetic scenes, each with two open and two bridged cases spanning both fluxes. The adaptive-trained readouts are shared across strategies.

Per-case loss in false-alarm units equals

    p × M × miss rate + (1 − p) × false-alarm rate
      + c × [p × mean extra views on bridges + (1 − p) × mean extra views on opens]

Use equal nominal and shifted domain weights. The reference scenario uses the balanced benchmark prevalence p = 50%, miss cost M = 5 and incremental view cost c = 0.01. The first 15 exposures are common. The assumed price makes ten extra views cost one tenth of an alarm. No scanner prices, motion costs, field prevalence or industrial acceptance criteria were available. Prevalence weighting assumes stable class-conditional outcomes and does not refit the model.

Choose the lowest weighted mean view count within one paired standard error of the minimum mean loss. Break ties by cost then name. Estimate the standard error of each policy's loss difference to the minimum from whole-scene differences, combining independent domain variances with equal weights. Reference intervals below use 5,000 paired whole-scene resamples within each domain (seed 51902). They are descriptive, conditional on the fitted models and observed selection, without multiple-comparison or selection adjustment.

## Reference results

|Policy|Mean views|Mean cost|Cost minus 15 views, paired 95% interval|
|---|---:|---:|---:|
|Initial 15|15.000|.6120|0|
|Adaptive 90%|18.357|.6153|+.0034 [−.0376, .0434]|
|Adaptive 95%|19.606|.6221|+.0101 [−.0335, .0530]|
|Static 95%|19.609|.6336|+.0216 [−.0238, .0662]|
|Random 95%|19.652|.6413|+.0293 [−.0086, .0669]|
|Uniform 95%|19.617|.6915|+.0795 [.0419, .1201]|
|Adaptive 25|25.000|.6776|+.0656 [.0208, .1089]|

The initial scan had the lowest point estimate. Neither adaptive stopping comparison establishes a reliable difference from it. Compared with 25 adaptive views, 15 views save 40% of exposures. These are simulated view counts. Computation, elapsed time and physical dose were not measured.

|Policy|Nominal misses / alarms|Shift misses / alarms|Nominal cost|Shift cost|
|---|---:|---:|---:|---:|
|Initial 15|88 / 51|125 / 59|.5115|.7125|
|Adaptive 90%|88 / 61|109 / 71|.5583|.6724|
|Adaptive 95%|88 / 61|106 / 75|.5694|.6748|
|Adaptive 25|88 / 61|106 / 78|.6219|.7333|

There are 480 positives and 480 negatives per domain. Initial sensitivity falls from 81.7% to 74.0% under shift. Relative to the initial scan, adaptive 95% prevented 19 net misses with 16 extra alarms under shift. It added 10 alarms with equal misses under nominal conditions. The domain is unavailable to the controller. Do not use the domain label to choose a policy at inference.

## Sensitivity to assumptions

At p = 50% and M = 5 the estimated break-even cost per extra view against the initial scan is .00900 for adaptive 90%, .00780 for adaptive 95% and .00344 for adaptive 25. Below each threshold the corresponding alternative has lower estimated mean cost. Break-even and the one-standard-error rule are different criteria.

Grid prevalence values are 0.1%, 0.5%, 1%, 5%, 10% and 50%. Miss costs are 1, 2, 5, 10 and 20. Extra view prices are 0, .001, .005, .01, .02, .05 and .10. Among 210 scenarios, the rule selected initial 15 in 140, uniform 17 in 49, random 16 in 11, adaptive 90% in six and adaptive 95% in four. Grid frequencies are not deployment probabilities. At the reference prevalence and price with a 20× miss cost, adaptive 95% minimized mean loss and adaptive 90% won the resource preference. At low prevalence an always-open control could be economically attractive but unsafe. This grid compares only functioning inspection strategies.

## Reproduce and validate

On D with the original integrated banks, sensitivity artifacts and model locks, run

    .cpu\Scripts\python.exe -m src.log_run src.acquisition_cost
    .cpu\Scripts\python.exe -m src.log_run src.selected_detector
    .cpu\Scripts\python.exe -m src.log_run tests

Local outputs under outputs/acquisition_cost_v1 include domains.csv, primary.csv, sweep.csv and selection.json. The second command verifies the tracked selection and regenerates first, middle and last scenes per domain, both fluxes and both twins. It checks the exact 15 reads and final call on 24 live paths. For simulated use obtain run, models, record from src.selected_detector.selected_detector() and call run(read, flux, blur) with a 128-bin column reader.

Next evaluate the frozen choice without reselection on disjoint scenes. Report loss, misses, alarms and views separately by domain, including half-pixel bridges. Keep equal scenario weights and the same price grid. Require independent hardware evidence before any industrial claim.
