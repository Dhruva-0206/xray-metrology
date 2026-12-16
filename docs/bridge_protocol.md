# Bridge study protocol · proposed V2

[Project record](project.md) · [Prior evidence](applicability.md) · [V1 review](critical_review.md)

## Questions and scope

**Primary question.** At equal review workload and acquisition budget, does adding local projection evidence to an image-only rule reduce simulated bridges automatically released as clear, while keeping false alarms within a prespecified limit?

**Secondary questions.** When do reconstruction and enhancement erase an observable connection or invent one? Does subpixel localization improve clearance estimates on open pairs? Do boundary and projection losses preserve connectivity under changed geometry? A single extra view is optional.

Use prelocalized 2D pairs. The primary truth is continuous connectivity of simulated material. An isolated 2D slice cannot establish a complete electrical path in a real assembly. Treat exact tangency separately. For open pairs report separation. For connected pairs report minimum neck width under a fixed geometric definition. Never map a missing or merged component directly to a verified defect without a defined classifier.

## Proposed order of work

1. **Validate the task.** Finish bridge-specific citation tracing and seek authorized real references. Decide whether a genuine 3D study is feasible. In its absence preserve the simulation title. Define output classes, label checks, unresolved cases and the intended decision maker.
2. **Audit measurement before retraining.** Reuse V1 checkpoints. Compare integer, linear interpolation, gradient and local profile fits with continuous and clean targets. Track both boundary locations and the row of the minimum. Compare sampling, noiseless CT, noisy CT and enhancement on the same geometry. Signed differences telescope along a fixed chain, but absolute errors and nonlinear interactions do not.
3. **Build V2 matched pairs.** For each base scene generate open and connected versions with the same layout and surroundings. Vary positive gaps, thin to thick necks, subpixel phase, pad shape, arrays, rotation and nearby material. Independently verify topology before and after sampling. Label cases lost on the clean grid. Put both twins and all repeated views, noise and crops in the same split. Avoid label-correlated filenames or generator shortcuts.
4. **Establish detectability.** Predefine noise and view budgets, including whether dose per view or total dose is fixed. Record misses vs bridge thickness and false connections vs open gap by blur and view count. Include independent projector and unseen-shape stress sets. Measure the resolution limit before adding complexity.
5. **Benchmark enhancement.** Evaluate FBP, Gaussian, one edge-preserving filter, one iterative or TV reconstruction, the four loss variants and one stronger learned baseline if feasible. Give all methods a frozen common connectivity decision rule and a separate detector sensitivity check. V1 checkpoints saw no bridges. Use them only for exploratory transfer, then retrain on V2. Start with five matched seeds, longer budgets and early stopping. Report runtime, stability and loss sensitivity.
6. **Test review policies.** Freeze initial predictions. Compare calibrated image-only confidence, global residual, angular-subset disagreement and local open-vs-connected projection fits. Fit nuisance geometry and background under equal budgets with no true masks at inference. Check independent held-out angles excluded before reconstruction separately from reused evidence. Count mandatory reviews toward the quota. If the image-only rule matches the complex rule, retain the simpler rule.
7. **Validate and report.** Freeze selection, calibration, outcome definitions and code before final scoring. Report paired intervals and real-image limitations. Inspect FICS for stability on repeated regions only, unless independently labeled defects become available. A separate optional follow-up compares one fixed, random or informative new angle on identical unresolved cases. Report correct, wrong and unresolved outcomes.
8. **Communicate.** Produce the detectability map, paired error table, risk–coverage curves, failure gallery, reproducible report and a small demo. Update the résumé only with completed, defensible results. Prepare an oral defense based on one failure case.

## How the proposed experiment can fail

- If clean rasterization already removes a connection, count it as a sampling failure. Do not charge it to the CNN. Report end-to-end errors as well as the attribution table.
- Count enhancement erasure among true bridges correctly identified on FBP. Count enhancement invention among true open pairs correctly identified on FBP. Report reverse corrections and unresolved transitions alongside these counts. Audit changed images to distinguish threshold crossings from true morphological changes.
- A 10% review quota is an exploratory example. Also examine 5% and 20%. Choose a product-relevant primary budget before confirmatory testing. Match workloads with fixed tie handling. Report actual prospective coverage when applying fixed calibrated cutoffs. A case sent to review has unknown final disposition until a reviewer adjudicates it.
- Primary outcome is automatically cleared bridges divided by all true bridges. Also report automatic false alarms per true open pair, correct releases, class-specific review rates, residual error among automatic calls and time per case. Prevent the trivial policy of flagging everything by setting a false-alarm cap and reporting useful releases.
- Require a predefined meaningful reduction and allowable false-alarm increase. Base sample size on independent scene-level disagreements. Resample underlying scenes with twins and repeats intact, report 95% intervals and seed variability. A wide interval means insufficient evidence.
- If the added projection signal does not help, report the operating conditions and uncertainty. Only claim equivalence when a properly powered equivalence analysis supports it. If all failure modes arise from one sampling rule, reframe as a measurement study.
