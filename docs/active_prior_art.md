# Prior art for active interconnect inspection

17 December 2026 · Targeted novelty review supplementing the [earlier literature matrix](literature_review.md).

## Decision

**Pursue a single extra projection feasibility study.** A stronger research question than segmentation alone is whether measurement selection informed by localization uncertainty can reduce automatic bridge escapes without increasing false alarms, at equal photon and review budgets. Treat this as a hypothesis. The reviewed records do not establish a first-in-literature claim.

The [SCAN research agenda](https://faculty.eng.ufl.edu/navid-asadi/research/) explicitly connects incomplete X-ray measurements, interconnect defects and advanced packaging metrology. The most relevant finding is that Asadi and collaborators already evaluated SAM 3 on advanced package X-ray data. Their dense-array limitation motivates studying downstream errors. PCB9 is a PCB example, not their chiplet dataset.

## Nearest work and design implications

| Source | What it already covers | Consequence for our design |
| --- | --- | --- |
| [Few-Shot Segmentation of Advanced 3D IC Structures Under Varying X-ray Acquisition Strategies, ISTFA 2026](https://doi.org/10.31399/asm.cp.istfa2026p0018) | Prompt-only FSS-SAM3 on H100 C4 and microbump CT and precision angle laminography, with difficulties on repetitive dense structures | Reproduce prompt-only behavior as a comparator. Measure missed neighbors, merged instances and downstream inspection loss. No novelty claim for applying SAM 3. |
| [Industrial SMT solder bridge detection, 2026](https://link.springer.com/article/10.1007/s00170-026-17943-8) | Production BGA X-ray localization and bridge detection in a staged pipeline | Direct industrial comparator. Real bridge labels remain essential for a field accuracy claim. |
| [PhysicalDB SegPCBX](https://physicaldb.ece.ufl.edu/index.php/segpcbx-dataset/) | Component annotation on reconstructed PCB layers | Supports localization and geometric priors. It does not give bridge verdicts. |
| [Task-driven imaging in cone-beam CT](https://pmc.ncbi.nlm.nih.gov/articles/PMC4457372/) | Task-specific prospective acquisition and reconstruction design | Compare against physics-based detectability before adding learning. |
| [Multi-task fluence and regularization optimization](https://pmc.ncbi.nlm.nih.gov/articles/PMC5881947/) | Optimizing CT performance over multiple tasks and locations | Adding per-joint values together is insufficient as a novelty claim. Test overlap, shared measurements and the worst-served joint. |
| [Sequentially optimized projections in X-ray imaging](https://arxiv.org/abs/2006.12579) | Bayesian sequential geometry choice and changing ROIs under a Gaussian model | Compare to information-oriented selection. Distinguish decision costs from reconstruction uncertainty. |
| [Sequential experimental design for X-ray CT, 2024](https://ir.cwi.nl/pub/34320/34320.pdf) | Learned sequential acquisition in CT | A learned angle policy by itself is prior art. Measure incremental benefit and latency. |
| [Task-adaptive CT defect detection, 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11433431/) | Defect-informed angle selection with a variable number of views | Closest industrial acquisition comparator. Compare at matched views, photon counts and workload. |
| [Dynamic angle selection and stopping](https://www.aimsciences.org/article/doi/10.3934/ammc.2025010) | Stopping in sequential angle selection | Stopping alone cannot carry the contribution. |
| [Angle and dose allocation, 2026](https://research-portal.uu.nl/en/publications/deep-reinforcement-learning-for-optimising-angle-selection-and-do/) | Dose-aware RL with angle-dependent noise and defect detectability | Separate extra photons from better angles. Use equal-total-photon comparisons. |
| [ActiveInspect, 2026](https://pubmed.ncbi.nlm.nih.gov/42590707/) | Budgeted multi-view evidence selection, zoom, reference retrieval and stopping from pre-acquired data | Retrospective replay alone does not demonstrate scanner control. Separate the physical forecast from learned evidence selection. |
| [Joint active feature acquisition and classification](https://proceedings.neurips.cc/paper/2018/hash/e5841df2166dd424a57127423d276bbe-Abstract.html) | Joint learning of what to observe and how to classify | Include a direct predictive acquisition baseline and report costs. |

## Proposed distinctive test

For a matched open/bridge pair, propagate several plausible localizations and boundary shapes into predicted Poisson counts. Compare selecting an angle from one best mask against averaging expected decision improvement over plausible masks. Charge false releases, false rejects and the opportunity cost of displacing another case from a finite review queue. One new view must earn its place against reinterpreting existing evidence. Evaluate confident wrong cases separately. A later shared-view study must simulate a joint forward model with overlapping structures.

Ablate mask uncertainty, the physics forecast and the queue constraint one at a time. If geometry alone matches the proposed policy, report the simpler result. If extra data add little even for a privileged observer, investigate limits of inference instead. The existing tradeoff remains a useful result regardless of the extension.

## Scope and limits

Screened publisher pages, institutional repositories, indexed abstracts, open articles and the official [SAM 3 repository](https://github.com/facebookresearch/sam3). Query combinations included PCB solder bridge X-ray inspection, SAM3 segmentation Asadi CT PAL, sequential Bayesian tomography, defect-specific view and dose selection, multi-location detectability, active inspection and cost-sensitive acquisition. This is a scoped review, with abstract-level access for several papers including ISTFA. No systematic database, patent or exhaustive citation review was completed. Before relying on these comparisons, obtain full methods for the closest papers, check forward citations and search for joint deferral and physical acquisition under shared capacity. An exact intersection was not established in the sources reviewed. Absence from this search is not proof of novelty.
