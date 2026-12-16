# Industrial need and revised novelty assessment

[Project record](project.md) · [Original evidence matrix](evidence_matrix.md)

## Who would use this?

An automated X-ray inspection engineer or verification operator must decide which candidate calls to review when scan time and review capacity are limited. The candidate application is **triage of already located neighboring joints**. Cost reductions, improved throughput and reduced field failures are potential downstream benefits. We have no production study establishing them.

## Evidence added after the initial review

| Evidence | What it establishes | Boundary of the claim |
|---|---|---|
| [Zhou, industrial BGA bridge detection, 2026](https://link.springer.com/article/10.1007/s00170-026-17943-8) | A real production study uses a sensitive detector and human verification to manage missed bridges and false alarms. The data availability statement cites industrial confidentiality. | Supports the workflow. Detection boxes and production X-rays do not establish CT clearance accuracy or give us a test set. |
| [Texas Instruments guide, section 7.2](https://www.ti.com/lit/an/slda021b/slda021b.pdf#page=13) | Recommends verifying suspected AXI defects before rework because false calls occur. | Manufacturer guidance for a specific context. No general six-pixel rule follows. |
| [OMRON CT inspection system](https://www.omron.com/global/en/technology/omrontechnics/vol51/017.html) | Describes production constraints on acquisition time and solder shape reproduction, including void inspection. | Vendor evidence of engineering requirements, not a benchmark of our approach. |
| [AXI process improvement](https://www.electronics.org/system/files/technical_resource/E20%2600013.pdf) | Discusses defect escapes, operator review and false calls. | Historical workflow evidence. Do not transfer its experimental rates to a modern line. |
| [CoWoS inspection design guidelines](https://imapsource.org/article/147293-design-guidelines-for-in-line-x-ray-inspection-in-advanced-packaging-technology-a-cowos-case-study/attachment/310255.pdf) | Illustrates how bump pitch, underlying structures and imaging resolution influence visibility. | Design spacing for imaging and a post-assembly acceptance tolerance are different quantities. |
| [UF research priorities](https://faculty.eng.ufl.edu/navid-asadi/research/) | Fine-pitch interconnects, imaging from incomplete measurements and metrology are relevant to the group. | Alignment does not imply sponsorship or endorsement. |
| [FICS](https://physicaldb.ece.ufl.edu/index.php/pcb-x-ray-raw-data-collection/) and [SegPCBX](https://physicaldb.ece.ufl.edu/index.php/segpcbx-dataset/) | Raw and reconstructed PCB imagery or component annotations. | Neither source establishes independent bridge truth for this project. |
| [Simulated defect injection precedent](https://doi.org/10.1007/s10921-025-01262-1) | Motivates a possible intermediate realism study. | Injected defects must be labeled synthetic. Prefer consistent acquisition simulation over drawing a bridge on a reconstruction. |

## Choice of application

Minimum clearance is easy to simulate and useful for sensitivity analysis. Its threshold requires a specification we do not have. Void fraction is another credible endpoint but requires a new measurement task and references. A bridge connects two previously separate regions and directly extends our facing-edge model. Sparse acquisition is the operating constraint, review is the decision, and an extra view is an optional intervention. This keeps the primary study focused.

## Closest challenges to novelty

Industrial detection already exists (matrix 4). Opposing-interface resolution and gap gauges already exist (5–7). Learned correction for industrial CT metrology already exists (9). Task degradation despite improved fidelity has precedent (10–11). Physics constraints and boundary supervision are established (12–16). Task intervals, reject options and review based on angular disagreement have precedents (17–22, 24). Adaptive inspection is also established (23).

The candidate contribution is a paired test on controlled open and bridged twins. Separate lost bridges from invented connections and ask whether competing local projection fits rescue the decisions missed by an equally calibrated image-only rule. The mechanism to investigate is which errors originate in digitization, limited-view reconstruction, enhancement or the final classifier.

Targeted follow-up searches covered BGA bridge detection, false calls and verification, spacing and pitch, synthetic bridges and labeled industrial datasets. We did not verify a public bridge-labeled CT dataset or establish uniqueness. Before a priority claim, search IEEE Xplore, SPIE, IMAPS and related citation chains for solder necks, topology preservation, connectivity errors, simulated bridge injection and selective inspection. Record negative and conflicting results. A production stakeholder or product-specific acceptance procedure is needed to justify a deployment workload and operating point.
