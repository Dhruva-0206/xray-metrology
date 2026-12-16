# When does X-ray enhancement change a clearance decision?

Targeted literature review · 16 December 2026 · [25-source matrix](evidence_matrix.md) · [Novelty assessment](research_gap.md) · [Hypotheses](hypotheses.md)

## Conclusion

The strongest defensible contribution to pursue is a controlled study of wrong releases near a clearance threshold. First quantify how many decision changes come from sampling and edge extraction. Then test whether measured projections help identify the remaining mistakes beyond the information in a well-estimated gap. A result showing no incremental value is useful if the comparison is precise enough to rule out an important benefit.

## How the evidence was selected

This is a targeted scoping review, not a systematic review or an exhaustive priority search. I searched indexed publisher pages, university repositories, PubMed Central, NIST, BIPM and arXiv. Query families included BGA solder inspection and adjacent spacing, UF microbump segmentation and laminography, XCT interface structural resolution and gap gauges, sparse-view dimensional metrology and learned reconstruction, task-based CT denoising, uncertainty for inverse-problem functionals, selective prediction and adaptive CT angles.

The matrix retains 23 research works, one guidance document and one dataset record. Inclusion required a direct connection to the object, measurement, reconstruction, decision or acquisition. Duplicate records and general product descriptions were excluded. Evidence ranges from indexed abstracts and excerpts to selected full-text sections. I did not read every full paper or systematically query subscription databases. The records describe particular methods and outcomes, not an exhaustive inventory of what each paper omitted. Check full methods and follow citations from entries 5–9, 17, 18 and 22 before a priority claim. Numbers below refer to the matrix.

## What the field already knows

### 1. The industrial task must be stated precisely

UF studies 1–2 evaluate segmentation across imaging conditions and feature scales. The C4 and microbump setting is especially relevant because the target changes with acquisition. Study 3 already combined oblique CT with learned BGA joint assessment. Study 4 detects real bridges using bounding boxes. These are different outcomes. A segmentation mask can agree over most of a large joint while moving one facing boundary enough to reverse a clearance decision. A bounding box around a bridge cannot validate a subpixel gap.

Our simulator assumes two prelocalized objects and a fixed horizontal axis. Call the task minimum horizontal clearance in a specified 2D region. A physical 3D minimum, electrical short and failed manufacturing inspection each require separate evidence. SegPCBX (25) could test apparent boundaries if access is granted. Its image annotations do not independently establish physical separation.

### 2. A narrow gap is a measurement problem before it is a learning problem

Study 5 addresses the ability to distinguish two facing surfaces. Study 6 evaluates edge determination on a physical gap specimen. Study 7 examines few-view surface estimation with cylindrical references. Together they establish a direct precedent for our measurement question. The distinction worth carrying forward is between resolving two surfaces at all, measuring their separation, and making the right decision about a tolerance. These outcomes can disagree.

Treat merged and missing interfaces as reportable failures. Report error among resolved cases alongside the unresolved fraction. A method can appear more accurate by losing the hardest cases. Quantify pixel phase and local contrast, and vary the number of rows searched because taking the minimum can favor downward noise excursions. Separate grid sampling from surface estimation with exact continuous profiles, rasterized images and reconstructions of each scene.

NIST (8) explains why scale calibration and uncertainty matter for dimensional traceability. The FICS volume has nominal spacing but no independent reference gaps in our archive review. Restrict it to apparent edge shifts and stability across registered regions. Adjacent slices can contain real shape variation. One board remains one assembly.

### 3. Better images and better measurements are different endpoints

Ahmad and colleagues (9) already study learned sparse-view artifact correction for industrial metrology. Studies 10–11 show why detection performance needs direct evaluation alongside image metrics. These medical detection studies motivate the experimental logic, not the magnitude of an effect in solder inspection. A broad claim that enhancement may fail to improve the task would mostly repeat prior work.

The useful comparison is paired. For the same geometry and acquisition, identify whether enhancement changes two boundary positions in a common direction or changes their separation. An edge displacement shared by both surfaces can cancel in the gap. Conversely, a local error in a single row can determine the minimum. This explains why average boundary loss is an imperfect surrogate and suggests tracking both edge coordinates and the row attaining the minimum.

### 4. Physics consistency does not identify the correct gap by itself

Study 12 separates measurement-supported information from reconstruction priors. Studies 13–15 demonstrate several forms of physics-informed or dual-domain reconstruction. Study 16 is an example of explicit boundary supervision. Our four models form a controlled ablation of training penalties. They receive FBP at inference. The projection term does not grant a new observation at decision time.

Distinguish three tests. A training penalty measures fit to supplied observations. A residual on reused angles measures in-sample agreement. Prediction of excluded angles measures generalization to withheld evidence. Even the latter needs a test that it distinguishes plausible passing and failing shapes. A global residual can be dominated by the rest of the scene. Compare it with a local hypothesis test while keeping the surrounding attenuation common or treating it as a nuisance parameter. Perturb the projector and geometry on evaluation data.

### 5. The review policy must beat an inexpensive alternative

Task-level intervals (17), constrained functional bounds (18) and region-aware CT uncertainty (19) offer alternatives to a pixel uncertainty map. Selective prediction (20–21) and measurement decision guidance (24) establish the rationale for a review region. An especially close comparison is the ViewGuard preprint (22). Its angular disagreement score did not improve selective decisions at the tested retention levels. That is evidence against assuming that more angular information automatically helps triage.

Compare a signed, calibrated gap margin with the same rule augmented by projection evidence. Include split-angle disagreement as a separate comparator. Match total review workload and report how many truly failing cases still pass. Account for asymmetric consequences. If the goal is fewer false passes, a policy that fails every part is unacceptable. Guard against that by reporting false fails and correct releases together. Study 23 establishes adaptive industrial CT acquisition as a separate prior-art area. Defer that extension until the passive review question is answered.
