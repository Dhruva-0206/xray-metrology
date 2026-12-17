# Final novelty reassessment

17 December 2026 · [Referee report](final_referee_review.md) · [Earlier matrix](evidence_matrix.md) · [Active inspection review](active_prior_art.md)

## Scope and verdict

The defensible contribution is a controlled empirical comparison of decision errors and acquisition cost in a narrow solder-bridge simulator. Methodological novelty is low. The specific experimental comparison has plausible incremental value. Neither a priority claim nor a production claim is justified.

This targeted update searched web-indexed journal, proceedings, PubMed and institutional records. Search families combined industrial CT with task-adaptive angles, stopping, dose allocation and defect detectability, BGA with solder bridges and sparse views, X-ray inspection with projection-domain detection and probability of detection, and SAM 3 with C4, microbumps and laminography. We checked overlapping records from the earlier review and added cost and detection precedents. Evidence includes publisher abstracts and public descriptions. This is a narrative assessment, without systematic database coverage, independent screening, patent clearance or replication of competing methods.

## What prior work already establishes

|Question|Closest evidence and scope|Implication for this project|
|---|---|---|
|Can an industrial CT acquisition strategy respond to suspected defects?|[Task-Adaptive Angle Selection for Computed Tomography-Based Defect Detection](https://pubmed.ncbi.nlm.nih.gov/39330428/) studies defect-directed sparse-angle acquisition.|This is the most important comparison for the original question. Our heuristic has no head-to-head advantage over that method.|
|Can CT learn when to stop?|[Wang and colleagues, 2025](https://www.aimsciences.org/article/doi/10.3934/ammc.2025010) integrate stopping into sequential CT design and evaluate reconstruction utility with acquisition costs.|Confidence stopping alone cannot anchor an originality claim. Our outcome is binary inspection loss.|
|Can angles and exposure be allocated jointly?|[Angle and dose allocation, 2026](https://www.tandfonline.com/doi/full/10.1080/27690911.2026.2705107) addresses both choices and includes a detectability component.|Our per-view flux is fixed within comparisons. We have no equal-total-photon validation or dose optimizer.|
|Is BGA bridge detection from real X-rays new?|[Zhou, 2026](https://link.springer.com/article/10.1007/s00170-026-17943-8) reports a staged inspection framework using production BGA imagery.|This work sets a higher bar for physical evidence. Its object detection task differs from our known-pair decision. Numerical rankings would be misleading.|
|Is SAM 3 on interconnect X-rays new?|[ISTFA, 2026](https://dl.asminternational.org/istfa/proceedings/ISTFA2026/85458/18/35927) evaluates inference-time few-shot SAM 3 on C4 and microbumps under varying acquisitions.|Our [SAM 3 study](sam3_negative_results.md) concerns a different board, prompts and downstream gap errors. It cannot claim the first use of SAM 3 or a direct replication.|
|Is resolving a narrow CT gap a new question?|[Interface structural resolution study, 2023](https://jsss.copernicus.org/articles/12/1/2023/) examines simulated XCT resolution of interfaces.|A useful distinction is how geometric resolution errors alter subsequent decisions. We lack traceable dimensional ground truth on real boards.|
|Is simulation-based detection analysis novel?|[Probability of detection in simulated X-ray inspection](https://www.tandfonline.com/doi/full/10.1080/10589759.2022.2071892) adapts probability-of-detection analysis to simulated X-ray inspection.|Five thickness strata are descriptive. They do not establish a certified detection limit or a minimum detectable defect size.|
|Does weighting inspection errors establish novelty?|[Bayesian decision analysis of inspection thresholds](https://www.sciencedirect.com/science/article/abs/pii/S0963869526000459) links thresholds and inspection decisions in structural reliability.|Domain and cost models differ. Our assumed penalty grid supports sensitivity analysis only.|
|What can the real data establish?|[UF SegPCBX description](https://physicaldb.ece.ufl.edu/index.php/segpcbx-dataset/) describes six annotated component categories on a sample PCB. [Local audit](segpcbx_audit.md) verifies the actual labels.|Component annotations can score localization. Electrical continuity and defect status require separate evidence.|

## Contribution ranking

1. **Most defensible:** a repeatable task-level comparison of matched open and bridged scenes, common noisy views across policies, a frozen comparator, explicit exposure prices and error decomposition under geometry shift. It can support a careful negative or mixed-results paper. The empirical result must remain conditional on this generator.
2. **Potential secondary contribution:** visibility of selection bias in downstream measurements. Wider PCB9 coverage and common-edge comparisons show when a change in apparent error comes from a different measured population. This needs external boards to carry its own paper.
3. **Engineering contribution:** a causal inspection interface and same-machine replay with recorded splits, seeds, checksums and read limits. This strengthens credibility. It does not establish algorithmic novelty.
4. **Insufficient as standalone contributions:** CNN variants, prompt counts, temperature scaling, geometric templates, gradient boosting, angle ranking, the count of experiments or a fixed 15-view choice. No proof or matched external comparison establishes a new optimal rule.

## Questions that remain open

The search did not establish a prior paper with every one of our exact implementation choices. Combining known components does not establish a research gap. The sharper question is whether extra photons, a different threshold or genuinely informative angles explain a change in missed bridges at the same false-alarm burden. Answering that would materially strengthen novelty. It remains unanswered here.

For a paper, cite the original sources next to each claim. Describe the angle controller as a physics-based heuristic, reserve the term adaptive for the secondary arms and identify every PCB9 analysis as within-board evidence. A claim of an Asadi-lab method, partnership, replication or direct performance comparison would be unsupported.
