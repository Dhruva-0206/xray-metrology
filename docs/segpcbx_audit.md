# SegPCBX / PCB9 suitability audit

17 December 2026. [UF description](https://physicaldb.ece.ufl.edu/index.php/segpcbx-dataset/). One PCB, not an independent board cohort. The 51,750,514,231-byte local archive matches the server length and the transfer log ends in Verified. No redistribution. The audit reads selected members directly, leaving the 51.75 GB archive on D. The ZIP has 4,298 entries with no duplicate paths. No bulk extraction or new full CRC pass.

## Label integrity and scope

All 2,070 COCO annotations have unique IDs and valid image and category references. All six PNGs decode at the declared 1997 × 1902 pixels. Polygons passed format and coordinate bounds checks. No nonpositive areas or out-of-frame boxes. Counts are 833 vias, 422 solder balls, 412 pads, 392 traces, 11 copper planes and zero PGA instances. No bridge label is defined. Do not infer healthy status from unmarked regions.

| Layer | Aligned index | COCO image | Solder labels |
| --- | ---: | ---: | ---: |
| 1 | 1090 | 33 | 132 |
| 1 | 1092 | 14 | 133 |
| 2 | 1100 | 24 | 54 |
| 3 | 1175 | 41 | 0 |
| 4 | 1184 | 18 | 51 |
| 4 | 1186 | 15 | 52 |

Overlay review confirms clustered labels and strong repetition. Mutual nearest box centers within 5 pixels matched 132 positions across 1090/1092 and 51 across 1184/1186. These are candidate correspondences, not proven physical identities. Never count 422 independent joints. Group overlapping XY regions through all depths and keep adjacent images of a site together. Use a spatial guard band at least as large as the largest training crop footprint. Exclude supports and overlapping tiles from query metrics. Check label completeness manually before precision estimates. Report only within-board transfer.

Median solder box width and height are both 21 pixels (10th percentile 19). Preserve native scale in overlapping tiles. At a strict 0.1 pixel threshold 1,832 polygons extend outside a recorded box. Most discrepancies are subpixel. Comparing all four box edges against polygon extents, 97 exceed one pixel (94 traces, two planes, one via). Maximum solder deviation is 0.5 pixel. Preserve original masks, derive enclosing boxes for prompts if needed and log the conversion. No topology or electrical correctness is implied.

## Acquisition

The raw folder has 2,011 continuous numbered TIFFs (1–2011), eight ASO frames and two bright/dark references. The angle log spans 0–360°. PCR uses 1–2010. Exclude the repeated direction 2011 from acquisition budgets. The sampled raw planes are uint16, 2024 rows × 2014 columns. Detector shifts span −5 to +5. Recorded FDD 802.77535, FOD 65.1125, magnification 12.32905, pitch 0.2, reconstructed voxel size 0.01622185 in scanner units. Do not claim traceable dimensions.

All 2,221 aligned indices 0000–2220 are present. Each labeled PNG matches the corresponding TIFF in dimensions and grayscale Pearson correlation above .99996. This supports direct mask use on these aligned planes. PCR volume dimensions 1725 × 2014 × 1682 differ from the aligned export. Raw and aligned filenames also use different identifiers. Before any physical replay, recover volume transforms and detector corrections, then verify against independent landmarks and held-out projections. Never apply the 2D parallel-beam simulator directly to these real rays. If correspondence remains uncertain, restrict use to localization, geometry priors and stability.

Local outputs/segpcbx_audit includes final_layers.csv, final_layers.png (teal outlines), final_flags.csv and deviations.csv. The audit checks file IDs, selected pixels and annotations, not every TIFF pixel or annotation completeness. Run src.audit_segpcbx once on a fresh output directory.
