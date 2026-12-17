# Visual prompting on SegPCBX

17 December 2026 · [Text-only baseline](sam3_zero_shot.md) · [PCB9 audit](segpcbx_audit.md)

## Protocol

This is an exploratory within-board study of box exemplars, with frozen pretrained SAM 3 weights. A shot means a positively boxed support instance, not a training image or gradient update. No LoRA, point prompts, query annotations or query-derived boxes enter the model. The earlier text-only query images have already been inspected.

Use the original 192 native query tiles across six depths of PCB9 (267 solder annotations). Support and query rectangles are disjoint at every depth with 192 pixels of separation. Five different solder crops from COCO image 15, 32 × 32 pixels each, form a fixed 48-pixel strip above every 192 × 192 tile. IDs in order are 1889, 1913, 1905, 1916 and 1907. The strip is identical across all four conditions so the encoder input stays fixed. One, three or five positive boxes mark the first K crops and the processor uses its default visual concept. Unboxed crops remain visible. The control uses the text "solder ball" with no boxes. No conclusion about increasing the number of independent labeled boards follows from these shot counts.

Default floating-point inference, one shared vision pass per composite and four decodes. Use the matched strip control for comparisons. The earlier zero-shot run used a different aspect ratio and bfloat16 autocast. Maintain the prior intensity scaling. Reject masks centered in the strip, crop the remainder to query pixels, enforce tile ownership and apply the existing margins. Match one-to-one at mask IoU ≥ 0.50 with the previous polygon rasterizer. Primary confidence cutoff is 0.50 and secondary 0.10, both with mask threshold 0.50. Pooled counts describe labels on correlated layers. Do not interpret this as defect detection or independent board validation.

The support-center check counts marked centers covered by any mask above 0.50 before strip exclusion. This is a prompt sanity check only. Maximum scores include the strip. For unmatched predictions at 0.50, count rounded centers inside annotated via, pad, trace and solder polygons separately. These counts may overlap and cannot establish causes.

## Reproduction

Use the offline configuration from sam3_zero_shot.md. Run .\sam3_gpu.ps1 -Visual then .cpu\Scripts\python.exe -m src.log_run src.sam3_visual_score and repeat the latter command with src.sam3_visual_errors. Tests run through src.log_run tests. The visual GPU pass resumes existing per-tile archives under outputs/localize_v1/visual_v1. Use a fresh directory if changing model, layout or prompts. Comparison checks ordered query tile identity against the classical manifest. Artifacts stay local. The prompt preview shows all five box positions. In all.png rows denote text, one, three and five boxes. Cyan marks label centers, green matched detections and orange unmatched detections.

## Results

All 192 query tiles reproduced the original ordered coordinates and all 267 labels were eligible. At the primary confidence cutoff each prompted center was covered on every composite (192/192, 576/576 and 960/960). This verifies response to the examples, not transfer to the query. GPU peak allocated memory was 3,827 MiB.

| Boxes | Threshold | Predictions | TP | FP | FN | Precision | Recall | F1 | Mean matched IoU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Text | .50 | 0 | 0 | 0 | 267 | undefined | 0 | 0 | undefined |
| 1 | .50 | 384 | 193 | 191 | 74 | .503 | .723 | .593 | .873 |
| 3 | .50 | 125 | 72 | 53 | 195 | .576 | .270 | .367 | .904 |
| 5 | .50 | 46 | 30 | 16 | 237 | .652 | .112 | .192 | .907 |
| Text | .10 | 74 | 16 | 58 | 251 | .216 | .060 | .094 | .916 |
| 1 | .10 | 1380 | 267 | 1113 | 0 | .193 | 1 | .324 | .860 |
| 3 | .10 | 977 | 267 | 710 | 0 | .273 | 1 | .429 | .865 |
| 5 | .10 | 841 | 266 | 575 | 1 | .316 | .996 | .480 | .862 |

At .50, one box gave the highest observed F1 (.593 vs .539 for the original classical detector), with 191 versus 456 unmatched predictions but 74 versus zero missed labels. The matched text control produced no retained masks; the earlier standalone text baseline gave three false positives. Lowering confidence changed the ordering. High matched IoU for five boxes describes the 30 matches only.

At .50 the one-box matches by image were 51/107 (14), 4/4 (15), 0/4 (18), 46/46 (24), 92/106 (33), plus 40 unmatched predictions on the zero-label image 41. Unmatched centers in via and pad polygons numbered 115 and 75 for one box, 37 and 16 for three and 9 and 7 for five. One-box centers also had one trace and one solder overlap. Overlaps can coincide.

Only one nested sequence on a single board was evaluated. Box identity, order and count are confounded. This is a within-image composite prompting experiment, not a conventional K-image transfer benchmark. Next test multiple independently sampled support sets, negative examples of vias and pads, and a separate support-only tuning partition before assessing new query regions. Retain the classical method as a high-recall reference.
