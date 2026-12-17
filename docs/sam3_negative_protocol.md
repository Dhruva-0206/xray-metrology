# PCB9 negative prompts and exemplar robustness

17 December 2026 · [Previous visual run](sam3_visual.md) · [Dataset audit](segpcbx_audit.md)

## Tuning record before scoring query labels

Frozen official SAM 3 revision and hash from [zero-shot setup](sam3_zero_shot.md). Run offline in Docker with bfloat16 CUDA autocast on RTX 5050. No training. At 192 query tiles and 72 tuning tiles × 18 decodes this yields 4,752 prompt evaluations. Same queries as previous exploratory studies, so this is within-board development. No claims of independent-board accuracy or bridge detection.

The strip contains ten positive candidates from image 15, IDs 1889, 1890, 1891, 1903, 1904, 1905, 1906, 1907, 1909, 1911 and two negative examples, via 2030 and pad 1936. Preset seeds 31801–31803 yield nested sequences:

| Order | First | Second | Third | Fourth | Fifth |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 1907 | 1906 | 1905 | 1890 | 1909 |
| B | 1904 | 1909 | 1905 | 1890 | 1889 |
| C | 1889 | 1909 | 1903 | 1890 | 1907 |

Each condition uses 1, 3 or 5 positive boxes, paired with either no negative labels or two negatives together. Unboxed crops stay visible. The image pixels and cached vision features are identical across these comparisons. Each 30-pixel crop stays within the upper support region. Strip height 72, tile size 192, stride 128, reflected padding within region. Exclude masks centered on the strip, remove strip pixels and retain only owned centers inside the 16-pixel ROI margin. Original display window and one-to-one matching at mask IoU ≥ 0.50. Strip size, examples and precision differ from the earlier single-order experiment, so use controls from this run.

Tuning rectangle [288,672) × [1216,1728) contains 45 eligible annotations (23 and 22 on related depths, four other layers without eligible labels). Prompt crops are above this rectangle. Query rectangle [864,1376) × [640,1664) contains 267 eligible annotations. Neither tuning nor query labels enter the model. The confidence optimizer reads only support predictions and eligible support labels. The six thresholds were locked while query inference ran, before scoring any query labels in this study.

Maximize mean support F1 across three orders for each configuration. Sweep 0.10 through 0.90 by 0.05 with scores strictly above cutoff. Break ties nearest 0.50 then higher. Keep mask threshold 0.50. Fixed-confidence comparisons isolate the effect of labeling negatives. Tuned comparisons change the confidence rule as well.

| Positive boxes | Via + pad | Locked confidence | Mean support F1 |
| ---: | --- | ---: | ---: |
| 1 | No | .65 | .622 |
| 1 | Yes | .45 | .539 |
| 3 | No | .50 | .601 |
| 3 | Yes | .45 | .587 |
| 5 | No | .40 | .581 |
| 5 | Yes | .35 | .569 |

The support-selected configuration is one positive, no negatives, cutoff .65. Report this even if other settings rank higher on the query data. The threshold file SHA-256 is 44b5ba24675513190f0a53e5af1c5a378e3b9257300a931e31980f4f0d1946d5. Three overlapping support orders measure sensitivity only. They cannot quantify population uncertainty. The negatives are fixed, with a low-contrast via. Negative identity, crop placement and their individual effects are not isolated.
