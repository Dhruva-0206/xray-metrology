# PCB9 negative prompts, exemplar sensitivity and confidence transfer

17 December 2026 · [Support protocol](sam3_negative_protocol.md) committed as 9b11b15 before query scoring · [Earlier visual study](sam3_visual.md)

## Decision

Keep the fixed one-positive-box run as a descriptive reference. Do not adopt the tested negative pair or the support-optimized cutoff as a general improvement. The preselected one-box positive-only setting scored .622 on tuning at .65, but only .495 on query. The original .50 reference for that configuration averaged .642 on query. The same model, support strip, masks and boxes were used at both thresholds. The 45 tuning annotations are concentrated in two correlated depths. That small sample and spatial differences limit transfer. No fresh board or electrical verdict was measured.

## Query metrics

Arithmetic means across three overlapping orders, each evaluated on the same 267 annotations across six depths. Range is minimum to maximum across orders, not a confidence interval. Precision, recall and F1 are separately averaged. Negative means one via and one pad together.

| Boxes | Negative | Fixed .50 P / R | Fixed F1 (range) | Locked cutoff | Locked P / R | Locked F1 (range) |
| ---: | --- | --- | --- | ---: | --- | --- |
| 1 | No | .484 / .958 | .642 (.641–.645) | .65 | .592 / .437 | .495 (.370–.577) |
| 1 | Yes | .480 / .337 | .380 (.217–.466) | .45 | .436 / .503 | .451 (.265–.556) |
| 3 | No | .557 / .581 | .568 (.554–.591) | .50 | .557 / .581 | .568 (.554–.591) |
| 3 | Yes | .580 / .401 | .472 (.444–.499) | .45 | .535 / .559 | .546 (.534–.569) |
| 5 | No | .629 / .341 | .442 (.427–.453) | .40 | .502 / .617 | .553 (.545–.560) |
| 5 | Yes | .660 / .208 | .316 (.287–.363) | .35 | .479 / .624 | .542 (.531–.558) |

## Matched changes

Negative minus positive-only F1 by order A / B / C. The fixed comparison isolates the added box labels. The tuned comparison also changes confidence.

| Boxes | Fixed | Tuned |
| ---: | --- | --- |
| 1 | −.184 / −.176 / −.429 | −.044 / +.019 / −.105 |
| 3 | −.081 / −.092 / −.116 | −.019 / −.022 / −.026 |
| 5 | −.090 / −.158 / −.131 | −.002 / −.022 / −.009 |

At .50, mean unmatched one-box predictions dropped from 273.3 to 95.3. Unmatched centers on vias dropped from 163.0 to 58.3 and on pads from 108.7 to 36.0. These counts can overlap. Mean true matches also fell from 255.7 to 90.0. The result is broad suppression with little precision gain for one box. At five boxes tuning raised recall for both prompt types. Additional examples do not guarantee higher F1. The fixed one-box control was stable for these three orders only. No conclusion about other negative identities or shot counts on unseen boards is justified.

## Reproduction and checks

Use the pinned offline environment in sam3_zero_shot.md. From the project root run .\\sam3_gpu.ps1 -Negative. It caches per-tile outputs in outputs/localize_v1/negative_v1. Do not mix caches across protocol changes. Run .cpu\\Scripts\\python.exe -m src.log_run src.sam3_negative_score --tune once after the 72 tuning tiles finish. After all 192 query tiles complete, verify the threshold hash in the protocol, run the same module without --tune, then src.sam3_negative_report under src.log_run. The GPU log is outputs/localize_v1/negative.log. Peak allocated GPU memory was about 5,250 MiB.

Local files include library.png, thresholds.json, tune_layers.csv, tune_orders.csv, query_layers.csv, query_orders.csv, summary.csv, deltas.csv and robustness.png. The scorer verifies the original ordered query manifest. The report recomputes the lock from all 306 tuning summaries and verifies 36 query rows. No images, cached tensors, account information or model weights enter Git. Next isolate via-only and pad-only effects with varied exemplars on development regions and seek a separate board for confirmation. Do not select a new threshold using these query outcomes.
