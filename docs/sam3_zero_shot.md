# SAM 3 zero-shot PCB9 evaluation

17 December 2026. [Initial pilot](active_pilot.md) · [PCB9 audit](segpcbx_audit.md) · [Meta checkpoint](https://huggingface.co/facebook/sam3)

## Reproduction

The project uses the official safetensors checkpoint at revision 3c879f39826c281e95690f02c7821c4de09afae7. Size 3,439,938,512 bytes, SHA-256 6d06f0a5f84e435071fe6603e61d0b4cc7b40e0d39d487cfd4d67d8cc11cc14a. No model, source data, token or generated overlay is included in Git. Use approved HF access and the local CLI login for download. The run itself uses an offline container without the login. The launcher expects the original archive at the project root and writes to outputs/localize_v1. Keep the existing classical baseline. For a new setup, run src.pcb_localize without flags once before SAM 3.

~~~powershell
.cpu\Scripts\python.exe -m src.log_run src.sam3_weights
$dir = (New-Item -ItemType Directory -Force -Path .cache/sam3-deps).FullName
docker --context desktop-linux run --rm --mount "type=bind,source=$dir,target=/out" pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime sh -ec 'python -m pip install --target /tmp/libs --no-cache-dir --only-binary=:all: transformers==5.17.0 scipy==1.17.1 numpy==2.3.5; tar -C /tmp/libs -cf /out/sam3-linux.tar .'
.\sam3_gpu.ps1 -Probe
.\sam3_gpu.ps1
.cpu\Scripts\python.exe -m src.log_run src.sam3_compare
~~~

The GPU launcher verifies the weights, unpacks dependencies in memory and loads the image model under PyTorch 2.8.0+cu128, CUDA bfloat16 autocast on RTX 5050 Laptop. Inputs are 192-pixel tiles with 128-pixel stride and the original fixed intensity window. Text prompt "solder ball", confidence threshold .5, mask threshold .5. No training, exemplars or query annotations supplied to SAM 3. The one-tile probe is excluded from scoring. Empty postprocessor outputs are normalized to zero masks of native spatial size. Nonempty masks must pass the resolution check. Region ownership, margins and one-to-one mask IoU ≥ .50 match the original baseline. Annotation counts are correlated across depths on one board. This measures localization rather than bridge detection.

## Results

The audit verified identical ordered manifests for 336 tiles and identical region-level label counts. The 144 support tiles were evaluated independently, with no learning and no examples provided. The 192 query tiles cover the corresponding query windows of all six layer images.

| Region | Method | Labels | Predictions | TP | FP | FN | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Support | Classical | 75 | 342 | 72 | 270 | 3 | .211 | .960 | .345 |
| Support | SAM 3 | 75 | 0 | 0 | 0 | 75 | undefined | 0 | 0 |
| Query | Classical | 267 | 723 | 267 | 456 | 0 | .369 | 1 | .539 |
| Query | SAM 3 | 267 | 3 | 0 | 3 | 267 | 0 | 0 | 0 |

The three retained predictions were on image 41, which has no solder labels. Matched-mask IoU is undefined for SAM 3. This single text-prompt configuration fails as a direct detector on PCB9. Other prompts, score thresholds, precision settings, visual exemplars and training remain untested. Keep classical localization as a control. Next verify raw score distributions and a positive-control crop on the support region. Fix any subsequent exemplar or threshold selection using support data only. Record the query set as previously inspected.

Local files under outputs/localize_v1 include probe.log, zero_shot.log, sam3/tiles.csv, metrics.csv, comparison.csv and query.png. Cyan and orange circles mark reference and prediction centers, respectively. Raw weights and annotations remain private.
