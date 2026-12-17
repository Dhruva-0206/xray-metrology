param([switch]$Probe,[switch]$Visual,[switch]$Negative,[switch]$Strip)
$ErrorActionPreference='Stop'
$root=$PSScriptRoot
$env:TEMP=$env:TMP=Join-Path $root '.cache'
$image='pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime'
$weights=Join-Path $root '.cache\sam3'
$site=Join-Path $root '.cache\sam3-deps'
$dest=Join-Path $root 'outputs\localize_v1'
$expected='6d06f0a5f84e435071fe6603e61d0b4cc7b40e0d39d487cfd4d67d8cc11cc14a'
if ((Get-FileHash -LiteralPath (Join-Path $weights 'model.safetensors')).Hash -ne $expected) { throw 'Checkpoint hash mismatch' }
$argsForModel=@('--sam3')
if ($Probe) { $argsForModel+='--probe' }
$module="src.pcb_localize"
if ($Visual) {
    if ($Probe) { throw "Choose one mode" }
    $module="src.sam3_visual"
    $argsForModel=@()
}
if ($Negative -or $Strip) {
    if ($Probe -or $Visual) {throw "Choose one mode"}
    $module="src.sam3_negative"
    $argsForModel=@()
}
if ($Strip) { $argsForModel=@("--strip") }
docker --context desktop-linux run --rm --network none --gpus all --shm-size 512m `
  --mount "type=bind,source=$root\src,target=/project/src,readonly" `
  --mount "type=bind,source=$root\pcb9.zip,target=/project/pcb9.zip,readonly" `
  --mount "type=bind,source=$weights,target=/project/.cache/sam3,readonly" `
  --mount "type=bind,source=$site,target=/archive,readonly" `
  --mount "type=bind,source=$dest,target=/project/outputs/localize_v1" `
  -e HF_HUB_OFFLINE=1 -e PYTHONPATH=/deps -e OMP_NUM_THREADS=3 -e HF_HUB_DISABLE_PROGRESS_BARS=1 `
  --tmpfs /deps:rw,exec,size=768m --workdir /project $image sh -ec 'tar -xf /archive/sam3-linux.tar -C /deps; exec python -B -u -m "$@"' run $module @argsForModel
if ($LASTEXITCODE) { throw "GPU run failed ($LASTEXITCODE)" }
