param([string]$Script = "gpu_check.py")
$ErrorActionPreference = 'Stop'
$env:TEMP=$env:TMP=Join-Path $PSScriptRoot '.cache'
$image='pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime'
docker --context desktop-linux run --rm --network none --gpus all --shm-size 512m `
  --mount "type=bind,source=$PSScriptRoot\src,target=/src,readonly" `
  --mount "type=bind,source=$PSScriptRoot\outputs,target=/outputs" `
  --mount "type=bind,source=$PSScriptRoot\data,target=/data,readonly" `
  --workdir /src $image python -B $Script
if ($LASTEXITCODE) { throw "GPU container failed ($LASTEXITCODE)" }

