param([switch]$Cpu)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$env:TEMP = Join-Path $PSScriptRoot 'tmp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Path $env:TEMP -Force | Out-Null
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    python -m venv (Join-Path $PSScriptRoot '.venv')
    if ($LASTEXITCODE -ne 0) { throw 'Cannot create Python environment' }
}
$installed = & $python -c 'import importlib.util; print(bool(importlib.util.find_spec("torch")) and bool(importlib.util.find_spec("torchvision")))'
if ($installed -ne 'True') {
    if ($Cpu) {
        & $python -m pip install --no-cache-dir torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
    } else {
        $torchWheel = Join-Path $PSScriptRoot 'tmp\torch-2.7.1+cu128-cp311-cp311-win_amd64.whl'
        if (Test-Path -LiteralPath $torchWheel) {
            $digest = (Get-FileHash -LiteralPath $torchWheel -Algorithm SHA256).Hash.ToLower()
            if ($digest -ne '138c66dcd0ed2f07aafba3ed8b7958e2bed893694990e0b4b55b6b2b4a336aa6') {
                throw 'Cached PyTorch wheel is incomplete or corrupted'
            }
        } else {
            $torchWheel = 'https://download.pytorch.org/whl/cu128/torch-2.7.1%2Bcu128-cp311-cp311-win_amd64.whl'
        }
        & $python -m pip install --no-cache-dir $torchWheel 'https://download.pytorch.org/whl/cu128/torchvision-0.22.1%2Bcu128-cp311-cp311-win_amd64.whl'
    }
    if ($LASTEXITCODE -ne 0) { throw 'Cannot install PyTorch' }
}
& $python -m pip install --no-cache-dir -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Cannot install dependencies' }
& $python -c 'import torch; print("PyTorch:", torch.__version__); print("CUDA:", torch.cuda.is_available())'
