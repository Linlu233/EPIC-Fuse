param(
    [string]$BasePython = "C:\Users\linlu\miniconda3\envs\ASLAM_THC\python.exe",
    [string]$EnvironmentRoot = "C:\Users\linlu\.codex\envs\nbfnet_official_cpu",
    [switch]$VerifyOnly
)

$ErrorActionPreference = "Stop"
$env:CUDA_VISIBLE_DEVICES = ""
$env:PIP_DISABLE_PIP_VERSION_CHECK = "1"

$python = Join-Path $EnvironmentRoot "Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    if ($VerifyOnly) {
        throw "NBFNet CPU environment does not exist: $EnvironmentRoot"
    }
    if (-not (Test-Path -LiteralPath $BasePython)) {
        throw "Base Python does not exist: $BasePython"
    }
    & $BasePython -m venv --system-site-packages $EnvironmentRoot
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create the NBFNet CPU environment."
    }
}

if (-not $VerifyOnly) {
    & $python -m pip install --no-deps "git+https://github.com/DeepGraphLearning/torchdrug.git@6066fbd82360abb5f270cba1eca560af01b8cc90"
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to install pinned TorchDrug."
    }
    & $python -m pip install "rdkit-pypi==2022.9.5" "fair-esm==2.0.0" "lmdb==1.4.1" "easydict==1.13" "ninja==1.11.1.4"
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to install pinned NBFNet runtime dependencies."
    }
}

& $python -m pip check
if ($LASTEXITCODE -ne 0) {
    throw "The NBFNet CPU environment has broken package requirements."
}
& $python -c "import torch, torch_geometric, torch_scatter, torchdrug, rdkit, lmdb, easydict, ninja, esm; print('torch=' + torch.__version__); print('pyg=' + torch_geometric.__version__); print('torch_scatter=' + torch_scatter.__version__); print('torchdrug=' + torchdrug.__version__); print('rdkit=' + rdkit.__version__); print('lmdb=' + lmdb.__version__); print('ninja=' + ninja.__version__); print('fair_esm=' + esm.__version__)"
if ($LASTEXITCODE -ne 0) {
    throw "The NBFNet CPU environment import check failed."
}
