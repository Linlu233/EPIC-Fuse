param(
    [string]$Device = "cuda:0",
    [int]$Runs = 10,
    [int]$Seed = 2,
    [int]$Epochs = 401,
    [int]$Patience = 20,
    [int]$BatchSize = 1024
)

$ErrorActionPreference = "Stop"
$env:CONDA_NO_PLUGINS = "true"
$env:PYTHONWARNINGS = "ignore"
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"

$projectRoot = "G:\myProject\ASLAM-3"
$resultsDir = Join-Path $projectRoot "results\paper_baselines_amazon_photo_compact"
$cacheDir = Join-Path $projectRoot "results\paper_baseline_cache_amazon_photo_compact"
$logPath = Join-Path $resultsDir "seal_bsal_resumable.log"
$summaryName = "amazon_photo_baselines.json"

New-Item -ItemType Directory -Force -Path $resultsDir | Out-Null
Add-Content -Path $logPath -Value ("[start] " + (Get-Date -Format "yyyy-MM-dd HH:mm:ss"))

foreach ($model in @("seal", "bsal")) {
    Add-Content -Path $logPath -Value ("[model-start] " + $model + " " + (Get-Date -Format "yyyy-MM-dd HH:mm:ss"))
    & conda run -n ASLAM_THC --no-capture-output python (Join-Path $projectRoot "benchmark_paper_baselines.py") `
        --models $model `
        --datasets amazon_photo `
        --runs $Runs `
        --seed $Seed `
        --epochs $Epochs `
        --patience $Patience `
        --device $Device `
        --seal_batch_size $BatchSize `
        --seal_hidden_channels 32 `
        --seal_num_layers 3 `
        --bsal_batch_size $BatchSize `
        --bsal_semantic_dim 32 `
        --knn_k 10 `
        --subgraph_shard_size 4096 `
        --cache_dir $cacheDir `
        --results_dir $resultsDir `
        --summary_name $summaryName 2>&1 | Tee-Object -FilePath $logPath -Append
    if ($LASTEXITCODE -ne 0) {
        Add-Content -Path $logPath -Value ("[model-failed] " + $model + " exit=" + $LASTEXITCODE)
        exit $LASTEXITCODE
    }
    Add-Content -Path $logPath -Value ("[model-complete] " + $model + " " + (Get-Date -Format "yyyy-MM-dd HH:mm:ss"))
}

Add-Content -Path $logPath -Value ("[complete] " + (Get-Date -Format "yyyy-MM-dd HH:mm:ss"))
