param(
    [string]$TargetRoot = "G:\myProject\ASLAM-3\external\official_baselines"
)

$ErrorActionPreference = "Stop"

$repositories = @(
    @{
        Name = "LPFormer"
        Url = "https://github.com/HarryShomer/LPFormer.git"
        Commit = "3ca80aba3bd1ba4903ec5c042608e4a034110c9f"
    },
    @{
        Name = "BUDDY"
        Url = "https://github.com/melifluos/subgraph-sketching.git"
        Commit = "3562d94a07d1166faa0949030824bf75ad9bb2c4"
    },
    @{
        Name = "NBFNet"
        Url = "https://github.com/DeepGraphLearning/NBFNet.git"
        Commit = "eb49ff2770d1629edb04e96c9a6d7fee809097f2"
    }
)

New-Item -ItemType Directory -Force -Path $TargetRoot | Out-Null

foreach ($repository in $repositories) {
    $destination = Join-Path $TargetRoot $repository.Name
    if (Test-Path -LiteralPath $destination) {
        $head = git -C $destination rev-parse HEAD
        $remote = git -C $destination remote get-url origin
        if ($LASTEXITCODE -ne 0) {
            throw "Cannot inspect existing checkout: $destination"
        }
        if ($head -ne $repository.Commit -or $remote -ne $repository.Url) {
            throw "Existing checkout does not match the pinned source: $destination"
        }
        Write-Host "[verified] $($repository.Name) $head"
        continue
    }

    git clone --filter=blob:none --no-checkout $repository.Url $destination
    if ($LASTEXITCODE -ne 0) {
        throw "Clone failed: $($repository.Url)"
    }
    git -C $destination checkout --detach $repository.Commit
    if ($LASTEXITCODE -ne 0) {
        throw "Pinned checkout failed: $($repository.Name)"
    }
    $head = git -C $destination rev-parse HEAD
    if ($head -ne $repository.Commit) {
        throw "Pinned commit verification failed: $($repository.Name)"
    }
    Write-Host "[checked-out] $($repository.Name) $head"
}
