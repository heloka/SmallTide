[CmdletBinding()]
param(
    [string]$OutDir = "",
    [string]$Repo = "",
    [switch]$SkipDFlash2
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($Repo)) {
    $Repo = if ($env:SMALLTIDE_QWEN4_HF_REPO) { $env:SMALLTIDE_QWEN4_HF_REPO } else { "RadixArk/Qwen4-35B-A3B-NVFP4" }
}
$defaultLeaf = ($Repo -split "/")[-1]

$repoRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($OutDir)) {
    if ($env:SMALLTIDE_MODEL_DIR) {
        $OutDir = $env:SMALLTIDE_MODEL_DIR
        if (-not [System.IO.Path]::IsPathRooted($OutDir)) {
            $OutDir = Join-Path $repoRoot $OutDir
        }
    } else {
        $OutDir = Join-Path $repoRoot "models\$defaultLeaf"
    }
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$base = "https://huggingface.co/$Repo/resolve/main"
$files = @(
    "config.json",
    "generation_config.json",
    "hf_quant_config.json",
    "model.safetensors.index.json",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
    "tokenizer_config.json",
    "tiktoken.model",
    "tokenizer-compat/tokenizer.json",
    "model-00001-of-00011.safetensors",
    "model-00002-of-00011.safetensors",
    "model-00003-of-00011.safetensors",
    "model-00004-of-00011.safetensors",
    "model-00005-of-00011.safetensors",
    "model-00006-of-00011.safetensors",
    "model-00007-of-00011.safetensors",
    "model-00008-of-00011.safetensors",
    "model-00009-of-00011.safetensors",
    "model-00010-of-00011.safetensors",
    "model-00011-of-00011.safetensors"
)

$curlCmd = Get-Command curl.exe -ErrorAction SilentlyContinue
if (-not $curlCmd) {
    throw "curl.exe was not found on PATH (built into Windows 10/11)."
}

$headers = @()
if ($env:HF_TOKEN) {
    $headers = @("-H", "Authorization: Bearer $($env:HF_TOKEN)")
}

Write-Host "[Download] Target directory: $OutDir"
Write-Host "[Download] Source: https://huggingface.co/$Repo (~46 GB across 11 shards, resumable)"

foreach ($f in $files) {
    $out = Join-Path $OutDir ($f -replace "/", "\")
    $outParent = Split-Path -Parent $out
    if ($outParent) { New-Item -ItemType Directory -Force -Path $outParent | Out-Null }
    Write-Host "[Download] $f -> $out"
    & $curlCmd.Source -fL -C - --retry 3 --retry-delay 2 @headers "$base/$f" -o $out
    if ($LASTEXITCODE -ne 0) {
        throw "curl.exe failed for $f with exit code $LASTEXITCODE"
    }
}

Write-Host "[Download] All Qwen4-35B-A3B-NVFP4 files completed!"

if (-not $SkipDFlash2) {
    $dflash2Repo = if ($env:SMALLTIDE_QWEN4_DFLASH2_REPO) { $env:SMALLTIDE_QWEN4_DFLASH2_REPO } else { "RadixArk/Qwen4-35B-A3B-Dflash2" }
    $dflash2Dir = if ($env:SMALLTIDE_DFLASH2_DIR) {
        if ([System.IO.Path]::IsPathRooted($env:SMALLTIDE_DFLASH2_DIR)) { $env:SMALLTIDE_DFLASH2_DIR } else { Join-Path $repoRoot $env:SMALLTIDE_DFLASH2_DIR }
    } else {
        Join-Path (Split-Path -Parent $OutDir) "Qwen4-35B-A3B-Dflash2"
    }
    New-Item -ItemType Directory -Force -Path $dflash2Dir | Out-Null
    $dflash2Base = "https://huggingface.co/$dflash2Repo/resolve/main"
    Write-Host ""
    Write-Host "[Download] DFlash 2 drafter: https://huggingface.co/$dflash2Repo (~790 MB, resumable) -> $dflash2Dir"
    foreach ($f in @("config.json", "model.safetensors")) {
        $out = Join-Path $dflash2Dir $f
        Write-Host "[Download] $f -> $out"
        & $curlCmd.Source -fL -C - --retry 3 --retry-delay 2 @headers "$dflash2Base/$f" -o $out
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "[Download] Could not download DFlash 2 ($f, exit $LASTEXITCODE); SmallTide will fall back to Qwen4's built-in MTP drafter."
            break
        }
    }
}
