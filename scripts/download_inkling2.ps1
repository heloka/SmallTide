[CmdletBinding()]
param(
    [string]$OutDir = "",
    [string]$Repo = "",
    [string]$HfToken = "",
    [switch]$SkipDFlash2
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($HfToken)) {
    if ($env:HF_TOKEN) {
        $HfToken = $env:HF_TOKEN
    } elseif ($env:HUGGING_FACE_HUB_TOKEN) {
        $HfToken = $env:HUGGING_FACE_HUB_TOKEN
    }
}
$HfToken = $HfToken.Trim()

if ([string]::IsNullOrWhiteSpace($Repo)) {
    $Repo = if ($env:SMALLTIDE_HF_REPO) { $env:SMALLTIDE_HF_REPO } else { "raspy135/Inkling-2-Mini-Unbound-noloop" }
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
    "special_tokens_map.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "tokenizer.json",
    "mtp.safetensors",
    "model-00001-of-00001.safetensors"
)

$curlCmd = Get-Command curl.exe -ErrorAction SilentlyContinue
if (-not $curlCmd) {
    throw "curl.exe was not found on PATH (built into Windows 10/11)."
}

$tokenSafe = $HfToken -replace '\\', '\\' -replace '"', '\"'

function Invoke-CurlOne {
    param([string]$Url, [string]$Out, [string]$AuthToken)
    $urlSafe = $Url -replace '"', '\"'
    $outSafe = ($Out -replace '\\', '/') -replace '"', '\"'
    $lines = @(
        "url = `"$urlSafe`"",
        "output = `"$outSafe`"",
        "location",
        "fail",
        "continue-at = -",
        "retry = 3",
        "retry-delay = 2"
    )
    if ($AuthToken -ne "") {
        $lines += "header = `"Authorization: Bearer $AuthToken`""
    }
    ($lines -join "`n") | & $curlCmd.Source -K -
    return $LASTEXITCODE
}

Write-Host "[Download] Target directory: $OutDir"
Write-Host "[Download] Source: https://huggingface.co/$Repo (~20.2 GB total, resumable)"
if ($tokenSafe -ne "") {
    Write-Host "[Download] Auth: using Hugging Face token (higher rate limits & faster downloads)"
} else {
    Write-Host "[Download] Tip: no HF token set — Hugging Face throttles unauthenticated downloads."
    Write-Host "[Download]      Pass -HfToken hf_... (or set `$env:HF_TOKEN) and re-run to resume much faster."
}

foreach ($f in $files) {
    $out = Join-Path $OutDir $f
    Write-Host "[Download] $f -> $out"
    $rc = Invoke-CurlOne -Url "$base/$f" -Out $out -AuthToken $tokenSafe
    if ($rc -ne 0) {
        throw "curl.exe failed for $f with exit code $rc"
    }
}

Write-Host "[Download] All Inkling-2-Mini files completed!"

if (-not $SkipDFlash2) {
    $dflash2Dir = if ($env:SMALLTIDE_DFLASH2_DIR) {
        if ([System.IO.Path]::IsPathRooted($env:SMALLTIDE_DFLASH2_DIR)) { $env:SMALLTIDE_DFLASH2_DIR } else { Join-Path $repoRoot $env:SMALLTIDE_DFLASH2_DIR }
    } else {
        Join-Path (Split-Path -Parent $OutDir) "Inkling-2-Mini-DFlash2"
    }
    New-Item -ItemType Directory -Force -Path $dflash2Dir | Out-Null
    $dflash2Base = "https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/resolve/main"
    Write-Host ""
    Write-Host "[Download] DFlash 2 drafter: https://huggingface.co/incoai/Inkling-2-Mini-DFlash2 (~944 MB, resumable) -> $dflash2Dir"
    foreach ($f in @("config.json", "model.safetensors")) {
        $out = Join-Path $dflash2Dir $f
        Write-Host "[Download] $f -> $out"
        $rc = Invoke-CurlOne -Url "$dflash2Base/$f" -Out $out -AuthToken $tokenSafe
        if ($rc -ne 0) {
            Write-Warning "[Download] Could not download DFlash 2 ($f, exit $rc); SmallTide will fall back to built-in DSpark (mtp.safetensors)."
            break
        }
    }
}
