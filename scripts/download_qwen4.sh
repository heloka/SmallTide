#!/usr/bin/env bash
# Resumable Qwen4-35B-A3B-NVFP4 (+ DFlash 2 drafter) download for Linux.
# Linux counterpart of download_qwen4.ps1: same sources, same layout, same env variables.
#
# Usage: scripts/download_qwen4.sh [--out-dir DIR] [--repo HF_REPO] [--skip-dflash2]
#   HF_TOKEN                     optional, for higher Hugging Face rate limits
#   SMALLTIDE_QWEN4_HF_REPO      Hugging Face repo (default: RadixArk/Qwen4-35B-A3B-NVFP4)
#   SMALLTIDE_MODEL_DIR          default output directory (relative to the repository root)
#   SMALLTIDE_DFLASH2_DIR        drafter directory (default: <out-dir>/../Qwen4-35B-A3B-Dflash2)
#   SMALLTIDE_KEEP_COMPRESSION=1 keep btrfs compression on the model directories

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

die() { echo "[Download] error: $*" >&2; exit 1; }
abs_path() { if [[ "$1" == /* ]]; then printf '%s\n' "$1"; else printf '%s\n' "$REPO_ROOT/$1"; fi; }

OUT_DIR=""
HF_REPO="${SMALLTIDE_QWEN4_HF_REPO:-RadixArk/Qwen4-35B-A3B-NVFP4}"
SKIP_DFLASH2=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --out-dir) [[ $# -ge 2 ]] || die "--out-dir needs a value"; OUT_DIR="$2"; shift 2 ;;
        --out-dir=*) OUT_DIR="${1#*=}"; shift ;;
        --repo) [[ $# -ge 2 ]] || die "--repo needs a value"; HF_REPO="$2"; shift 2 ;;
        --repo=*) HF_REPO="${1#*=}"; shift ;;
        --skip-dflash2) SKIP_DFLASH2=1; shift ;;
        -h | --help) sed -n '2,11p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) die "unknown argument: $1" ;;
    esac
done

DEFAULT_LEAF="${HF_REPO##*/}"
if [[ -z "$OUT_DIR" ]]; then
    OUT_DIR="$(abs_path "${SMALLTIDE_MODEL_DIR:-models/$DEFAULT_LEAF}")"
fi

command -v curl >/dev/null 2>&1 || die "curl was not found on PATH (install it with your package manager)."

# SmallTide streams experts and zero-copy PLE with O_DIRECT so they bypass the page cache.
# On btrfs, compressed files are always read through the page cache; disable compression first.
prepare_dir() {
    local dir="$1"
    mkdir -p "$dir"
    [[ "${SMALLTIDE_KEEP_COMPRESSION:-0}" == "1" ]] && return 0
    command -v findmnt >/dev/null 2>&1 || return 0
    [[ "$(findmnt -no FSTYPE -T "$dir" 2>/dev/null)" == "btrfs" ]] || return 0
    if command -v btrfs >/dev/null 2>&1 && btrfs property set "$dir" compression none 2>/dev/null; then
        echo "[Download] btrfs: compression disabled on $dir (new files are stored uncompressed)"
    else
        echo "[Download] warning: $dir is on btrfs and compression could not be disabled;" >&2
        echo "[Download]          run 'btrfs property set \"$dir\" compression none' before downloading." >&2
    fi
}

CURL_ARGS=(-fL -C - --retry 3 --retry-delay 2)

fetch() {
    if [[ -n "${HF_TOKEN:-}" ]]; then
        curl "${CURL_ARGS[@]}" -H @- "$1" -o "$2" <<<"Authorization: Bearer $HF_TOKEN"
    else
        curl "${CURL_ARGS[@]}" "$1" -o "$2"
    fi
}

prepare_dir "$OUT_DIR"

BASE="https://huggingface.co/$HF_REPO/resolve/main"
FILES=(
    config.json
    generation_config.json
    hf_quant_config.json
    model.safetensors.index.json
    preprocessor_config.json
    processor_config.json
    video_preprocessor_config.json
    tokenizer_config.json
    tiktoken.model
    tokenizer-compat/tokenizer.json
    model-00001-of-00011.safetensors
    model-00002-of-00011.safetensors
    model-00003-of-00011.safetensors
    model-00004-of-00011.safetensors
    model-00005-of-00011.safetensors
    model-00006-of-00011.safetensors
    model-00007-of-00011.safetensors
    model-00008-of-00011.safetensors
    model-00009-of-00011.safetensors
    model-00010-of-00011.safetensors
    model-00011-of-00011.safetensors
)

echo "[Download] Target directory: $OUT_DIR"
echo "[Download] Source: https://huggingface.co/$HF_REPO (~46 GB across 11 shards, resumable)"

for f in "${FILES[@]}"; do
    out="$OUT_DIR/$f"
    mkdir -p "$(dirname "$out")"
    echo "[Download] $f -> $out"
    fetch "$BASE/$f" "$out" || die "curl failed for $f (exit $?)"
done

echo "[Download] All Qwen4-35B-A3B-NVFP4 files completed!"

if [[ "$SKIP_DFLASH2" -eq 0 ]]; then
    DFLASH2_REPO="${SMALLTIDE_QWEN4_DFLASH2_REPO:-RadixArk/Qwen4-35B-A3B-Dflash2}"
    if [[ -n "${SMALLTIDE_DFLASH2_DIR:-}" ]]; then
        DFLASH2_DIR="$(abs_path "$SMALLTIDE_DFLASH2_DIR")"
    else
        DFLASH2_DIR="$(dirname "$OUT_DIR")/Qwen4-35B-A3B-Dflash2"
    fi
    prepare_dir "$DFLASH2_DIR"
    DFLASH2_BASE="https://huggingface.co/$DFLASH2_REPO/resolve/main"
    echo
    echo "[Download] DFlash 2 drafter: https://huggingface.co/$DFLASH2_REPO (~790 MB, resumable) -> $DFLASH2_DIR"
    for f in config.json model.safetensors; do
        out="$DFLASH2_DIR/$f"
        echo "[Download] $f -> $out"
        if ! fetch "$DFLASH2_BASE/$f" "$out"; then
            echo "[Download] warning: could not download DFlash 2 ($f); SmallTide will fall back to Qwen4's built-in MTP drafter." >&2
            break
        fi
    done
fi
