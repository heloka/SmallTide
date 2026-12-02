#!/usr/bin/env bash
# One-line Linux installer for SmallTide (Inkling-2-Mini).
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/raspy135/SmallTide/main/scripts/install.sh | bash
# Options (via `bash -s -- ...` or env vars SMALLTIDE_DIR, SMALLTIDE_NO_SERVE=1, SMALLTIDE_BACKEND):
#   --dir <path>   Install directory (default: ./SmallTide)
#   --no-serve     Stop after setup without launching the server
#   --force        Re-download release binaries and overwrite existing .env
#   --stock        Use stock thinkingmachines/Inkling-2-Mini instead of Unbound-noloop

set -euo pipefail

REPO="raspy135/SmallTide"
DIR="${SMALLTIDE_DIR:-$PWD/SmallTide}"
NO_SERVE="${SMALLTIDE_NO_SERVE:-0}"
FORCE=0
STOCK=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dir)      shift; DIR="${1:?--dir requires a path}" ;;
        --no-serve) NO_SERVE=1 ;;
        --force)    FORCE=1 ;;
        --stock)    STOCK=1 ;;
        -h|--help)
            sed -n '2,10p' "$0"
            exit 0
            ;;
        *) echo "[install] unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

die() { echo "[install] error: $*" >&2; exit 1; }

detect_vendor() {
    local pref="${SMALLTIDE_BACKEND:-auto}"
    case "${pref,,}" in
        cuda|nvidia) echo "cuda"; return ;;
        hip|amd|rocm) echo "hip"; return ;;
    esac
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
        echo "cuda"; return
    fi
    if command -v lspci >/dev/null 2>&1 && lspci | grep -iE 'VGA|3D|Display' | grep -qi 'NVIDIA'; then
        echo "cuda"; return
    fi
    if [[ -e /dev/kfd ]]; then
        echo "hip"; return
    fi
    if command -v lspci >/dev/null 2>&1 && lspci | grep -iE 'VGA|3D|Display' | grep -qiE 'AMD|ATI|Radeon'; then
        echo "hip"; return
    fi
    die "No supported NVIDIA CUDA or AMD Radeon RDNA 4 GPU detected. Set SMALLTIDE_BACKEND=cuda or hip to override."
}

VENDOR="$(detect_vendor)"
echo "[install] Detected GPU backend: $VENDOR"
echo "[install] Install directory   : $DIR"

if [[ ! -x "$DIR/smalltide-cli" || ! -x "$DIR/smalltide.sh" || "$FORCE" -eq 1 ]]; then
    echo "[install] Checking latest release at github.com/$REPO ..."
    RELEASE_JSON="$(curl -fsSL -H 'User-Agent: SmallTide-Installer' "https://api.github.com/repos/$REPO/releases/latest" || true)"
    ASSET_URL=""
    if [[ -n "$RELEASE_JSON" ]]; then
        if [[ "$VENDOR" == "cuda" ]]; then
            ASSET_URL="$(printf '%s\n' "$RELEASE_JSON" | grep -oE 'https://[^"]+linux[^"]*cuda[^"]*\.tar\.gz' | head -n1 || true)"
        else
            ASSET_URL="$(printf '%s\n' "$RELEASE_JSON" | grep -oE 'https://[^"]+linux[^"]*(gfx1201|hip|rocm)[^"]*\.tar\.gz' | head -n1 || true)"
            [[ -n "$ASSET_URL" ]] || ASSET_URL="$(printf '%s\n' "$RELEASE_JSON" | grep -oE 'https://[^"]+linux[^"]*\.tar\.gz' | grep -vi cuda | head -n1 || true)"
        fi
    fi

    if [[ -n "$ASSET_URL" ]]; then
        TMP_DIR="$(mktemp -d)"
        trap 'rm -rf "$TMP_DIR"' EXIT
        echo "[install] Downloading $ASSET_URL ..."
        curl -fL --retry 3 --retry-delay 2 "$ASSET_URL" -o "$TMP_DIR/smalltide.tar.gz"
        mkdir -p "$TMP_DIR/out" "$DIR"
        tar -xzf "$TMP_DIR/smalltide.tar.gz" -C "$TMP_DIR/out"
        SUBDIRS=("$TMP_DIR/out"/*)
        if [[ "${#SUBDIRS[@]}" -eq 1 && -d "${SUBDIRS[0]}" ]]; then
            cp -a "${SUBDIRS[0]}/." "$DIR/"
        else
            cp -a "$TMP_DIR/out/." "$DIR/"
        fi
        chmod +x "$DIR/smalltide.sh" "$DIR/smalltide-cli" 2>/dev/null || true
    else
        echo "[install] No pre-built Linux $VENDOR tarball in latest release; falling back to source clone..."
        if [[ ! -d "$DIR/.git" ]]; then
            command -v git >/dev/null 2>&1 || die "git is required for source fallback"
            git clone "https://github.com/$REPO.git" "$DIR"
        fi
        chmod +x "$DIR/smalltide.sh"
        "$DIR/smalltide.sh" build
    fi
else
    echo "[install] Existing SmallTide installation found in $DIR (pass --force to update)"
fi

SETUP_ARGS=(setup)
[[ "$NO_SERVE" -eq 0 ]] && SETUP_ARGS+=(--serve)
[[ "$FORCE" -eq 1 ]] && SETUP_ARGS+=(--force)
[[ "$STOCK" -eq 1 ]] && SETUP_ARGS+=(--stock)

echo "[install] Running SmallTide auto-setup..."
exec "$DIR/smalltide.sh" "${SETUP_ARGS[@]}"
