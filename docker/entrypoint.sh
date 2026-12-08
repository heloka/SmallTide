#!/usr/bin/env bash
# SmallTide container entrypoint.
#
#   serve [env-file]  (default) First start: create /data/.env, check the GPU, download and pack
#                     the model. Every start: run the OpenAI-compatible server on port 8000.
#   setup             Run the first-start steps again (resumes a partial download).
#   bench ...         Run bench/bench.py against the server in this container.
#   shell             Open a bash shell.
#   anything else     Passed to smalltide-cli (probe, run -p "...", vram-probe, bench-gpu, ...).
#
# Environment:
#   SMALLTIDE_CONFIG      headless (default) or monitor: template for a new /data/.env
#   SMALLTIDE_AUTO_SETUP  1 (default) downloads the model on first start; 0 fails instead
#   HF_TOKEN              optional, for higher Hugging Face rate limits

set -euo pipefail

APP=/opt/smalltide
CLI="$APP/smalltide-cli"
DATA=/data

log() { echo "[smalltide] $*"; }
die() { echo "[smalltide] error: $*" >&2; exit 1; }

cd "$DATA" || die "$DATA is not available; mount a volume there (-v smalltide-data:/data)"

ensure_env() {
    [[ -f .env ]] && return
    local config="${SMALLTIDE_CONFIG:-headless}"
    local engine="${SMALLTIDE_ENGINE:-inkling2}"
    [[ "$config" == headless || "$config" == monitor ]] \
        || die "SMALLTIDE_CONFIG must be headless or monitor (got '$config')"
    local tpl="$APP/.env.${engine}.${config}.example"
    [[ -f "$tpl" ]] || tpl="$APP/.env.inkling2.${config}.example"
    cp "$tpl" .env
    # Inside the container, bind all container interfaces so Docker/Podman host port forwarding
    # (which defaults to 127.0.0.1:8000 on the host) can reach the server.
    sed -i 's/^SMALLTIDE_HOST=127\.0\.0\.1$/SMALLTIDE_HOST=0.0.0.0/' .env
    log "Created $DATA/.env from $(basename "$tpl"); edit it to tune, then restart."
}

configure_wsl_dxg() {
    if [[ ! -e /dev/kfd && -e /dev/dxg ]]; then
        export HSA_ENABLE_DXG_DETECTION="${HSA_ENABLE_DXG_DETECTION:-1}"
        if [[ -d /usr/lib/wsl/lib && ":${LD_LIBRARY_PATH:-}:" != *":/usr/lib/wsl/lib:"* ]]; then
            export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        fi
        log "WSL2 /dev/dxg detected (no /dev/kfd); using HSA_ENABLE_DXG_DETECTION=$HSA_ENABLE_DXG_DETECTION"
    fi
}

check_devices() {
    if [[ -e /dev/kfd && -d /dev/dri ]]; then
        return 0
    fi
    if [[ -e /dev/dxg ]]; then
        configure_wsl_dxg
        return 0
    fi
    [[ -e /dev/kfd ]] || die "/dev/kfd (and WSL2 /dev/dxg) is missing: start with --device /dev/kfd --device /dev/dri (Linux) or --device /dev/dxg (WSL2)"
    [[ -d /dev/dri ]] || die "/dev/dri is missing: start the container with --device /dev/kfd --device /dev/dri"
}

# setting <key> [env-file]: the value smalltide-cli will use. A real environment variable wins,
# else the first non-empty `KEY=value` in the env file (default .env), like settings::load_dotenv.
setting() {
    local key="$1" file="${2:-.env}"
    if [[ -n "${!key:-}" ]]; then printf '%s\n' "${!key}"; return; fi
    [[ -f "$file" ]] || return 0
    sed -n "s/^[[:space:]]*\(export[[:space:]]\+\)\{0,1\}$key[[:space:]]*=[[:space:]]*//p" "$file" \
        | sed 's/[[:space:]]\+#.*$//; s/^["'\'']//; s/["'\'']$//' | grep -m 1 . || true
}

# Absolute model directory.
model_dir() {
    local dir
    dir="$(setting SMALLTIDE_MODEL_DIR)"
    dir="${dir:-models/Inkling-2-Mini-Unbound-noloop}"
    if [[ "$dir" == /* ]]; then printf '%s\n' "$dir"; else printf '%s\n' "$DATA/$dir"; fi
}

setup() {
    check_devices
    log "1/3 Probing the GPU..."
    "$CLI" probe || die "GPU probe failed (see above). SmallTide needs an AMD RDNA 4 GPU and the amdgpu driver on the host."

    local dir
    dir="$(model_dir)"
    log "2/3 Downloading Inkling-2-Mini (~21 GB) into $dir ..."
    "$APP/scripts/download_inkling2.sh" --out-dir "$dir" || die "Download failed; restart the container to resume."

    if [[ -f "$dir/experts.stide" ]]; then
        log "3/3 Packed expert store already exists: $dir/experts.stide"
    else
        log "3/3 Packing routed experts into $dir/experts.stide ..."
        "$CLI" pack "$dir/model-00001-of-00001.safetensors" "$dir/experts.stide" || die "Packing experts.stide failed"
    fi
}

command="${1:-serve}"
[[ $# -gt 0 ]] && shift
if [[ "$command" == "serve" ]] && { [[ "${BENCH_MODE:-0}" == "1" ]] || [[ -n "${SALAD_MACHINE_ID:-}" && "${BENCH_MODE:-1}" != "0" ]]; }; then
    command="cloud-bench"
fi

case "$command" in
    cloud-bench)
        configure_wsl_dxg
        export SMALLTIDE_APP_DIR="$APP"
        export BENCH_DATA_DIR="${BENCH_DATA_DIR:-$DATA}"
        export BENCH_KEEP_ALIVE="${BENCH_KEEP_ALIVE:-1}"
        exec "$APP/bench/cloud_bench.sh" "$@"
        ;;
    serve)
        ensure_env
        if [[ ! -f "$(model_dir)/experts.stide" ]]; then
            [[ "${SMALLTIDE_AUTO_SETUP:-1}" == 1 ]] \
                || die "No model in $(model_dir) and SMALLTIDE_AUTO_SETUP=0; run the 'setup' command first."
            setup
        fi
        check_devices
        [[ $# -gt 0 ]] || set -- .env
        # 0.0.0.0 is IPv4 only, but rootless Podman forwards a host connection to ::1 (where
        # `localhost` often resolves) into the container over IPv6, which then gets reset.
        # [::] also accepts IPv4 on Linux, so it keeps the meaning "all interfaces".
        host="$(setting SMALLTIDE_HOST "$1")"
        # (/proc files report size 0, so read them rather than test with -s)
        if [[ "${host:-0.0.0.0}" == 0.0.0.0 ]] && grep -q . /proc/net/if_inet6 2>/dev/null \
              && [[ "$(cat /proc/sys/net/ipv6/bindv6only 2>/dev/null)" == 0 ]]; then
            export SMALLTIDE_HOST='[::]'
        fi
        log "Starting the server: http://<host>:8000/v1 (expert map at /expert-map)"
        exec "$CLI" serve "$@"
        ;;
    setup)
        ensure_env
        setup
        ;;
    bench)
        exec python3 "$APP/bench/bench.py" "$@"
        ;;
    shell | bash | sh)
        exec bash "$@"
        ;;
    *)
        ensure_env
        exec "$CLI" "$command" "$@"
        ;;
esac
