#!/usr/bin/env bash
# One-shot cloud GPU benchmark runner for SmallTide (SaladCloud / Vast.ai / RunPod / any Linux GPU host).
#
# What it does:
#   1. Prints GPU / PCIe / RAM / disk fingerprint + `smalltide-cli probe`.
#   2. Auto-generates `.env` via `auto-profile` (with any SMALLTIDE_* env overrides preserved).
#   3. Downloads Qwen4-35B-A3B-NVFP4 + DFlash 2 (or Inkling-2-Mini) if not already present.
#   4. Starts `smalltide-cli serve`, logs real VRAM usage + Tier-0/Tier-1/Tier-2 residency.
#   5. Runs `bench/bench.py` across BENCH_WORKLOADS and prints a ready-to-paste README Markdown row.
#   6. If BENCH_KEEP_ALIVE=1 (default in Docker / SaladCloud), serves the results on HTTP :8000 so
#      SaladCloud does not restart-loop the container when benchmarking finishes.
#
# Key env knobs (all optional):
#   BENCH_ENGINE        qwen4 (default) | inkling2
#   BENCH_WORKLOADS     "prose code edit thinking random angry-birds mario"
#   BENCH_RUNS          override runs per workload (default: bench.py defaults: 3 / 1 for games)
#   BENCH_KEEP_ALIVE    1 = hold HTTP status server after finish (default: 0 standalone, 1 in Docker)
#   BENCH_PORT          port for post-bench status server (default: 8000)
#   BENCH_DATA_DIR      where models + results live (default: /data if writable, else $PWD)
#   HF_TOKEN            optional Hugging Face token for faster downloads
#   SMALLTIDE_*         any SmallTide override (e.g. SMALLTIDE_MAX_SEQ, SMALLTIDE_RESCUE_MODE)

set -euo pipefail

APP_DIR="${SMALLTIDE_APP_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
if [[ -n "${BENCH_DATA_DIR:-}" ]]; then
    DATA_DIR="$BENCH_DATA_DIR"
elif [[ -d /data && -w /data ]]; then
    DATA_DIR="/data"
else
    DATA_DIR="$APP_DIR"
fi

ENGINE="${BENCH_ENGINE:-qwen4}"
WORKLOADS="${BENCH_WORKLOADS:-prose code edit thinking random angry-birds mario}"
KEEP_ALIVE="${BENCH_KEEP_ALIVE:-0}"
STATUS_PORT="${BENCH_PORT:-8000}"
OUT_DIR="$DATA_DIR/results"
LOG_FILE="$OUT_DIR/server.log"
REPORT_TXT="$OUT_DIR/report.txt"
REPORT_JSON="$OUT_DIR/report.json"

mkdir -p "$OUT_DIR" "$DATA_DIR/models"

# Find smalltide-cli
if [[ -x "$APP_DIR/smalltide-cli" ]]; then
    EXE="$APP_DIR/smalltide-cli"
elif [[ -x "$APP_DIR/target/release/smalltide-cli" ]]; then
    EXE="$APP_DIR/target/release/smalltide-cli"
else
    echo "[cloud-bench] ERROR: smalltide-cli not found under $APP_DIR" >&2
    exit 1
fi

# Make profiles/ visible from DATA_DIR so warm-start priors load cleanly on Turn 1.
if [[ -d "$APP_DIR/profiles" && ! -e "$DATA_DIR/profiles" ]]; then
    ln -s "$APP_DIR/profiles" "$DATA_DIR/profiles"
fi

cd "$DATA_DIR"

log() { echo "[cloud-bench $(date -u +%H:%M:%S)] $*"; }

# On WSL2 / SaladCloud AMD nodes, /dev/kfd is absent and ROCm routes via /dev/dxg + /usr/lib/wsl/lib.
if [[ ! -e /dev/kfd && -e /dev/dxg ]]; then
    if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi --query-gpu=name --format=csv,noheader >/dev/null 2>&1; then
        export HSA_ENABLE_DXG_DETECTION="${HSA_ENABLE_DXG_DETECTION:-1}"
        if [[ -d /usr/lib/wsl/lib && ":${LD_LIBRARY_PATH:-}:" != *":/usr/lib/wsl/lib:"* ]]; then
            export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        fi
        log "WSL2 /dev/dxg detected for AMD HIP; enabled HSA_ENABLE_DXG_DETECTION=$HSA_ENABLE_DXG_DETECTION"
    fi
fi

# ---------------------------------------------------------------------------
# 1. Hardware Fingerprint (NVIDIA CUDA or AMD ROCm HIP)
# ---------------------------------------------------------------------------
BACKEND_LABEL="CUDA"
GPU_NAME="unknown"
GPU_VRAM_MIB="0"
GPU_DRIVER="unknown"
PCIE_INFO="unknown"
read_vram_used_mib() {
    if command -v nvidia-smi >/dev/null 2>&1; then
        local v
        v="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n1 | xargs || true)"
        if [[ "$v" =~ ^[0-9]+$ ]]; then
            echo "$v"
        else
            # WSL2 (SaladCloud Windows nodes) often reports "[N/A]" for memory.used.
            echo 0
        fi
        return
    fi
    local f
    for f in /sys/class/drm/card*/device/mem_info_vram_used; do
        if [[ -r "$f" ]]; then
            awk '{ printf "%d", $1 / 1048576 }' "$f"
            return
        fi
    done
    echo 0
}

serve_status_http() {
    local txt_file="$1"
    local json_file="$2"
    local port="$3"
    local health_state="$4"
    exec python3 - "$txt_file" "$json_file" "$port" "$health_state" <<'PYEOF'
import http.server, json, os, socket, socketserver, sys
txt_path, json_path, port, health_state = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]

class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            body = json.dumps({"status": health_state}).encode("utf-8")
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body); return
        if self.path == "/results.json" and os.path.exists(json_path):
            data = open(json_path, "rb").read()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(data); return
        data = open(txt_path, "rb").read() if os.path.exists(txt_path) else b"(no report yet)\n"
        self.send_response(200); self.send_header("Content-Type", "text/plain; charset=utf-8"); self.end_headers(); self.wfile.write(data)
    def log_message(self, *args): pass

class ReuseTCPServerV6(socketserver.TCPServer):
    address_family = socket.AF_INET6
    allow_reuse_address = True
    def server_bind(self):
        try:
            self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        except OSError:
            pass
        super().server_bind()

class ReuseTCPServerV4(socketserver.TCPServer):
    allow_reuse_address = True

try:
    httpd = ReuseTCPServerV6(("::", port), Handler)
except OSError:
    httpd = ReuseTCPServerV4(("0.0.0.0", port), Handler)

with httpd:
    httpd.serve_forever()
PYEOF
}

PROBE_RC=0
PROBE_OUT="$("$EXE" probe 2>&1)" || PROBE_RC=$?

if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name --format=csv,noheader >/dev/null 2>&1; then
    BACKEND_LABEL="CUDA"
    GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | xargs)"
    GPU_VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | xargs || true)"
    [[ "$GPU_VRAM_MIB" =~ ^[0-9]+$ ]] || GPU_VRAM_MIB="0"
    GPU_DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n1 | xargs || echo unknown)"
    PCIE_GEN="$(nvidia-smi --query-gpu=pcie.link.gen.current --format=csv,noheader 2>/dev/null | head -n1 | xargs || true)"
    PCIE_W="$(nvidia-smi --query-gpu=pcie.link.width.current --format=csv,noheader 2>/dev/null | head -n1 | xargs || true)"
    if [[ "$PCIE_GEN" =~ ^[0-9]+$ && "$PCIE_W" =~ ^[0-9]+$ ]]; then
        PCIE_INFO="PCIe Gen${PCIE_GEN} x${PCIE_W}"
    else
        PCIE_INFO="WSL2/virtualized PCIe"
    fi
else
    BACKEND_LABEL="HIP"
    GPU_NAME="$(printf '%s\n' "$PROBE_OUT" | sed -n 's/^Device\[0\][[:space:]]*:[[:space:]]*//p' | head -n1 | xargs || true)"
    [[ -n "$GPU_NAME" ]] || GPU_NAME="AMD Radeon"
    GPU_DRIVER="$(printf '%s\n' "$PROBE_OUT" | sed -n 's/^HIP Runtime[[:space:]]*:[[:space:]]*//p' | head -n1 | xargs || true)"
    [[ -n "$GPU_DRIVER" ]] || GPU_DRIVER="ROCm"
    for f in /sys/class/drm/card*/device/mem_info_vram_total; do
        if [[ -r "$f" ]]; then
            GPU_VRAM_MIB="$(awk '{ printf "%d", $1 / 1048576 }' "$f")"
            break
        fi
    done
    PCIE_INFO="$(printf '%s\n' "$PROBE_OUT" | sed -n 's/^Device arch[[:space:]]*:[[:space:]]*//p' | head -n1 | xargs || true)"
    [[ -n "$PCIE_INFO" ]] || PCIE_INFO="ROCm HIP"
fi
RAM_TOTAL_GB="$(awk '/MemTotal:/ { printf "%.1f", $2 / 1048576 }' /proc/meminfo 2>/dev/null || echo "?")"
RAM_AVAIL_GB="$(awk '/MemAvailable:/ { printf "%.1f", $2 / 1048576 }' /proc/meminfo 2>/dev/null || echo "?")"

DEV_INFO="$(ls -ld /dev/kfd /dev/dri /dev/dxg /usr/lib/wsl/lib 2>&1 || true)"
WSL_LIBS=""
if [[ -d /usr/lib/wsl/lib ]]; then
    WSL_LIBS="$(ls /usr/lib/wsl/lib 2>/dev/null | tr '\n' ' ' || true)"
fi

PREFLIGHT_REPORT="$(cat <<EOF
================================================================================
SMALLTIDE PRE-FLIGHT DRIVER & KERNEL CHECK (before model download)
================================================================================
Kernel      : $(uname -srm)
Engine      : $ENGINE ($BACKEND_LABEL)
GPU         : $GPU_NAME (${GPU_VRAM_MIB} MiB, driver ${GPU_DRIVER}, ${PCIE_INFO})
RAM         : ${RAM_AVAIL_GB} GiB avail / ${RAM_TOTAL_GB} GiB total
Disk        : $(df -h "$DATA_DIR" | awk 'NR==2 { print $4 " free / " $2 " total (" $1 ")" }')
Env         : HSA_ENABLE_DXG_DETECTION=${HSA_ENABLE_DXG_DETECTION:-<unset>} LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-<unset>}
Devices     :
$DEV_INFO
WSL libs    : ${WSL_LIBS:-<none>}

--- smalltide-cli probe (exit=$PROBE_RC) ---
$PROBE_OUT
--------------------------------------------
DRIVER / KERNEL MATCH : $( [[ "$PROBE_RC" -eq 0 ]] && echo "OK (proceeding to auto-profile & model download)" || echo "FAILED (aborting BEFORE model download!)" )
================================================================================
EOF
)"
printf '%s\n' "$PREFLIGHT_REPORT"
printf '%s\n' "$PREFLIGHT_REPORT" > "$REPORT_TXT"

if [[ "$PROBE_RC" -ne 0 ]]; then
    python3 - "$REPORT_JSON" "$PROBE_RC" "$BACKEND_LABEL" "$GPU_NAME" "$GPU_DRIVER" "$PROBE_OUT" <<'PYEOF'
import json, sys
p, rc, backend, gpu, drv, out = sys.argv[1:7]
with open(p, "w", encoding="utf-8") as f:
    json.dump({"status": "probe_failed", "probe_exit_code": int(rc), "backend": backend, "gpu": gpu, "driver": drv, "probe_output": out}, f, indent=2)
PYEOF
    log "Driver/kernel probe failed (exit=$PROBE_RC) — skipping 46.9 GB model download."
    if [[ "$KEEP_ALIVE" == "1" ]]; then
        log "Serving pre-flight diagnostic report on :$STATUS_PORT (open Gateway URL or check logs, then stop container)."
        serve_status_http "$REPORT_TXT" "$REPORT_JSON" "$STATUS_PORT" "probe_failed"
    fi
    exit "$PROBE_RC"
fi

# ---------------------------------------------------------------------------
# 2. Generate .env via auto-profile (preserving any SMALLTIDE_* overrides)
# ---------------------------------------------------------------------------
ENV_FILE="$DATA_DIR/.env.bench"
if [[ "$ENGINE" == "qwen4" ]]; then
    "$EXE" auto-profile --qwen4 --force --out "$ENV_FILE"
else
    "$EXE" auto-profile --force --out "$ENV_FILE"
fi

# Ensure server binds local on port 8000 for bench.py and uses DATA_DIR/models/...
{
    echo ""
    echo "# cloud_bench overrides"
    echo "SMALLTIDE_HOST=127.0.0.1"
    echo "SMALLTIDE_PORT=8000"
    while IFS='=' read -r k v; do
        case "$k" in
            SMALLTIDE_APP_DIR) ;;
            SMALLTIDE_*) echo "$k=$v" ;;
        esac
    done < <(env | sort)
} >> "$ENV_FILE"

echo "--- Active $ENV_FILE ---"
grep -v '^#' "$ENV_FILE" | sed '/^$/d'
echo "------------------------"

# ---------------------------------------------------------------------------
# 3. Download weights (resumable; skipped automatically if already complete)
# ---------------------------------------------------------------------------
if [[ "$ENGINE" == "qwen4" ]]; then
    MODEL_DIR="${SMALLTIDE_MODEL_DIR:-$DATA_DIR/models/Qwen4-35B-A3B-Unbound-NVFP4}"
    DFLASH2_DIR="${SMALLTIDE_DFLASH2_DIR:-$DATA_DIR/models/Qwen4-35B-A3B-Dflash2}"
    export SMALLTIDE_MODEL_DIR="$MODEL_DIR"
    export SMALLTIDE_DFLASH2_DIR="$DFLASH2_DIR"
    log "Ensuring Qwen4-35B-A3B-Unbound-NVFP4 + DFlash 2 weights in $MODEL_DIR ..."
    bash "$APP_DIR/scripts/download_qwen4.sh" --out-dir "$MODEL_DIR"
else
    MODEL_DIR="$DATA_DIR/models/Inkling-2-Mini-Unbound-noloop"
    DFLASH2_DIR="$DATA_DIR/models/Inkling-2-Mini-DFlash2"
    export SMALLTIDE_MODEL_DIR="$MODEL_DIR"
    export SMALLTIDE_DFLASH2_DIR="$DFLASH2_DIR"
    log "Ensuring Inkling-2-Mini + DFlash 2 weights in $MODEL_DIR ..."
    bash "$APP_DIR/scripts/download_inkling2.sh" --out-dir "$MODEL_DIR"
fi

# ---------------------------------------------------------------------------
# 4. Launch server and wait for /health (allows time for first-boot packing)
# ---------------------------------------------------------------------------
BASE_VRAM_MIB="$(read_vram_used_mib)"

log "Starting smalltide-cli serve $ENV_FILE ..."
"$EXE" serve "$ENV_FILE" > "$LOG_FILE" 2>&1 &
SRV_PID=$!

cleanup() {
    if kill -0 "$SRV_PID" 2>/dev/null; then
        kill "$SRV_PID" 2>/dev/null || true
        wait "$SRV_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

READY=0
for i in $(seq 1 900); do
    if ! kill -0 "$SRV_PID" 2>/dev/null; then
        log "ERROR: smalltide-cli exited prematurely! Last 60 lines of $LOG_FILE:"
        tail -n 60 "$LOG_FILE"
        exit 1
    fi
    if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
        READY=1
        break
    fi
    if (( i % 15 == 0 )); then
        log "Waiting for server ready (${i}s)... latest log: $(tail -n 1 "$LOG_FILE")"
    fi
    sleep 1
done

if [[ "$READY" -ne 1 ]]; then
    log "ERROR: server did not become ready within 900s"
    tail -n 60 "$LOG_FILE"
    exit 1
fi

LOADED_VRAM_MIB="$(read_vram_used_mib)"
VRAM_DELTA_MIB=$(( LOADED_VRAM_MIB - BASE_VRAM_MIB ))
VRAM_DELTA_GIB="$(awk -v m="$VRAM_DELTA_MIB" 'BEGIN { printf "%.2f", m / 1024.0 }')"

echo "--- Server Startup Summary ---"
grep -E "Loaded |Runtime VRAM|Loading experts|Ready in|Listening on" "$LOG_FILE" | head -n 15 || true
log "Measured VRAM delta: ${VRAM_DELTA_MIB} MiB (${VRAM_DELTA_GIB} GiB) [base=${BASE_VRAM_MIB}, loaded=${LOADED_VRAM_MIB}]"
echo "------------------------------"

# ---------------------------------------------------------------------------
# 5. Run bench.py across all requested workloads
# ---------------------------------------------------------------------------
for w in $WORKLOADS; do
    extra=()
    wl="$w"
    if [[ "$w" == "thinking" ]]; then
        wl="code"
        extra+=(--thinking)
    fi
    if [[ -n "${BENCH_RUNS:-}" ]]; then
        extra+=(--runs "$BENCH_RUNS")
    fi
    out_json="$OUT_DIR/${w}.json"
    log "Running workload=$w ..."
    python3 "$APP_DIR/bench/bench.py" \
        --base http://127.0.0.1:8000 \
        --workload "$wl" \
        --label "$w" \
        --no-save-oneshot \
        --out "$out_json" \
        "${extra[@]}" || log "WARNING: workload=$w failed"
done

# ---------------------------------------------------------------------------
# 6. Aggregate into a ready-to-paste README Markdown row + JSON report
# ---------------------------------------------------------------------------
PEAK_VRAM_MIB="$(read_vram_used_mib)"

APP_VER=""
if [[ -f "$APP_DIR/VERSION" ]]; then
    APP_VER="$(tr -d '[:space:]' < "$APP_DIR/VERSION")"
fi
python3 - "$OUT_DIR" "$REPORT_TXT" "$REPORT_JSON" "$ENGINE" "$BACKEND_LABEL" "$GPU_NAME" "$GPU_VRAM_MIB" "$GPU_DRIVER" "$PCIE_INFO" "$RAM_TOTAL_GB" "$VRAM_DELTA_GIB" "$LOG_FILE" "$APP_VER" <<'PYEOF'
import glob, json, os, re, sys

out_dir, report_txt, report_json, engine, backend_label, gpu_name, vram_mib, driver, pcie, ram_gb, vram_delta, log_file, app_ver = sys.argv[1:14]

order = ["prose", "code", "edit", "thinking", "random", "angry-birds", "mario"]
results = {}
for w in order:
    p = os.path.join(out_dir, f"{w}.json")
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            results[w] = json.load(f)

def fmt_cell(w):
    d = results.get(w)
    if not d:
        return "—"
    tps = d.get("decode_tok_s_median")
    if tps is None:
        raw = d.get("raw", [])
        if raw:
            tps = raw[0].get("decode_tok_s")
    return f"**{tps:.1f}**" if tps is not None else "—"

loading_line = ""
if os.path.exists(log_file):
    with open(log_file, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if "Loading experts:" in line or "Runtime VRAM:" in line or "Ready in " in line:
                loading_line += line.strip() + "\n"

vram_gb_round = round(float(vram_mib) / 1024.0) if vram_mib.isdigit() and int(vram_mib) > 0 else 0
vram_str = f"{vram_gb_round} GB, " if vram_gb_round else ""
setup = f"**{gpu_name}** ({vram_str}{backend_label}, {pcie}, {ram_gb} GB RAM)"
eng_cell = f"⚡ `{engine}` (`v{app_ver}`)" if app_ver else f"`{engine}`"
row = f"| {eng_cell} | {setup} | " + " | ".join(fmt_cell(w) for w in order) + " |"

lines = [
    "=" * 80,
    "SMALLTIDE CLOUD BENCHMARK REPORT",
    "=" * 80,
    f"Engine      : {engine}",
    f"GPU         : {gpu_name} ({vram_mib} MiB, driver {driver}, {pcie})",
    f"System RAM  : {ram_gb} GiB total",
    f"VRAM Delta  : {vram_delta} GiB",
    "",
    "Startup lines:",
    loading_line.strip() or "(none)",
    "",
    "Per-workload medians:",
]
for w in order:
    d = results.get(w)
    if not d:
        continue
    tps = d.get("decode_tok_s_median") or 0.0
    ttft = d.get("ttft_ms_median") or 0.0
    em = d.get("engine_median") or {}
    hit = em.get("expert_hit_rate")
    skip = em.get("skipped_weight_pct")
    disk = em.get("disk_reads")
    extra = []
    if hit is not None:
        extra.append(f"hit={hit*100:.1f}%")
    if skip is not None:
        extra.append(f"skip_w={skip:.2f}%")
    if disk is not None:
        extra.append(f"disk={disk}")
    lines.append(f"  {w:12s}  decode={tps:6.1f} tok/s  ttft={ttft:7.1f} ms  {' '.join(extra)}")

lines += [
    "",
    "Ready-to-paste README.md row:",
    "| Engine | GPU / Setup | `prose` | `code` | `edit` | `thinking` | `random` (8K) | `angry-birds` | `mario` |",
    "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    row,
    "=" * 80,
]

text = "\n".join(lines) + "\n"
with open(report_txt, "w", encoding="utf-8") as f:
    f.write(text)
with open(report_json, "w", encoding="utf-8") as f:
    json.dump({
        "engine": engine,
        "gpu": gpu_name,
        "vram_mib": vram_mib,
        "driver": driver,
        "pcie": pcie,
        "ram_gb": ram_gb,
        "vram_delta_gib": vram_delta,
        "markdown_row": row,
        "workloads": results,
    }, f, indent=2)

print(text, flush=True)
PYEOF

# Stop inference server cleanly before optional keep-alive status HTTP server
cleanup

if [[ "$KEEP_ALIVE" == "1" ]]; then
    log "Benchmark complete! Serving $REPORT_TXT and $REPORT_JSON on :$STATUS_PORT (stop container in SaladCloud when done)."
    serve_status_http "$REPORT_TXT" "$REPORT_JSON" "$STATUS_PORT" "done"
fi
