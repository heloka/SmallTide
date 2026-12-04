# SmallTide

**Adaptive native-weight multimodal MoE inference for [Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) (35B total / 3B active, native 1M context, text + vision) and [Inkling-2-Mini](https://huggingface.co/raspy135/Inkling-2-Mini-Unbound-noloop) (30B total / 3.8B active, text + vision) on 16 GB+ NVIDIA CUDA (RTX 50 / 40 / 30 & RTX PRO) and AMD Radeon RDNA 4 (RX 9070 XT / RX 9060 XT 16 GB) GPUs on Windows and Linux.**

![The live expert map while the server decodes at 66 tokens a second: token routes climbing through the 48 layers, resident experts, rescues and background loads](docs/expert-map.png)

*The live expert map (`http://127.0.0.1:8000/expert-map`) during a decode: each token's route through the 48 layers, the experts that are on the card, and the ones rescued or loaded in the background.*

## Quick Start

### One-Line Install & Serve (Recommended — All GPUs, No SDKs Needed)

SmallTide automatically detects your GPU (NVIDIA CUDA or AMD RDNA 4), probes **remaining resident VRAM** (distinguishing monitor-attached vs headless cards automatically) and **available system RAM**, generates an optimal `.env`, downloads the checkpoint + DFlash 2 drafter if not already present, packs the expert store, and starts the server.

#### Option A: Qwen4-35B-A3B-NVFP4 (Text + Vision + XML Tools + 1M Context)

Downloads [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) (~46 GB, resumable) + [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (~790 MB), auto-generates `.env.qwen4` (and `.env` on fresh installs), auto-packs `experts_nvfp4.stide` on first launch, and reads the 19.1 GB PLE n-gram table zero-copy from NVMe (**0 GiB VRAM**):

**Windows (PowerShell):**

```powershell
irm https://raw.githubusercontent.com/raspy135/SmallTide/main/scripts/install-qwen4.ps1 | iex
```

**Linux:**

```bash
curl -fsSL https://raw.githubusercontent.com/raspy135/SmallTide/main/scripts/install-qwen4.sh | bash
```

*(Or inside an existing SmallTide folder: `.\smalltide.cmd setup-qwen4 --serve` on Windows / `./smalltide.sh setup-qwen4 --serve` on Linux. Set `SMALLTIDE_SKIP_DFLASH2=1` or pass `--skip-dflash2` to use Qwen4's built-in MTP drafter with zero extra download. Qwen4 defaults to official thinking sampling: `temperature=1.0`, `top_p=0.95`, `top_k=20`.)*

#### Option B: Inkling-2-Mini (Text + Vision, Anti-Loop Default)

Downloads [`raspy135/Inkling-2-Mini-Unbound-noloop`](https://huggingface.co/raspy135/Inkling-2-Mini-Unbound-noloop) (~20.2 GB, resumable) + [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) (~944 MB), packs `experts.stide`, and starts the server:

**Windows (PowerShell):**

```powershell
irm https://raw.githubusercontent.com/raspy135/SmallTide/main/scripts/install.ps1 | iex
```

**Linux:**

```bash
curl -fsSL https://raw.githubusercontent.com/raspy135/SmallTide/main/scripts/install.sh | bash
```

Once running:
- **OpenAI API:** `http://127.0.0.1:8000/v1` (model name: `qwen4-35b-a3b` or `inkling-2-mini`) — works with Open WebUI, Continue, Cline, OpenCode, and any OpenAI-compatible client.
- **Live Expert Map:** open **`http://127.0.0.1:8000/expert-map`** in your browser to watch routed experts, VRAM residency, inline rescues, and async promotions live.
- **Next time you want to start it:** run `.\smalltide.cmd serve` (or `.\smalltide.cmd serve .env.qwen4`) on Windows, or `./smalltide.sh serve` (or `./smalltide.sh serve .env.qwen4`) on Linux inside the `SmallTide` folder.

*(Installer options: set `SMALLTIDE_DIR` to change the install directory, `SMALLTIDE_NO_SERVE=1` to stop after setup without starting the server, or `HF_TOKEN` for higher Hugging Face download limits. Prefer the stock Inkling-2 checkpoint? Pass `--stock` to `setup` / `auto-profile` or `install.sh`.)*

<details>
<summary><strong>Manual Setup (Release Zip / Source Checkout / Docker)</strong></summary>

If you prefer to download a release zip manually from [GitHub Releases](../../releases) (`smalltide-v0.2.3-windows-x64-cuda.zip` for NVIDIA or `smalltide-v0.2.3-windows-x64-gfx1201.zip` for AMD RDNA 4) — or clone this repo — setup and launch is still one command inside the folder:

```powershell
# Windows (PowerShell or Command Prompt):
.\smalltide.cmd setup --serve
```

```bash
# Linux (native):
./smalltide.sh setup --serve
```

Inspect or regenerate your `.env` anytime without re-downloading weights:

```powershell
.\smalltide.cmd auto-profile --dry-run   # preview the auto-generated .env for your current GPU/VRAM/RAM
.\smalltide.cmd auto-profile --force     # overwrite .env after changing display setup or upgrading hardware
```

**Manual profile templates:** all `.env.<engine>.<profile>.example` templates (`<engine>` = `inkling2` or `qwen4`; `<profile>` = `cuda-16gb-monitor`, `cuda-16gb-headless`, `cuda-24gb`, `rtx-5090`, `rtx-pro-6000`, `monitor`, `headless`) remain available if you want to customize settings by hand and run `.\smalltide.cmd serve <path-to-env>`. The engine is chosen via `SMALLTIDE_ENGINE` in `.env` (`inkling2` by default, `qwen4`, or `auto`), so `serve` and `run` work identically across engines. For 16 GB cards, plugging your monitor into the motherboard / CPU iGPU frees 2–5 GB of VRAM for extra resident experts — see [Monitor on the card or on the motherboard](#monitor-on-the-card-or-on-the-motherboard).

**One-shot CLI test:**

```powershell
.\smalltide.cmd run -p "Write a concise explanation of speculative decoding." -n 256
```

*(`smalltide.cmd` invokes `smalltide.ps1` with `-ExecutionPolicy Bypass`, so it works out of the box on stock Windows 11 without changing PowerShell execution policies.)*

#### Linux — Turnkey Container (Docker / Podman)

On Linux with AMD RDNA 4, the turnkey container ships the ROCm HIP runtime alongside `smalltide-cli`, so the host only needs the kernel `amdgpu` driver and `/dev/kfd` + `/dev/dri` access:

```bash
git clone https://github.com/raspy135/SmallTide.git
cd SmallTide
cp docker/.env.example docker/.env   # optional: set SMALLTIDE_CONFIG=monitor or engine knobs
docker compose -f docker/compose.yaml up -d
```

On first start the container creates `/data/.env`, probes the GPU, downloads Inkling-2-Mini + DFlash 2 (~22 GB), packs `experts.stide`, and starts listening on `http://127.0.0.1:8000`. See [docker/README.md](docker/README.md) for Podman Quadlet (`systemd`), GPU selection (`SMALLTIDE_HIP_DEVICE`), and building the image locally.

See [Linux Notes](#linux-notes) below for native Linux build details (`./smalltide.sh build`), `amdgpu` sysfs VRAM sizing, `btrfs` compression, `SMALLTIDE_HOST`, and Linux release tarballs.

</details>

---

Modern sparse MoE checkpoints — **Qwen4-35B-A3B-NVFP4** (10,240 NVFP4 experts across 40 hybrid Gated DeltaNet + Qwen Sparse Attention layers, 16.9 GiB experts + 19.1 GiB PLE n-gram table) and **Inkling-2-Mini** (3,072 native NVFP4 & MXFP8 experts, ~14.7 GiB + ~7+ GiB dense/KV/vision/drafter) — exceed a 16 GB consumer GPU. SmallTide runs the **original Hugging Face checkpoint weights with zero GGUF re-quantization** using [TideLM](https://github.com/raspy135/tideLM)-style adaptive expert residency and custom native **NVIDIA CUDA** (`sm_120`, `sm_89`, `sm_86`, `sm_80`) and **AMD RDNA 4 HIP** (`gfx1201`, `gfx1200`) kernels on Windows and Linux:

- **Qwen4-35B-A3B-NVFP4 Full Engine (Text + Vision + XML Tools + 1M Context):** native 40-layer hybrid Gated DeltaNet + Qwen Sparse Attention (`QSA` indexer + paged FP8 KV up to **1,048,576 tokens**), 4-stream hyper-connections, zero-copy NVMe PLE n-gram store (`0 GiB VRAM`, configurable RAM LRU), official `<tool_call>` XML parser, **0-idle-VRAM** 27L BF16 vision tower, true multi-lane batched decode (`c=2..8`), and lossless speculative decoding via **DFlash 2** (default, **182–645 tok/s** on RTX PRO 6000) or built-in **MTP** (`SMALLTIDE_DRAFTER=mtp`). Both `fp8` (`2.18 GiB`, ideal for 16 GB cards) and exact native `bf16` (`4.49 GiB`) dense/`lm_head` modes are selectable via `.env`.

- **Native precision on 16 GB GPUs — near-zero quality loss:** whether on a **16 GB NVIDIA RTX 5080 / 5070 Ti / 5060 Ti / 4080 / 4070 Ti SUPER / 4060 Ti 16 GB** or an **AMD RX 9070 XT / 9060 XT 16 GB**, SmallTide keeps the highest-value native NVFP4/MXFP8 experts resident in dedicated VRAM, promotes hot misses asynchronously from host RAM/NVMe, and rescues high-weight misses inline on the GPU (~96% top-1 agreement with the full exact model, without 3-bit GGUF degradation). On 24–96 GB cards (RTX 4090 / 3090 / 5090 / RTX PRO 6000 / R9700), all 3,072 experts fit 100% resident in VRAM.
- **Anti-Loop Default Checkpoint (`Inkling-2-Mini-Unbound-noloop`):** `setup` now downloads [`raspy135/Inkling-2-Mini-Unbound-noloop`](https://huggingface.co/raspy135/Inkling-2-Mini-Unbound-noloop) by default — a weight-level anti-loop checkpoint on top of Unbound v3 (**0/50 loops** on our held-out stress suite with `SMALLTIDE_LOOP_DETECT=0`, **18× higher hard-prompt completion** vs stock base, and **`155/198` (`78.3%`) on GPQA Diamond**). You can switch to stock [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) anytime via `-Repo` / `--repo`.
- **Built-in Vision (0 MB idle VRAM):** full multimodal [image input](#image-input) (PNG/JPEG, OpenAI & Anthropic formats) — the 636 MB vision tower streams layer-by-layer from disk on demand and frees everything immediately after encoding, so vision costs **zero permanent VRAM or RAM**.
- **Lossless Speculative Decoding & Multi-Lane Batching:** accelerates both greedy and sampled generation with [DFlash 2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) or built-in DSpark (**87–126 tok/s** single-stream / up to **195 tok/s** aggregate on RX 9070 XT 16 GB; **156–303 tok/s** single-stream / **326 tok/s** peak, **440 tok/s** aggregate at `c=8`, and up to **528 tok/s** at `c=16` on RTX PRO 6000 Blackwell).
- **Elastic 32K → 192K/256K Unified Paged KV:** starts compact at 32K in VRAM (0 lost expert slots on normal turns), grows dynamically up to **192K** by default on headless 16 GB GPUs (configurable up to Inkling-2-Mini's full native **256K**, or **128K** on 16 GB display GPUs), and offloads idle long-context lanes to pinned host RAM before shrinking back when the server goes idle.

Pre-built releases embed the compiled GPU kernels directly inside a single `smalltide-cli` binary (`.cubin` for NVIDIA `sm_120,sm_89,sm_86,sm_80` or `.hsaco` for AMD `gfx1201,gfx1200`) and dynamically load only the system GPU driver (`nvcuda.dll` / `libcuda.so.1` on NVIDIA, `amdhip64_7.dll` / `libamdhip64.so` on AMD) — **no Rust toolchain, no CUDA Toolkit, no ROCm SDK, and no Python environment required** to install and serve.

## Measured Performance

### Qwen4-35B-A3B-NVFP4 — NVIDIA CUDA (RTX PRO 6000 Blackwell 96 GB, Windows 11)

Measured with `bench/bench.py`: median of 3 runs after a warmup (the two games: 1 run each), temperature 0.6, speculative decoding on (`DFlash 2` with lossless Leviathan rejection sampling), the settings of `.env.qwen4.rtx-pro-6000.example` (**1M context**, **4 concurrent batched lanes**, paged prefix cache + host-RAM parking, 0-VRAM-at-rest offloaded Vision, official XML tool calling, `SMALLTIDE_QWEN4_DENSE=fp8`, `SMALLTIDE_MOE_NATIVE=1`, 100% resident NVFP4 experts, 0% skipped routing weight), running `Qwen4-35B-A3B-NVFP4` + `Qwen4-35B-A3B-Dflash2`:

| Workload | Prompt / output | Decode (DFlash 2) | TTFT |
| --- | ---: | ---: | ---: |
| `prose` (essay, thinking off) | 58 / 1,024 | **181.7 tok/s** *(peak 186.3)* | 49 ms |
| `code` (LRU cache + tests, thinking off) | 70 / 1,024 | **337.3 tok/s** *(peak 380.8)* | 67 ms |
| `edit` (refactor 1.2K-token file, thinking off) | 1,176 / 1,024 | **645.0 tok/s** *(peak 659.3)* | 130 ms |
| `code --thinking` (reasoning on) | 67 / 1,024 | **248.7 tok/s** *(peak 273.7)* | 60 ms |
| `random` (8K-token random prompt, thinking off) | 8,234 / 1,024 | **259.6 tok/s** *(peak 272.6)* | 0.79 s *(10.5K tok/s)* |
| `angry-birds` (one-shot HTML game, thinking off) | 69 / 8,192 | **471.8 tok/s** | 57 ms |
| `mario` (one-shot HTML game, thinking off) | 60 / 5,288 *(stop)* | **449.4 tok/s** | 52 ms |

*Prefill throughput on RTX PRO 6000 reaches **10,500–11,800 tok/s** end-to-end HTTP TTFT (`pp2048` 195 ms, `pp4096` 348 ms, `pp8192` 707–785 ms; **12,969 tok/s** warm CLI), greedy decode reaches **208.2 tok/s** baseline / **539.5 tok/s** (`AL=5.36`, exact match) with DFlash 2, and true batched `c=4` concurrency reaches **351.4 tok/s** aggregate (`87.8 tok/s`/lane at 1M context). Built-in native MTP is also supported with zero extra download (`SMALLTIDE_DRAFTER=mtp`, `188–295 tok/s`), with DFlash 2 as the default. 16 GB VRAM GPUs run via `.env.qwen4.{headless,monitor}.example` (AMD RDNA 4) and `.env.qwen4.cuda-16gb-{headless,monitor}.example` (NVIDIA CUDA) (**256K ctx**, `2` lanes headless / `1` lane monitor, TideLM 3-tier adaptive NVFP4 experts, NVMe PLE with `64 MiB` RAM LRU, and 0-VRAM-at-rest Vision); 24 GB and 32 GB+ cards default to full native **1M context**.*

### Inkling-2-Mini — NVIDIA CUDA (RTX PRO 6000 Blackwell 96 GB, Windows 11)

Measured with `bench/bench.py`: median of 3 runs after a warmup (the two games: 1 run each), temperature 0.6, speculative decoding on (DFlash 2), CUDA driver 13.5, the settings of `.env.inkling2.rtx-pro-6000.example` (`SMALLTIDE_DENSE_FMT=bf16`, `SMALLTIDE_KV_FMT=fp8`, `SMALLTIDE_MOE_NATIVE=0`, 100% resident experts, 0% skipped routing weight, `22/22` reference parity verified), running `Inkling-2-Mini-Unbound-noloop`:

| Workload | Prompt / output | Decode (DFlash 2) | TTFT |
| --- | ---: | ---: | ---: |
| `prose` (essay, thinking off) | 58 / 1,024 | **155.9 tok/s** *(peak 158.3)* | 93 ms |
| `code` (LRU cache + tests, thinking off) | 74 / 1,024 | **176.1 tok/s** *(peak 196.2)* | 74 ms |
| `edit` (refactor 1.4K-token file, thinking off) | 1,425 / 1,024 | **302.8 tok/s** *(peak 326.1)* | 199 ms |
| `code --thinking` (reasoning on) | 76 / 1,024 | **266.1 tok/s** *(peak 267.7)* | 89 ms |
| `random` (8K-token random prompt, thinking off) | 8,265 / 1,024 | **136.6 tok/s** *(peak 140.6)* | 0.93 s |
| `angry-birds` (one-shot HTML game, thinking off) | 76 / 8,192 | **290.5 tok/s** | 79 ms |
| `mario` (one-shot HTML game, thinking off) | 66 / 7,397 *(stop)* | **266.6 tok/s** | 87 ms |

**Multi-lane aggregate throughput (RTX PRO 6000 Blackwell, 512 tokens/req, `temp=0.6`, native BF16 dense + FP8 KV):**

| Concurrent lanes (`c`) | Aggregate decode | Per-request decode |
| ---: | ---: | ---: |
| `c = 1` *(DFlash 2)* | **160.8 tok/s** | 160.8 tok/s |
| `c = 2` | **239.1 tok/s** | 119.5 tok/s |
| `c = 4` | **312.0 tok/s** | 78.0 tok/s |
| `c = 8` | **440.1 tok/s** | 55.0 tok/s |
| `c = 12` | **512.8 tok/s** | 42.7 tok/s |
| `c = 16` | **527.7 tok/s** | 33.0 tok/s |

### NVIDIA CUDA (RTX 3090 24 GB, Linux — community benchmark)

Measured with `bench/bench.py` (thanks to [@limegreenpeper1](https://x.com/limegreenpeper1)): median of 2 runs after a warmup, temperature 0.6, speculative decoding on (DFlash 2), CUDA driver 13.2, 100% resident experts (0% skipped routing weight), running `Inkling-2-Mini-Unbound-noloop`:

| Workload | Prompt / output | Decode (DFlash 2) | TTFT |
| --- | ---: | ---: | ---: |
| `prose` (essay, thinking off) | 58 / 1,024 | **98.6 tok/s** *(peak 98.9)* | 139 ms |
| `code` (LRU cache + tests, thinking off) | 74 / 1,024 | **136.8 tok/s** *(peak 140.5)* | 119 ms |

*16 GB NVIDIA GPUs (RTX 5080 / 5070 Ti / 5060 Ti 16 GB / 4080 / 4070 Ti SUPER / 4060 Ti 16 GB) use the same TideLM adaptive expert loading, elastic 32K→192K/128K `k8v4` KV, FP8 dense weights, and DFlash 2 speculative decoding as the 16 GB RX 9070 XT below (`.env.inkling2.cuda-16gb-headless.example` / `.env.inkling2.cuda-16gb-monitor.example`), delivering the same ~96% top-1 native-weight fidelity without GGUF re-quantization.*

### AMD RDNA 4 (RX 9070 XT 16 GB, Windows 11)

Measured with `bench/bench.py`: median of 3 runs after a warmup (the two games: 1 run each), temperature 0.6, speculative decoding on, AMD Adrenalin 26.10.44 driver, the settings of `.env.inkling2.headless.example`, and the monitor on the motherboard output so the card holds nothing but the model (see [Monitor on the card or on the motherboard](#monitor-on-the-card-or-on-the-motherboard)). *Decode* is generation speed; *TTFT* is the time to the first token (it includes reading the prompt).

| Workload | Prompt / output | Decode (DFlash 2) | Decode (DSpark) | TTFT |
| --- | ---: | ---: | ---: | ---: |
| `prose` (essay, thinking off) | 58 / 1,024 | **87.0 tok/s** *(peak 90.9)* | 75.6 tok/s | 246 ms |
| `code` (LRU cache + tests, thinking off) | 74 / 1,024 | **91.0 tok/s** *(peak 93.8)* | 89.3 tok/s | 254 ms |
| `edit` (refactor 1.4K-token file, thinking off) | 1,425 / 1,024 | **109.1 tok/s** *(peak 110.3)* | 80.4 tok/s | 0.88 s |
| `code --thinking` (reasoning on) | 76 / 1,024 | **115.2 tok/s** *(peak 124.3)* | — | 259 ms |
| `random` (8K-token random prompt, thinking off) | 8,256 / 1,024 | 68.8 tok/s | **95.0 tok/s** | 4.00 s |
| `angry-birds` (one-shot HTML game, thinking off) | 76 / 8,192 | **114.4 tok/s** | 75.7 tok/s | 384 ms |
| `mario` (one-shot HTML game, thinking off) | 66 / 6,173 *(stop)* | **126.2 tok/s** | 93.8 tok/s | 428 ms |

*DFlash 2 (`incoai/Inkling-2-Mini-DFlash2`, `SMALLTIDE_DRAFTER=auto`) runs 5 sliding-window layers in FP8 (~428 MiB VRAM, 0 global KV) with host-RAM selector codebooks and lossless top-16 stochastic rejection sampling, reaching 4.5–4.8 tokens/step on `edit` and `code --thinking`. On synthetic 8K `random` prompts, DSpark's global attention layer still wins; switch anytime via `SMALLTIDE_DRAFTER=dspark` or `dflash2`. `prose` / `code` held 99.0%–99.1% VRAM hit rate (0.30%–0.49% skipped routing weight).*

Reading a prompt (prefill) runs at about **1,900 tokens a second** on a cold 10.5K-token prompt (`.env.headless`, `PREFILL_CHUNK=1024`, `ATTN_VTILES=all`), ~1,500 tok/s with `PREFILL_CHUNK=512` + `ATTN_VTILES=local`, and ~1,450+ on a 58,000-token one.

**Top-1 agreement with the full model.** Adaptive expert loading skips low-weight experts that are not on the card. Against a reference pass that loads and runs every routed expert, the engine picks the same most likely next token at **95.9%** of positions through draft-verify passes (the path speculative decoding uses) and **96.2%** through single-token steps. Measured with `bench/agreement.py` on four workloads, three prompts each, 1,024 tokens per prompt ([method and how to run it](#top-1-agreement-with-the-full-model)).

| Workload | Positions | Draft-verify passes | Single-token steps | Skipped routing weight (verify / single) |
| --- | ---: | ---: | ---: | ---: |
| `prose` | 3,072 | 96.1% | 95.8% | 0.5% / 0.6% |
| `code` | 3,072 | 96.5% | 96.3% | 1.0% / 0.9% |
| `edit` | 2,870 | 95.4% | 96.2% | 1.1% / 0.6% |
| `long` (9K-token prompt built from this repository's documents) | 3,072 | 95.4% | 96.6% | 1.7% / 0.9% |
| all | 12,086 | **95.9%** | **96.2%** | |

*Same card and settings as the table above. Fed its own reference, the exact configuration agrees at every position of the single-token path (128 positions checked), so the differences come from the skipped experts, in decode and in reading the prompt.*

**Against a lossless native BF16 dense reference (`SMALLTIDE_DENSE_FMT=bf16`, `exact` rescue, 0% skipped experts):** SmallTide's default `fp8` dense + adaptive configuration achieves **95.12%** top-1 agreement through draft-verify passes (`prose` 95.70%, `code` 94.53%; **94.92%** single-step, 512 positions) with elastic 32K → 256K KV (zero slots lost on 0–32K turns). Even with the entire **256K** KV pool allocated in VRAM (`3.42 GiB`, worst-case long conversation), it retains `1,974` resident experts (`95.9%` VRAM hit, `98.9%` Loop Core), holds **93.75%** verify top-1 agreement, and decodes at **60.5 tok/s** with DFlash 2. Setting `SMALLTIDE_DENSE_FMT=bf16` keeps all dense projections and `unembed` in native checkpoint BF16 (+1.05 GiB VRAM, ~30% slower on 16 GB; ideal for 32 GB R9700 lossless runs and parity evals).

The test says how often the top choice changes, not whether the answers are worse.

---

## Requirements

- **GPU (16 GB+ VRAM recommended):**
  - **NVIDIA CUDA:** RTX 50-series / RTX PRO Blackwell (`sm_120`: RTX 5060 Ti 16 GB, 5070 Ti, 5080, 5090, RTX PRO 4000/4500/6000), RTX 40-series Ada (`sm_89`: RTX 4060 Ti 16 GB, 4070 Ti SUPER, 4080, 4080 SUPER, 4090), or RTX 30-series / Ampere (`sm_86` / `sm_80`: RTX 3090, 3090 Ti, RTX A4000, A5000, A100).
  - **AMD Radeon RDNA 4:** **RX 9070 XT** (developed & measured here), **RX 9060 XT 16 GB** (verified by community), or **RX 9070 / Radeon AI PRO R9700 32 GB**. See [Supported cards](#supported-cards).
- **OS:** Windows 11 (64-bit) or Linux x86-64
- **Driver / Runtime:**
  - **NVIDIA (Windows & Linux):** standard GeForce / NVIDIA driver (`nvcuda.dll` / `libcuda.so.1` — **no CUDA Toolkit install needed at runtime**).
  - **AMD Windows:** **AMD Software: Adrenalin Edition 26.10.44 (ROCm / AI preview, `32.0.31044.16`)** (ships `amdhip64_7.dll` and fixes the `ROCm/TheRock#7221` WDDM ~9–10 GB residency cap bug — no ROCm SDK needed). Note: mainstream gaming Adrenalin branches such as `26.11.2` may still hit that ~9–10 GB cap; if staying on a gaming branch, set `SMALLTIDE_RESIDENT_CAP=reservation` in `.env` (see [LIMITATIONS.md](LIMITATIONS.md)).
  - **AMD Linux:** kernel `amdgpu` driver with `/dev/kfd` and `/dev/dri` access (`video` / `render` groups), plus either the turnkey Docker/Podman container ([docker/README.md](docker/README.md)) or a host **ROCm HIP runtime** (6.x / 7.x / 10.x with RDNA 4 support, `libamdhip64.so`).
- **System RAM:** 32 GB recommended on 16 GB GPUs (10–16 GB holds the warm RAM expert tier so misses rescue over PCIe instead of NVMe)
- **Disk:** ~36 GB free on NVMe for Inkling-2-Mini (~20.2 GB checkpoint + ~14.7 GB `experts.stide`), or ~66 GB for Qwen4-35B-A3B-NVFP4 (~46.9 GB checkpoint + ~16.9 GB `experts_nvfp4.stide` + ~1 GB optional DFlash 2)

### Supported cards

The CUDA release embeds multi-arch `.cubin` kernels (`sm_120`, `sm_89`, `sm_86`, `sm_80`); the AMD release embeds `.hsaco` kernels (`gfx1201`, `gfx1200`). SmallTide automatically selects the matching kernel build for the card it finds.

| Card | Backend / Kernel | Recommended `.env` Profile | Status |
| --- | --- | --- | --- |
| **RTX 5080 / 5070 Ti / 5060 Ti (16 GB)** | CUDA `sm_120` | `.env.{inkling2,qwen4}.cuda-16gb-{monitor,headless}` | Target 16 GB Blackwell profile (TideLM adaptive residency, near-zero loss; Qwen4: **256K** ctx). |
| **RTX 4080 / 4070 Ti SUPER / 4060 Ti (16 GB)** | CUDA `sm_89` | `.env.{inkling2,qwen4}.cuda-16gb-{monitor,headless}` | Target 16 GB Ada Lovelace profile (native FP8 unpack + Tensor Core MMA; Qwen4: **256K** ctx). |
| **RTX 4090 / 3090 / 3090 Ti / RTX PRO 4000 (24 GB)** | CUDA `sm_89` / `sm_86` / `sm_120` | `.env.{inkling2,qwen4}.cuda-24gb` | Inkling-2: 100% resident, elastic 32K→192K; Qwen4: **1M** ctx (TideLM VRAM + pinned RAM, or 128K 100% VRAM). |
| **RTX 5090 (32 GB)** | CUDA `sm_120` | `.env.{inkling2,qwen4}.rtx-5090` | Inkling-2: 100% resident, 256K BF16 dense; Qwen4: **1M** ctx, 2 lanes (TideLM VRAM + pinned RAM, or 256K 100% VRAM). |
| **RTX PRO 6000 Blackwell (96 GB)** | CUDA `sm_120` | `.env.{inkling2,qwen4}.rtx-pro-6000` | **Developed & measured on this card** (Inkling-2: 156–303 tok/s; Qwen4: 182–645 tok/s). |
| **Radeon RX 9070 XT (16 GB)** | HIP `gfx1201` | `.env.{inkling2,qwen4}.{headless,monitor}` | **Developed & measured on this card** (Inkling-2: 87–126 tok/s; Qwen4 HIP compiled, experimental). |
| **Radeon RX 9060 XT 16 GB** | HIP `gfx1200` | `.env.{inkling2,qwen4}.{monitor,headless}` | **Verified (community report on Windows 11):** Inkling-2 48–71 tok/s median, 97.3–98.3% hit rate. |
| **Radeon RX 9070 / AI PRO R9700 (32 GB)** | HIP `gfx1201` | `.env.{inkling2,qwen4}.headless` | Same `gfx1201` kernels (R9700 fits 100% experts + BF16 dense). |

<details>
<summary><strong>Community Benchmark — RX 9060 XT 16 GB (<code>gfx1200</code>, Windows 11, monitor on GPU)</strong></summary>

*Measured with `bench/bench.py` (`thinking: false`, `temp: 0.6`, 3 runs per workload; DXGI budget `13.06–13.16 GiB`, `2,015` NVFP4 + `172` MXFP8 resident slots, `271 GB/s` measured pool copy bandwidth):*

| Workload | TTFT (med) | Decode (med) | Peak Decode | Hit Rate | Skipped Wt | Rescues / tok |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `prose` (1K out) | 316.5 ms | **48.36 tok/s** | 48.93 tok/s | 98.30% | 0.62% | 1.88 |
| `code` (1K out) | 402.8 ms | **50.25 tok/s** | 53.99 tok/s | 97.85% | 0.72% | 3.63 |
| `edit` (~1.4K in / 1K out) | 2,236.9 ms | **50.89 tok/s** | 52.38 tok/s | 97.72% | 1.15% | 5.82 |
| `random` (~8.2K in / 1K out) | 9,429.2 ms | **39.50 tok/s** | 43.61 tok/s | 97.31% | 2.47% | 9.97 |
| `angry-birds` (8K out) | 501.7 ms | **63.86 tok/s** | 64.71 tok/s | 97.37% | 1.05% | 4.04 |
| `mario` (8K out) | 396.9 ms | **70.91 tok/s** | 72.11 tok/s | 97.41% | 1.02% | 3.45 |

</details>

`.\smalltide.cmd probe` on Windows (or `./smalltide.sh probe` on Linux — the first step of `setup`, before the model download) prints the card, its architecture and the kernel build chosen, and runs a test kernel on the card. If you run an RX 9070 or an R9700, please open an issue with your `probe` output and numbers!

The RX 9070 GRE is `gfx1201` as well and loads the same kernels as the RX 9070 XT. The 8 GB RX 9060 XT and RX 9060 are not a target: the dense weights, KV cache and drafter take about 6 GB before the first expert. RDNA 3 and older cards are not supported. Details in [LIMITATIONS.md](LIMITATIONS.md).

---

## API Endpoints

| Method & Path | Description |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI Chat Completions (streaming SSE & non-streaming, `reasoning_content`, `reasoning_effort`, tool calls, image input, `cache_prompt`) |
| `POST /v1/completions` | OpenAI Legacy Completions (streaming & non-streaming) |
| `GET  /v1/models` | Lists the active served model (`inkling-2-mini` or `qwen4-35b-a3b`) |
| `GET  /expert-map` | Live WebGL/Grid expert residency & routing visualizer |
| `GET  /v1/tide/stats` | Live TideLM telemetry (tok/s, hit rates by zone, rescues, skipped weight, VRAM) |
| `POST /v1/tide/config` | Live runtime tuning of `rescue_mode`, `rescue_threshold` and `rescue_auto_gate` |
| `GET  /health` | Health check |

Quick `curl` smoke test (`curl.exe` on Windows PowerShell, `curl` on Linux):

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Say hello in 10 words."}],"max_tokens":64}'
```

---

## Image Input

Both **Qwen4-35B-A3B** (27-layer BF16 ViT, 32×32 merged patches, ~0.2 s/image on RTX PRO 6000) and **Inkling-2-Mini** (23-layer BF16 ViT, 636 MB, 40×40 patches) read images on demand: the vision tower stays on disk and streams through the GPU one layer at a time while an image is encoded, then all temporary buffers are freed immediately. Nothing stays resident in RAM or VRAM, so text-only use is unaffected.

Send images as content parts of a user (or tool) message, in the OpenAI format with a base64 `data:` URL:

```json
{"role": "user", "content": [
  {"type": "text", "text": "What is in this picture?"},
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo..."}}
]}
```

- **Formats:** PNG and JPEG. Anthropic-style parts (`{"type": "image", "source": {"type": "base64", "data": "..."}}`) are accepted too. `http(s)` image URLs are not fetched; send the image data.
- **Cost:** an image is used at its own resolution, one token per 40 × 40 pixel cell: 1024 × 1024 is 676 tokens, 1920 × 1080 is 1,296. Larger images are scaled down to `SMALLTIDE_VISION_MAX_TOKENS`.
- **Time:** encoding takes about 0.3 s for 1024 × 1024 and 0.8 s for 1920 × 1080 (RX 9070 XT), plus the prefill of the image's tokens. It uses 40–240 MB of VRAM for the duration of the encode.
- **Caching:** the prefix cache keys image positions by the image's content, so a follow-up turn or a repeated request does not encode or prefill the image again.

---

## How SmallTide Works

1. **Loop-aware adaptive residency (TideLM).** Inkling-2-Mini runs 24 physical MoE layers as 48 logical layers: 6 Prelude layers, 12 Loop Core layers executed **3 times per token**, and 6 Coda layers. SmallTide tracks every router pick into persistent routing priors (`<MODEL_DIR>/tide_priors.json`), automatically seeded on first boot from `profiles/inkling2-mini-priors.json` (aggregate routing shares only, zero user text). Value-per-byte placement prioritizes the 3× Loop Core first (~98%+ hit rate in VRAM), filling the rest of dedicated VRAM with the hottest Prelude NVFP4 and Coda MXFP8 experts.
2. **Residency-aware VRAM sizing (DXGI on Windows, amdgpu sysfs on Linux).** On Windows WDDM, `hipMemGetInfo` reports shared system RAM as free VRAM, causing oversized allocations to silently drop ~10× in bandwidth over PCIe; on Linux, HIP's free-memory figure omits desktop VRAM usage. With `SMALLTIDE_POOL_BUDGET=resident` (default), SmallTide queries DXGI's local residency budget on Windows (or `amdgpu` sysfs `mem_info_vram_{used,total}` on Linux) and probes copy bandwidth across every 256 MiB window at startup (`fit_pools_to_resident`) so 100% of active expert slots stay on dedicated GDDR6.
3. **2-Stage Miss Handling + Fused GPU Spin-Wait Rescue.** Non-VRAM experts live warm in host RAM (`SMALLTIDE_RAM_GB=16`: every expert that is not on the card plus the ones most likely to leave it; a stray one is read back in the background) backed by 4 KB-aligned direct NVMe reads (`FILE_FLAG_NO_BUFFERING` on Windows, `O_DIRECT` on Linux) from `experts.stide`. Misses above each zone's gate, up to per-zone budgets of `33/30/35` per step, are copied over PCIe on a dedicated DMA stream and synchronized on-GPU by a fused HIP spin-wait + route-patch kernel (`SMALLTIDE_RESCUE_WAIT=spin`), while the rest are skipped and renormalized. The gates start at `0.07` and are adjusted while decoding so each zone spends about 80% of its budget (`SMALLTIDE_RESCUE_AUTO_GATE=1`). Hot misses promote asynchronously in the background.
4. **Lossless DFlash 2 & DSpark Speculative Decoding.** SmallTide supports both [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) (5 sliding-window layers with 2-tap grouped dynamic convolutions and a pairwise candidate path selector, ~428 MiB VRAM in FP8 with zero global KV and host-RAM codebooks) and Inkling-2-Mini's built-in 3-layer DSpark drafter (`mtp.safetensors`). Both draft up to 7 tokens per step with confidence-gated adaptive depth. Verification uses GPU-side top-k/top-p filtering (`smalltide_logits_filter_rows`) and exact lossless rejection sampling (including sparse top-16 proposal distributions `q` for DFlash 2 at `temperature > 0`), accelerating both greedy and stochastic sampling without altering the target distribution.
5. **Unified Elastic Paged K8/V4 KV & Prefix Caching.** All 40 local sliding-window layers, 8 global layers, and 5 DFlash 2 drafter layers share one unified paged KV pool (`SMALLTIDE_KV_INITIAL_TOKENS=32768` → `SMALLTIDE_KV_TOKENS=196608` headless / `131072` monitor, extendable up to `262144`) with asymmetric **`k8v4`** global quantization (`SMALLTIDE_KV_FMT=k8v4`: FP8 E4M3 keys + per-32-group asymmetric INT4 values, saving ~708 MiB at 192K / ~944 MiB at 256K). Extra serving lanes cost only **~3.7 MiB VRAM and 0 extra host RAM**. On long prompts, the pool grows dynamically by borrowing tail NVFP4 expert slots; after `SMALLTIDE_KV_IDLE_SHRINK_SECS` (default 5 min) of server idleness, blocking lanes are snapshotted into the pinned host-RAM prefix cache first and the pool shrinks back to 32K, returning all borrowed expert slots to VRAM.
6. **Zero-Idle-VRAM Streaming Vision.** Unlike static `mmproj` loaders that permanently occupy ~640 MB of VRAM, SmallTide streams Inkling-2-Mini's 636 MB vision tower directly from the checkpoint file one layer at a time during image encoding (~0.3 s for 1024×1024, ~0.8 s for 1920×1080) and immediately frees all temporary buffers (40–240 MB peak). Encoded image tokens are content-hashed into the prefix cache so follow-up turns reuse them without re-encoding.

---

## Tuning `.env`

Edit `.env` and restart `.\smalltide.cmd serve` (Windows) or `./smalltide.sh serve` (Linux). Key knobs:

| Setting | Default | What it controls |
| --- | --- | --- |
| `SMALLTIDE_ENGINE` | `inkling2` | Engine selection: `inkling2` (default), `qwen4`, or `auto` (detects model type from `SMALLTIDE_MODEL_DIR/config.json`). |
| `SMALLTIDE_MAX_CTX` / `SMALLTIDE_KV_TOKENS` | `196608` *(headless)* / `131072` *(monitor)* | *(Inkling-2)* Context length & unified paged KV pool ceiling across all lanes (`192K` headless default, up to `262144` / 256K; `128K` on display GPU). *(Qwen4 uses `SMALLTIDE_MAX_SEQ`, up to `1048576` / 1M.)* |
| `SMALLTIDE_QWEN4_DENSE` / `SMALLTIDE_QWEN4_LM_HEAD` | `fp8` / `fp8` | *(Qwen4)* Dense & `lm_head` precision: `fp8` (`2.18 GiB`, recommended on 16 GB cards) or `bf16` (`4.49 GiB`, exact native checkpoint weights). |
| `SMALLTIDE_EXPERT_VRAM_MB` / `SMALLTIDE_EXPERT_RAM_MB` / `SMALLTIDE_PLE_RAM_MB` | `0` / `4096` / `64` | *(Qwen4)* TideLM Tier-0 VRAM expert cap (`0` = auto-fill remaining VRAM), Tier-1 warm RAM expert cap (`0` = off when 100% VRAM resident), and hot-row RAM LRU for the zero-copy NVMe PLE n-gram table. |
| `SMALLTIDE_TEMPERATURE` | `1.0` *(Qwen4)* / `0.6` *(Inkling-2)* | Default sampling temperature when a request omits `temperature`. |
| `SMALLTIDE_KV_INITIAL_TOKENS` / `SMALLTIDE_KV_IDLE_SHRINK_SECS` | `32768` / `300` | Elastic KV starting size in VRAM and idle timeout (seconds, `0` = off) before offloading expanded lanes to RAM prefix cache and shrinking back to baseline. |
| `SMALLTIDE_KV_FMT` | `k8v4` | Global KV format: `k8v4` (FP8 keys + Q4 values, saves ~708 MiB @ 192K / ~944 MiB @ 256K) or `fp8` (full FP8 K/V). |
| `SMALLTIDE_DENSE_FMT` | `fp8` | Dense weight precision (attention projections, loop controllers, `unembed`): `fp8` (~1.10 GiB VRAM; recommended on 16 GB) or `bf16` (~2.15 GiB, exact native checkpoint weights for 32 GB R9700 / parity evals). |
| `SMALLTIDE_LANES` | `4` | Concurrent serving lanes (all lanes share the unified paged KV pool; each extra lane costs only ~3.7 MiB VRAM and 0 extra host RAM). |
| `SMALLTIDE_RESCUE_MODE` | `threshold` | `threshold` (balanced), `exact` (copy every miss, bit-exact MoE), or `disabled` (fastest, skip inline misses). |
| `SMALLTIDE_RESCUE_THRESHOLD` / `..._CORE` | `0.07` / `0.07` | Routing-weight gate for inline rescues (Prelude & Coda / Loop Core). Lower gates rescue more: better fidelity, slower decode (a rescue costs about 0.7 ms). |
| `SMALLTIDE_RESCUE_MUST_THRESHOLD` | `0.25` | Missing experts at or above this routing share **always** rescue regardless of zone budgets or auto-gate (`0` = off), preventing sudden domain/language switches from dropping dominant specialist experts. |
| `SMALLTIDE_BACKEND` | `auto` | GPU backend selection: `auto` (prefers the initialized discrete GPU), `cuda` (NVIDIA), or `hip` (AMD RDNA 4). |
| `SMALLTIDE_LOOP_DETECT` | `0` | Runtime repetition loop detector (`0` = off by default since `Inkling-2-Mini-Unbound-noloop` eliminates loops in weights; set `1` if running stock `thinkingmachines/Inkling-2-Mini`). |
| `SMALLTIDE_RESCUE_BUDGET_PRELUDE` / `_CORE` / `_CODA` | `33` / `30` / `35` | Per-token inline rescue caps per architectural zone. |
| `SMALLTIDE_RESCUE_AUTO_GATE` | `1` | `1` adjusts each zone's gate while decoding so the zone uses about 80% of its rescue budget (`SMALLTIDE_RESCUE_AUTO_TARGET`): it starts at the threshold above, falls while budget is left over and rises when the zone goes over. The gate stays within `SMALLTIDE_RESCUE_AUTO_MIN`..`_MAX` (`0.03`..`0.5`). A zone with fewer misses than its budget ends at the lower bound. |
| `SMALLTIDE_PREFILL_CHUNK` | `1024` | Tokens per prefill chunk (64 to 1024). Larger chunks read a prompt faster for more scratch VRAM: 1024 costs about 80 resident experts against 256 and is almost twice as fast. |
| `SMALLTIDE_ATTN_VTILES` | `all` | Prefill attention reads value vectors decoded once per layer pass. `all` spends 256 MiB of VRAM (capped at 128K positions, ~55 resident experts; prompts past 128K fall back to on-the-fly V decode) and reads a 58K-token prompt a third faster; `local` spends 4 MiB; `0` is off. |
| `SMALLTIDE_BATCH_RESCUE` | `1` | Two requests at once are decoded as one batch; `1` rescues missing experts for the batch like a draft-verify pass, `0` skips them (faster, lower fidelity). |
| `SMALLTIDE_IDLE_HEARTBEAT_MS` | `1000` | Idle GPU heartbeat; keep it on when no monitor is plugged into the card (see below). `0` turns it off. |
| `SMALLTIDE_SPEC` | `1` | Enable (`1`) or disable (`0`) speculative decoding. |
| `SMALLTIDE_DRAFTER` | `auto` *(Inkling-2)* / `dflash2` *(Qwen4)* | Drafter backend: `dflash2`, `dspark` *(Inkling-2)*, `mtp` *(Qwen4 built-in, depth `SMALLTIDE_MTP_K`, default `3`)*, `auto`, or `none`. Set `SMALLTIDE_DFLASH2_DIR` for a custom DFlash 2 path. |
| `SMALLTIDE_VISION` / `SMALLTIDE_VISION_MAX_TOKENS` | `1` / `1536` | Image input on (`1`) or off (`0`), and the most tokens one image takes (larger images are scaled down). |
| `SMALLTIDE_RAM_PINNED_GB` | `0` | Experimental. This much of the RAM tier in page-locked memory: those experts upload to the card without a copy into the staging buffer (`2`: about 3% faster decode on a 12K-token prompt). Capped at 3; with 5 the server lost the GPU context, see [LIMITATIONS.md](LIMITATIONS.md). |
| `SMALLTIDE_RAM_GB` | `16` | Host RAM tier for non-VRAM experts. It has to hold every expert that is not on the card (about 4.8 MiB each) with room to spare; `16` holds all 3,072. Set `10` when the monitor is on the motherboard (see below). |
| `SMALLTIDE_HOST` / `SMALLTIDE_PORT` | `127.0.0.1` / `8000` | Server bind address (`0.0.0.0` to listen on all interfaces) and port. |

> **Getting maximum resident experts:** Closing VRAM-heavy desktop apps (browsers with many tabs, Creative Cloud, games, hardware-accelerated Electron apps) before launching `serve` directly increases the number of experts SmallTide can keep resident on the card. Run `.\smalltide.cmd vram-probe` (Windows) or `./smalltide.sh vram-probe` (Linux) anytime to inspect your card's current resident headroom.

To reset learned routing priors back to the bundled seed, delete `models/Inkling-2-Mini-Unbound-noloop/tide_priors.json` and restart the server.

---

## Monitor on the card or on the motherboard

Where the monitor cable goes decides how much of the 16 GB the model gets. A 4K desktop, a browser and a few Electron apps hold 3 to 5 GB of the card when the monitor is plugged into it; with the cable on the motherboard (the Ryzen's integrated graphics draws the desktop) the card holds nothing but the model.

| | Monitor on the RX 9070 XT | Monitor on the motherboard |
| --- | --- | --- |
| Resident experts (4 lanes, elastic KV from 32K, drafter on) | about 1,750–1,900 of 3,072 *(up to 128K)* | about 2,350–2,550 of 3,072 *(up to 192K, max 256K)* |
| Routing weight they cover | about 91–94% | about 98–99% |
| Desktop apps and the model | compete for VRAM: when the desktop's share grows, Windows moves part of the model to system RAM and decode drops to a quarter of its speed until the server is restarted | separate: the desktop uses system RAM through the integrated graphics |
| A rescue that stalls for more than about 2 s | Windows resets the graphics driver (`hipError_t=719`), the server exits | no driver reset was seen (nothing else asks for the card) |
| An idle card | stays awake (it draws the desktop) | is put to sleep by the driver unless the heartbeat runs: see below |
| System RAM | the desktop's graphics memory is on the card | the desktop's graphics memory comes out of system RAM (1 to 4 GB) |

**Setting it up with the monitor on the motherboard**

1. Move the cable to the motherboard's video output and **reboot**: programs keep using the graphics card they started on, so until then the desktop still sits on the 9070 XT.
2. Copy `.env.inkling2.headless.example` to `.env.headless` (`copy` on Windows / `cp` on Linux) and set `SMALLTIDE_RAM_GB=10`: the desktop now lives in system RAM too.
3. Start the server (`.\smalltide.cmd serve .env.headless` on Windows, `./smalltide.sh serve .env.headless` on Linux). The startup line should show `VRAM free: … /15.92 GiB` (the engine picks the discrete card by itself; `SMALLTIDE_HIP_DEVICE` overrides it) and a resident count well above 2,000.
4. *(Windows)* Leave `SMALLTIDE_IDLE_HEARTBEAT_MS=1000` at its default. Radeon drivers 26.5.1 and later put a card with no display to sleep about 10 seconds after its last GPU work, and Windows first moves everything in the card's memory - the whole model - into system RAM, which exhausts a 32 GB machine within seconds ([ROCm/TheRock#7221](https://github.com/ROCm/TheRock/issues/7221)). The heartbeat is a few milliseconds of GPU work once a second from the moment the server starts, loading included, and keeps the card awake. AMD reports the driver bug fixed in Adrenalin 26.9.2; that was not verified here, and 26.10.44 (build 32.0.31044.16) still has it.
5. Run one server at a time. A second one would load a second copy of the model next to the first; it now stops at once with `cannot listen on …`.

**Keeping the monitor on the RX 9070 XT (avoiding glitches and interference)**

1. Copy `.env.inkling2.monitor.example` to `.env.monitor` and launch with `.\smalltide.cmd serve .env.monitor` (Windows) or `./smalltide.sh serve .env.monitor` (Linux). It uses elastic 128K KV starting at 32K (`SMALLTIDE_KV_INITIAL_TOKENS=32768`), `SMALLTIDE_PREFILL_CHUNK=512`, and `SMALLTIDE_ATTN_VTILES=local` to reclaim VRAM for resident experts while leaving headroom for the desktop. (Use `.env.inkling2.headless.example` → `.env.headless` for elastic 192K — extendable up to 256K — when the monitor is on the motherboard.)
2. *(Windows)* **Move your browser / chat client to integrated graphics** if your CPU has an iGPU. Running Edge/Chromium on the 9070 XT alongside HIP compute can cause AMD D3D11/MPO speckled tile glitches inside browser windows and lowers decode tok/s because every streamed token repaints on the same GPU:
   - Open **Windows Settings → System → Display → Graphics**.
   - Select your browser or chat app. If it is not in the list, click **Add desktop app** (or **Browse**) and pick its `.exe` — for Microsoft Edge, `C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe`.
   - Set **GPU preference** to **Power saving** (integrated graphics).
   - Fully close the app (for Edge, close background `msedge.exe` processes in Task Manager or turn off *Startup boost*) and reopen it. Verify in `edge://gpu` that `GL_RENDERER` shows your integrated GPU instead of the RX 9070 XT.
   - *(Without an iGPU, turn off **Use graphics acceleration when available** in browser settings, or switch `edge://flags/#use-angle` from `Default` to `OpenGL` / `D3D9`.)*
3. Closing other VRAM-heavy apps before starting the server buys additional resident experts.

---

## Benchmarking

With the server running in another terminal (`.\smalltide.cmd serve` on Windows, `./smalltide.sh serve` on Linux; requires Python 3, standard library only):

```powershell
# Windows (PowerShell):
.\smalltide.cmd bench --workload prose --runs 3 --out results\prose.json
# every workload: prose, code, edit, random (--isl 8192), angry-birds, mario
foreach ($w in "prose","code","edit","random","angry-birds","mario") { .\smalltide.cmd bench --workload $w --out "results\$w.json" }
```

```bash
# Linux:
./smalltide.sh bench --workload prose --runs 3 --out results/prose.json
```

Each run prints decode speed, TTFT, skipped routing weight, inline rescues/token, VRAM hit rates by zone and disk reads; `--out` writes the summary JSON, and the one-shot games are saved to `results/oneshots/`.

### Top-1 agreement with the full model

Adaptive expert loading skips low-weight experts that are not on the card (see [LIMITATIONS.md](LIMITATIONS.md)). `bench/agreement.py` measures how often that changes the most likely next token. A reference pass runs every routed expert (`SMALLTIDE_RESCUE_MODE=exact`, `SMALLTIDE_SPEC=0`) and saves its greedy tokens. A second pass with your settings is fed those tokens one position at a time, and its own top choice is compared with the reference's at each position, once through draft-verify passes (the path speculative decoding uses) and once through single-token steps.

Stop the server first (the test needs the card to itself):

```bash
python3 bench/agreement.py                                            # 4 workloads x 3 prompts x 1,024 tokens, about 12 minutes
python3 bench/agreement.py --workloads prose code --runs 1 --tokens 256   # about 2 minutes
```

The results are in [Measured Performance](#measured-performance-rx-9070-xt-16-gb-windows-11).

---

## Building from Source

Only needed if you want to modify the Rust engine or CUDA/HIP kernels, or choose specific GPU kernel targets (`SMALLTIDE_CUDA_ARCH`, default `sm_120,sm_89,sm_86,sm_80`; `SMALLTIDE_HIP_ARCH`, default `gfx1201,gfx1200`):

- **NVIDIA CUDA prerequisites (Windows & Linux):** [Rust](https://rustup.rs/) + **NVIDIA CUDA Toolkit 12.8+** (`nvcc`, auto-detected via `SMALLTIDE_NVCC`, `CUDA_PATH`, or standard install paths; on Windows, MSVC Build Tools `cl.exe` is auto-detected via `vswhere.exe`).
- **AMD ROCm HIP prerequisites:** [Rust](https://rustup.rs/) + **AMD ROCm HIP SDK** (`hipcc`, auto-detected via `SMALLTIDE_HIPCC`, `ROCM_PATH` / `HIP_PATH`, or standard install paths).

```powershell
# Windows:
git clone https://github.com/raspy135/SmallTide.git
cd SmallTide
.\smalltide.cmd build
.\smalltide.cmd setup
.\smalltide.cmd serve .env.inkling2.cuda-16gb-monitor   # or .env.qwen4.rtx-pro-6000 / .env.inkling2.headless

# Standalone Windows release zip (for GitHub Releases):
powershell -ExecutionPolicy Bypass -File .\scripts\package-release.ps1 -Backend cuda
powershell -ExecutionPolicy Bypass -File .\scripts\package-release.ps1 -Backend hip
```

```bash
# Linux:
git clone https://github.com/raspy135/SmallTide.git
cd SmallTide
./smalltide.sh build      # or: scripts/build.sh --test
./smalltide.sh setup
./smalltide.sh serve

# Standalone Linux release tarball (still requires libamdhip64.so on the target host):
scripts/package-release.sh
```

---

## Linux Notes

Windows and Linux share the same engine and HIP kernels; only the platform layer differs (expert reads use `O_DIRECT`, the HIP runtime is `libamdhip64.so`), and `smalltide.sh` replaces `smalltide.cmd` / `smalltide.ps1` with the same commands and `.env` files.

**Status:** tested on an RX 9070 XT (Fedora, ROCm HIP runtime 7.1, monitor on the card). GitHub Actions workflows build both the Linux release bundle (`.github/workflows/linux-build.yml`) and the turnkey ROCm container (`.github/workflows/container.yml`, see [docker/README.md](docker/README.md)).

**Differences from Windows:**

- **VRAM budget:** there is no DXGI on Linux, so `SMALLTIDE_POOL_BUDGET=resident` reads the `amdgpu` driver's device-wide VRAM counters (`/sys/class/drm/card*/device/mem_info_vram_used` / `_total`). They include the desktop's share, which HIP's own free-memory figure leaves out (about 1.2 GiB on the test machine), so the pools are sized to what is really free and shrunk again once the engine buffers exist. With the monitor on the card, the RX 9070 XT kept about 2,450 of 3,072 experts resident with `.env.monitor`, all at VRAM speed. The templates' `SMALLTIDE_RESIDENT_MARGIN_MB` / `SMALLTIDE_RESIDENT_TAIL_MB` are tuned for Windows; on Linux, `256` / `128` kept image input working and gave about 2,490 experts.
- **btrfs:** reads of compressed btrfs files go through the page cache even with `O_DIRECT`. `scripts/download_inkling2.sh` turns compression off on the model directories before downloading; for a directory you create yourself, run `btrfs property set <dir> compression none` before copying the model into it.
- **Server address:** all `.env` templates and `auto-profile` default to `SMALLTIDE_HOST=127.0.0.1` (local-only; the Docker/Podman setup likewise publishes `127.0.0.1:8000` by default). Set `SMALLTIDE_HOST=0.0.0.0` (or `SMALLTIDE_BIND=0.0.0.0` for Docker) only if you intend to expose the server on your LAN.
- **Release bundle & container:** `scripts/package-release.sh` builds `dist/smalltide-v<version>-linux-x64-<arch>.tar.gz` (needs the host ROCm HIP runtime). For a zero-ROCm-install setup, see [docker/README.md](docker/README.md).

See [LIMITATIONS.md](LIMITATIONS.md) for known constraints, [CREDITS.md](CREDITS.md) for attributions, and [docs/PROGRESS.md](docs/PROGRESS.md) for engineering notes.

## License

Repository code is [MIT-licensed](LICENSE). Inkling-2-Mini model weights are governed by [Thinking Machines' license](https://huggingface.co/thinkingmachines/Inkling-2-Mini); Qwen4-35B-A3B and [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) are Apache-2.0 licensed.
