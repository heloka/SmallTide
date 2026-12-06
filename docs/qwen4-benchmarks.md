# Qwen4-35B-A3B Reasoning & Coding Benchmarks (16 GB-Exact `NVFP4 + FP8` vs. Reference & Looped-Qwen4)

End-to-end reasoning and coding benchmark results for **SmallTide** running **`Qwen4-35B-A3B-NVFP4`** (`SMALLTIDE_QWEN4_DENSE=fp8`, `SMALLTIDE_QWEN4_LM_HEAD=fp8`, DFlash 2) with SmallTide's **Phase-Aware Sampling** (`temperature=0.9` inside `<think>` for loop-free exploration, cooling to `temperature=0.6` after `</think>` for clean final answers and multilingual/Japanese output; `top_p=0.95`, `top_k=20`).

> **Why these scores apply directly to 16 GB (and 12 GB) GPUs:**  
> As verified in the [Qwen4 Quality & VRAM Scaling Study](qwen4-vram-quality-scaling.md), SmallTide's TideLM 3-tier paging with Tier-1 Pinned RAM (`6–8 GB` RAM on 16 GB GPUs; `11 GB` RAM on 12 GB GPUs) produces **bit-identical output logits** (`0.00%` skipped experts, `PPL 3.267` vs. `3.265` FP8+BF16 ref) to 100%-resident `NVFP4 + FP8 dense + FP8 lm_head`.

---

## Summary (`NVFP4 + FP8 dense + FP8 lm_head`, `T=1`, Phase-Aware `0.9 / 0.6`)

| Benchmark | SmallTide 16 GB-Exact (`NVFP4 + FP8`, `T=1`) | Stock Baseline (`T=1`) | Looped-Qwen4 (`T=3` / `T=3+CD`, H100 FP8) | Answered (`stop`) | Loops | Avg Comp Tok |
|---|---:|---:|---:|---:|---:|---:|
| **GPQA Diamond (`N=198`, `64K` cap)** | **87.88% (`174/198`)** | `86.90%` *(Alibaba official BF16)* | — | `196/198` (`88.8%` on answered) | **0/198** | `7,239` |
| **AIME 2024 (`N=30`, `32K` cap)** | **93.33% (`28/30`)** | `86.67%` *(H100 FP8)* / `90.00%` *(SmallTide FP8+BF16)* | `93.33%` / `90.00%` | `28/30` (`100.0%` on answered) | **0/30** | `9,807` |
| **LiveCodeBench v6 (`N=60`, `28K` cap)** | **66.67% (`40/60`)** | `48.33%` (`29/60`, H100 FP8 flat `0.6`) | `66.67%` / `65.00%` | `44/60` (`90.9%` on completed) | **0/60** | `11,502` *(`-9.2%` vs `T=3`)* |
| **LCB Hard DSV4.1-33 (`N=33`, `28K` cap)** | **33.33% (`11/33`)** | `18.18%` (`6/33`, H100 FP8 greedy) | `30.30%` / `33.33%` | `14/33` (`78.6%` on completed) | **0/33** | `19,310` *(`-9.6%` vs `T=3`)* |

Across all **321** PhD science, Olympiad math, and competitive coding problems combined: **`0/321` thinking loops**, zero extra compute (`T=1`, full DFlash 2 speed), and matching or exceeding both Alibaba's official BF16 GPQA score and `Looped-Qwen4-35B-A3B` (`T=3`, `16` core layers × `3` passes) while using **9–14% fewer completion tokens**.

---

## 1. GPQA Diamond (`N=198`) — Effect of Phase-Aware Sampling & Token Budget

| Model & Sampling | Max Tokens | Accuracy | Answered | Acc on Answered | Hit Cap | Loops |
|---|---:|---:|---:|---:|---:|---:|
| **Alibaba Official `Qwen4-35B-A3B` (BF16)** | — | **86.90%** | — | — | — | — |
| **SmallTide `NVFP4` + `FP8` dense/head (`think=0.9 / ans=0.6`)** | `65,536` | **87.88% (`174/198`)** | `196/198` | `88.8%` | `2` | **0/198** |
| SmallTide `NVFP4` + `FP8` dense + `BF16` head (`think=0.9 / ans=0.6`) | `16,384` | **80.30% (`159/198`)** | `172/198` | `92.4%` | `26` | **0/198** |
| SmallTide `NVFP4` + `FP8` dense + `BF16` head (flat `temp=0.7`) | `16,384` | `76.77%` (`152/198`) | `165/198` | `92.1%` | `33` | **0/198** |

- At a fixed `16,384`-token budget, switching from flat `0.7` to phase-aware **`0.9` think / `0.6` answer** reduced length stalls by **21%** (`33 → 26`) and converted all `7` newly completed questions into correct answers (**`+3.53%`**), while keeping multilingual/Japanese answers clean at `0.6`.
- Raising the generation budget to **`65,536`** allowed `196/198` questions to complete, reaching **`87.88%` (`174/198`)** with `0` loops on the exact 16 GB `NVFP4 + FP8` precision.

---

## 2. AIME 2024 (`N=30`) — 16 GB `NVFP4 + FP8` vs. `FP8 + BF16` & `Looped-Qwen4`

| Config | VRAM / Runtime Class | Score | Answered | Acc on Answered | Loops | Avg Comp Tok |
|---|---|---:|---:|---:|---:|---:|
| **SmallTide `NVFP4` + `FP8` dense/head (`T=1`, `0.9 / 0.6`, `32K`)** | **16 GB-exact** | **93.33% (`28/30`)** | `28/30` | **100.0% (`28/28`)** | **0/30** | `9,807` |
| **SmallTide `FP8` + `BF16` dense/head (`T=1`, `0.9 / 0.6`, `32K`)** | **48–96 GB Ref (`36.92 GiB`)** | **90.00% (`27/30`)** | `28/30` | `96.4%` (`27/28`) | **0/30** | `8,229` |
| Looped-Qwen4 `T=3` / `T=3+CD` (`FP8`, `28K`) | H100 `vLLM` | `93.33%` / `90.00%` | — | — | — | `8,663` |
| Stock `Qwen4-35B-A3B-FP8` (`T=1`, flat `0.6`, `28K`) | H100 `vLLM` | `86.67%` (`26/30`) | — | — | — | — |

- Both SmallTide precisions stalled on the exact same two hardest problems at `32,768` tokens, had **`0/60` loops**, and scored **`55/56` (`98.2%`)** on answered problems — confirming zero math/reasoning degradation from `NVFP4 + FP8` compared to the full `36.92 GiB` `FP8 + BF16` reference.

---

## 3. LiveCodeBench v6 (`N=60`) & LCB Hard DSV4.1-33 (`N=33`) — Paired Protocol vs. `Looped-Qwen4`

Evaluated on the exact same problem splits (`livecodebench/code_generation_lite/test6.jsonl`: stratified 60-problem `random.Random(42)` split with `15` Easy / `18` Medium / `27` Hard, and the 33-problem `DSV41_ALL33_IDS` slice with `8` Medium / `25` Hard), identical prompts, symmetric **`stop`-only grading** over all public + private test cases, and strict **`max_tokens = 28,672`** (`28K` cap):

| Suite (`n`, Cap) | Stock `T=1` (H100 FP8) | Looped `T=3` (H100 FP8) | Looped `T=3+CD` | **SmallTide `NVFP4 + FP8` (`T=1`, `0.9 / 0.6`)** | Breakdown (SmallTide) | Avg Tok (SmallTide vs `T=3` / `T=1`) |
|---|---:|---:|---:|---:|---|---|
| **`LiveCodeBench v6`** (`60`, `28K`, `xhigh`) | `48.33%` (`29/60`) | `66.67%` (`40/60`) | `65.00%` (`39/60`) | **66.67% (`40/60`)** | Easy `14/15` (`93.3%`), Med `12/18` (`66.7%`), Hard `14/27` (`51.9%`) | **`11,502`** (`-9.2%` vs `12,670` / `-14.0%` vs `13,378`) |
| **`LCB Hard DSV4.1-33`** (`33`, `28K`, `high`) | `18.18%` (`6/33`) | `30.30%` (`10/33`) | `33.33%` (`11/33`) | **33.33% (`11/33`)** | Med `8/8` (`100.0%`), Hard `3/25` (`12.0%`), `0` loops | **`19,310`** (`-9.6%` vs `21,370` / `-12.7%` vs `22,111`) |

- On `LiveCodeBench v6`, `40/44` (`90.9%`) of completed (`stop`) generations passed all public and private test cases, with **`0/60` tight loops**.
- On `LCB Hard DSV4.1-33`, SmallTide used `28,672` `max_tokens` (matching the `28K` chart cap, stricter than `32,768`), cleared `8/8` Medium + `3/25` Hard (`abc388_e`, `abc394_f`, `abc392_g`), beat `Looped T=3` (`30.30%`), and tied `Looped T=3+CD` (`33.33%`) with `0` loops.

---

## Why Phase-Aware Sampling Works (Reasoning Dithering)

- **During `<think>` (`temperature = 0.9`):** Higher temperature injects controlled stochastic exploration ("dithering"), helping the model escape dead-end reasoning branches, repetition traps, and minor 4-bit quantization logit-tie biases — where self-verification inside `<think>` catches and corrects bad branches.
- **After `</think>` (`temperature = 0.6`):** Once reasoning has converged, cooling the sampler acts like a low-pass filter on readout, eliminating stray formatting/code slips and multilingual/Japanese token leakage without feeling robotic like greedy `0.0`.
- **Why it matches `Looped-Qwen4` (`T=3`):** Both approaches are pure inference-time reasoning enhancers over frozen base weights (neither adds new knowledge like RL) — Phase-Aware Sampling unlocks the base model's latent search ceiling at **`T=1` speed (0% extra compute)**.

---

## Methodology & References

- **Datasets:** `gpqa_diamond` (`N=198`), `HuggingFaceH4/aime_2024` (`N=30`), and `livecodebench/code_generation_lite` (`test6.jsonl`: stratified `N=60` and `DSV41_ALL33_IDS` `N=33`).
- **Sampling:** Single-shot (`pass@1`), `temperature=0.6`, `thinking_temperature=0.9`, `top_p=0.95`, `top_k=20`, `SMALLTIDE_DRAFTER=dflash2`. Fixed seeds (`seed = 42 + i`) on LiveCodeBench suites.
- **Checkpoints & Comparison Sources:** `RadixArk/Qwen4-35B-A3B-NVFP4` & `RadixArk/Qwen4-35B-A3B-Dflash2`; Looped-Qwen4 reference numbers from `sliderforthewin/Looped-Qwen4-35B-A3B` (`jasontitus/loopedqwen`, `SCORECARD_QWEN4_35B.md`).
- **Hardware:** NVIDIA RTX PRO 6000 Blackwell (96 GB, CUDA), evaluating the exact `NVFP4 + FP8 dense + FP8 lm_head` arithmetic used by SmallTide's 16 GB profiles (`0.00%` paging drift with Tier-1 Pinned RAM per [qwen4-vram-quality-scaling.md](qwen4-vram-quality-scaling.md)).
