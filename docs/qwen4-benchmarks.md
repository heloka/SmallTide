# Qwen4-35B-A3B Reasoning Benchmarks (16 GB-Exact `NVFP4 + FP8` vs. Reference)

End-to-end reasoning benchmark results for **SmallTide** running **`Qwen4-35B-A3B-NVFP4`** (`SMALLTIDE_QWEN4_DENSE=fp8`, `SMALLTIDE_QWEN4_LM_HEAD=fp8`, DFlash 2) with SmallTide's **phase-aware sampling** (`temperature=0.9` inside `<think>` for loop-free reasoning, `temperature=0.6` after `</think>` for clean answers, `top_p=0.95`, `top_k=20`).

> **Why these scores apply directly to 16 GB (and 12 GB) GPUs:**  
> As verified in the [Qwen4 Quality & VRAM Scaling Study](qwen4-vram-quality-scaling.md), SmallTide's TideLM 3-tier paging with Tier-1 Pinned RAM (`6–7 GB` RAM on 16 GB GPUs; `11 GB` RAM on 12 GB GPUs) produces **bit-identical output logits** (`0.00%` skipped experts, `PPL 3.267` vs. `3.265` FP8+BF16 ref) to 100%-resident `NVFP4 + FP8 dense + FP8 lm_head`.

---

## Summary (`NVFP4 + FP8 dense + FP8 lm_head`, Phase-Aware `0.9 / 0.6`)

| Benchmark | SmallTide 16 GB-Exact (`NVFP4 + FP8`) | Reference / Official | Answered | Loops (T / S) | Avg Comp Tok |
|---|---:|---|---:|---:|---:|
| **GPQA Diamond (`N=198`, `64K` cap)** | **87.88% (`174/198`)** | **`86.9%`** *(Alibaba official BF16)* | `196/198` (`88.8%` on answered) | **0/198** (`0 / 0`) | `7,239` |
| **AIME 2024 (`N=30`, `32K` cap)** | **93.33% (`28/30`)** | **`90.00%`** *(SmallTide `37 GiB` FP8+BF16 Ref)* | `28/30` (`100.0%` on answered) | **0/30** (`0 / 0`) | `9,807` |

Across all **228** PhD science and Olympiad math problems combined: **`0/228` loops** and **`202/224` (`90.2%`)** accuracy on completed answers.

---

## 1. GPQA Diamond (`N=198`) — Effect of Phase-Aware Sampling & Token Budget

| Model & Sampling | Max Tokens | Accuracy | Answered | Acc on Answered | Hit Cap | Loops |
|---|---:|---:|---:|---:|---:|---:|
| **Alibaba Official `Qwen4-35B-A3B` (BF16)** | — | **86.9%** | — | — | — | — |
| **SmallTide `NVFP4` + `FP8` dense/head (`think=0.9 / ans=0.6`)** | `65,536` | **87.88% (`174/198`)** | `196/198` | `88.8%` | `2` | **0/198** |
| SmallTide `NVFP4` + `FP8` dense + `BF16` head (`think=0.9 / ans=0.6`) | `16,384` | **80.30% (`159/198`)** | `172/198` | `92.4%` | `26` | **0/198** |
| SmallTide `NVFP4` + `FP8` dense + `BF16` head (flat `temp=0.7`) | `16,384` | `76.77%` (`152/198`) | `165/198` | `92.1%` | `33` | **0/198** |

- At a fixed `16,384`-token budget, switching from flat `0.7` to phase-aware **`0.9` think / `0.6` answer** reduced length stalls by **21%** (`33 → 26`) and converted all `7` newly completed questions into correct answers (**`+3.53%`**), while keeping multilingual/Japanese answers clean at `0.6`.
- Raising the generation budget to **`65,536`** (matching standard reasoning-model eval budgets) allowed `196/198` questions to complete, reaching **`87.88%` (`174/198`)** with `0` loops on the exact 16 GB `NVFP4 + FP8` precision.

---

## 2. AIME 2024 (`N=30`, `32K` Cap) — 16 GB `NVFP4 + FP8` vs. 37 GiB `FP8 + BF16` Reference

| Config | VRAM Class | Score | Answered | Acc on Answered | Loops | Avg Comp Tok | Wall Time (8 lanes) |
|---|---|---:|---:|---:|---:|---:|---:|
| **SmallTide `NVFP4` + `FP8` dense + `FP8` `lm_head`** | **16 GB-exact** | **93.33% (`28/30`)** | `28/30` | **100.0% (`28/28`)** | **0/30** | `9,807` | **14m 30s** |
| **SmallTide `FP8` + `BF16` dense + `BF16` `lm_head`** | **48–96 GB Ref (`36.92 GiB`)** | **90.00% (`27/30`)** | `28/30` | `96.4%` (`27/28`) | **0/30** | `8,229` | `16m 49s` |

- Both precisions stalled on the exact same two hardest problems at `32,768` tokens, had **`0/60` loops**, and scored **`55/56` (`98.2%`)** on answered problems — confirming zero math/reasoning degradation from `NVFP4 + FP8` compared to the full `36.92 GiB` `FP8 + BF16` reference.

---

## Methodology

- **Datasets:** Standard `gpqa_diamond` (`N=198`, 4-choice PhD physics/chemistry/biology) and `HuggingFaceH4/aime_2024` (`N=30`, integer `0–999`).
- **Sampling:** Single-shot (`pass@1`), `reasoning_effort="high"`, `temperature=0.6`, `thinking_temperature=0.9`, `top_p=0.95`, `top_k=20`, `SMALLTIDE_DRAFTER=dflash2`.
- **Hardware:** NVIDIA RTX PRO 6000 Blackwell (96 GB, CUDA, `8` concurrent lanes), evaluating the exact `NVFP4 + FP8 dense + FP8 lm_head` arithmetic used by SmallTide's 16 GB profiles (`0.00%` paging drift with Tier-1 Pinned RAM per [qwen4-vram-quality-scaling.md](qwen4-vram-quality-scaling.md)).
