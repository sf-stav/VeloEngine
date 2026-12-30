<p align="center">
  <img src="assets/veloengine_logo.png" alt="VeloEngine" width="480">
</p>

# VeloEngine

**A from-scratch Rust + CUDA inference engine for NVIDIA Blackwell (`sm_121` GB10 / DGX Spark clusters up to `TP=8` over Velo-Fabric, plus `PREVIEW - BETA` discrete `x86_64` Intel / AMD hosts with NVIDIA RTX / RTX PRO Blackwell `sm_120f` GPUs).**

One unified binary (`velo_inference`) serves dense, sparse MoE, hybrid GatedDeltaNet / KDA / Mamba-2 + MLA / QSA, Engram-augmented, and multimodal vision-language models from `VeloQ2` / `VeloQ1` (`Asym-TFQ5` + `CHALICE-NVFP4`), stock `NVFP4` / `FP8` / `MXFP4` / `BF16`, rotated ternary `H1024 Q2`, and `EXL3` packs — with lossless `temperature > 0` speculative decoding (`DWarp`, `DFlash2`, `LiteTree`, `DSpark`, `Eagle3`, `MTP`), `SealKV` / lazy `VMM` KV pools, `32`-lane concurrency, and an OpenAI-compatible HTTP API.

---

## Quickstart (`v0.9.0`)

**Website & docs:** **[veloengine.ai](https://veloengine.ai)** — quickstart, guides, live docs, and **[full performance benchmarks](https://veloengine.ai/bench/)**.

**One-line binary installer** (auto-detects **`aarch64` Linux GB10** vs **`x86_64` Linux RTX / RTX PRO Blackwell `PREVIEW - BETA`**; no build, no root, and zero system CUDA 13 install required on `x86_64` R580+ hosts):

```sh
curl -fsSL https://raw.githubusercontent.com/sf-stav/VeloEngine/main/install.sh | sh
```

Then serve a model (upgrade in place later on either architecture with `velo_inference --update`):

```sh
velo_inference --server --host 0.0.0.0 --port 9000 --model-dir <local-dir-or-hf-repo-id>
```

`--model-dir` (along with `--draft-dir` and `--engram-dir`) accepts a local folder or a cached Hugging Face `org/repo` ID. Full step-by-step walkthroughs per model family are in the **[usage guides](docs/usage-guides/BEST_WAYS_TO_RUN.md)**.

---

## PREVIEW - BETA Features in `v0.9.0`

`v0.9.0` introduces the **PREVIEW - BETA** NVIDIA RTX / RTX PRO Blackwell support alongside four new model families and universal `VeloQ2` / `VeloQ1` upgrades. A **PREVIEW - BETA** Cognitive Runtime (`--cognitive-anti-spin`, `--cognitive-max-think`, `--cognitive-lookup`) is also available — see [docs/COGNITIVE_PREVIEW.md](docs/COGNITIVE_PREVIEW.md).

### NVIDIA RTX / RTX PRO Blackwell Support (`x86_64-sm120f`, PCIe `TP=1/2/4`, Tiered MoE Streaming) — `PREVIEW - BETA`
The unified `sm_120f` kernel suite now runs natively on discrete `x86_64` Linux Blackwell GPUs (`RTX PRO 6000 96 GB`, `RTX 5090 32 GB`, `RTX PRO 4000 24 GB`, `RTX 5080 16 GB`, `RTX 5070/5060`) with single-host PCIe Tensor Parallelism (`ipc-p2p` BAR1 `7.5 µs` / `ipc-shm`, no NCCL/NVLink), zero-copy Host-DDR5 PLE offload (`0 B` VRAM PLE), and **`13/13` Tiered MoE Expert Streaming (`--expert-tier auto`)**:
- **`1× RTX 5090 (32 GB)`:** **`518–578` med / `664 tok/s` peak** Code, **`1,217 tok/s` `c=16`** (`0%` CV), `192K` cold prefill in `14.51 s` (`Qwen4-35B-A3B-VeloQ2-4.00bpw`); also runs the **`154 GiB` `Inkling-2-Small-VeloQ1-2.00bpw` (`4.8×` VRAM!)** solo at **`15.5 tok/s` Code** (`0.00 GB` NVMe decode reads via L2 Pinned DDR5)!
- **`2× RTX 5090 (32 GB, TP=2)`:** **`1,519 tok/s` aggregate at `c=32`** (`256K` ctx) · **`2× RTX PRO 6000 (96 GB, TP=2)`:** **`518–577 tok/s`** Qwen4 Code and **`182–252 tok/s` Code (`432 tok/s` `c=3`, `244.6K` prefill)** on `154 GiB` `Inkling-2-Small`!
- **`2× RTX PRO 4000 (24 GB, TP=2)`:** `266–451 tok/s` Code (`192K` clean) · **`2× RTX 5080 (16 GB, TP=2)`:** `280–377 tok/s` Code (`567 tok/s` `c=4`).
- **Read the overview, benchmarks & test instructions:** **[Overview & GPU Matrix](docs/RTX_BLACKWELL_PREVIEW_OVERVIEW.md)** · **[4-SKU Performance Report](docs/RTX_BLACKWELL_PERFORMANCE_PREVIEW.md)** · **[TP=1/2/4 & Tiered MoE Setup Guide](docs/RTX_BLACKWELL_TP_SETUP_PREVIEW.md)**

---

## Supported models & performance (`v0.9.0`)

All numbers below are **directly measured** on NVIDIA GB10 clusters (DGX Spark, 128 GB unified LPDDR5x, Velo-Fabric 200GbE RoCEv2; RTX Blackwell numbers noted in `docs/RTX_BLACKWELL_PERFORMANCE_PREVIEW.md`). Full per-topology tables & public Hugging Face links: **[docs/usage-guides/BEST_WAYS_TO_RUN.md](docs/usage-guides/BEST_WAYS_TO_RUN.md)**.

| Model | Recommended Public Pack (+ Drafter) | Decode (`T=0` / Sampled `T>0`) | Long-Ctx Prefill / Decode | Multi-User (`sust / e2e`) | Topologies |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **GLM-5.3-Flash** | `VeloQ1-2.25bpw` (`97.6 GiB`, fits 1× GB10) / `EXL3` / Stock `BF16` + `DFlash2-LiteTree` | `41.8` (`TP=1`) / **`150.7` (`T=0.6`) · `117.5` (`T=1.0`) · `155.0` (`T=0.0`, `TP=8`)** tok/s | `256K` Sieve FP8 FlashMLA · `8.4 s` warm boot | `32` lanes | TP=1–8 |
| **GLM-5.3** (744B-A40B non-Flash) | `EXL3-K4-MC` (`~367 GiB`) / Stock `BF16` + `DFlash2` | — | — | — | TP=4–8 |
| **Tencent Hy4-flash** | `VeloQ1-3.35bpw-Quality` (`70.6 GiB`) / `2.00bpw-Speed` (`47.0 GiB`) + Bundled 5L `DFly2` `DWarp` | `39.1` (`TP=1` `T=0.7`) / **`63.5` Code (`TP=2` `T=0.7`)** tok/s | `320K` ctx + 4L External Engram + `1.77 s` 1024p ViT | `c=4`: `70.5` · `c=8`: **`76.0` (`TP=2`)** | TP=1–8 |
| **Mistral NemoChonk-Nano-95B** | `Nano-95B` (`MXFP4`) + `DWarp-v25` | `59.9` C (`TP=1`) / **`136.9` 16K (`TP=4` `T=1.0`)** tok/s | Hybrid GDP-J3 + DSA + Latent-MoE + 30L Pixtral ViT | `c=32`: **`640.9` (`TP=4`)** · `576.7` (`TP=2`) · `331.2` (`TP=1`) | TP=1–8 |
| **Mistral NemoChonk-Flash-422B** | `Flash-422B-Pruned-MXFP4` (`206.5 GiB`) | — | — | — | TP=2–8 |
| **Meta Muse-Glimmer-1.5-30B** | `NVFP4` (`17 GiB`) / `BF16` (`BF12`) + Official 5L `DFlash2` Assistant + 50L Image/Video ViT | `103–110` Math · `61–75` C (`TP=1`) / **`184.5` Math · `118.1` C (`TP=2`)** tok/s | `256K`–`1M` ctx + image & video ViT | `c=8`: **`241–250` (`TP=2`)** · `32` lanes | TP=1–8 + RTX |
| **Qwen4-35B-A3B** | **`VeloQ2-4.00bpw`** / `4.50bpw-bf16ple` / `VeloQ1-2.26bpw` / `Asym-TFQ5` / `FP8` / `BF16` + `DWarp-v2-VeloQ2-PQD` | **`107–149` (`TP=1`) · `232` C (`TP=2`) · `235–304` (`TP=8` `T=1.0`)** · **RTX 5090: `518–664`** tok/s | 250K PF `97.7 s` (`2,522`/s, NIAH PASS) · `1M` SealKV · RTX `16.9K`/s (64K) | `c=8`: `444–491` (GB10 `TP=8`) · **RTX `TP=2` `c=32`: `1,519`** | TP=1–8 + RTX |
| **DeepSeek-V4.1-Flash (`1214` & `1017`)** | **`1214-VeloQ1-2.50bpw`** / `1017-EXL3-2.9bpw-Engram` / Stock `FP8/MXFP4` | `141.5` / **`149.3`** (`TP=8`) · **Solo `TP=1` Tiered: `8.0` C** tok/s | `6,864` / `51.4` (24K) · `5,485` / `81.6` (128K) · `1M` ctx | `c=8`: `313.4 / 253.9` · Solo `TP=1` `c=32`: `56.1` | TP=1–8 |
| **Gemma 4 31B** (Dense) | **`31B-VeloQ1-7.83bpw`** (Gold-BF16 Attn/ViT) / `RedHatAI NVFP4` / `EXL3` + `DFlash` | **`120.9` / `99.6`** (`73.7` `TP=4` VeloQ1) tok/s | `2,803` / `58.9` (128K) | `c=8`: **`579.7`** | TP=1–8 |
| **Gemma 4 26B-A4B** (MoE) | `RedHatAI NVFP4` + `DFlash` | **`240.1` / `178.2`** tok/s | `12,308` / `193.7` (8K) | `c=8`: **`1,106.5`** | TP=1–8 |
| **MiniCPM5-15B-A2.5B** | **`VeloQ1-4.00bpw`** (`KL=0.0237`) / `Asym-TFQ5-3.00bpw` + `DotH-DWarp-v1` | **`612.3–682`** / **`368.7–621`** (`TP=8`) · `357` (`TP=1`) tok/s | `2,093` (33K NIAH PASS) · `512K` SealKV | `c=32`: **`2,351.2` agg (`DP2×TP4`)** · `2,341` (`DP4×TP2`) | TP=1–8 + Pool |
| **Inkling-2-Small** (`154`–`393 GB`) | **`VeloQ1-2.00bpw` (`154 GiB`)** / Stock NVFP4 + Bundled 5L/8-tap MTP | `94.6` / `88.3` (`115.7` math, GB10 `TP=8`) · **RTX PRO 6000 `TP=2`: `182–252`** · **1× 5090: `15.5`** tok/s | `2,440` PF (32K GB10) · `244.6K` PF (RTX `TP=2`) · `1M` ctx | GB10 `c=8`: `266.0` · **RTX `TP=2` `c=3`: `432`** | TP=1–8 + RTX |
| **Inkling-2-Mini** (26.4B) | NVFP4 + `DotH-DWarp-v1` / Stock DSpark | `208.9` / `162.7–168` med tok/s | `7,869` / `157.2` (8K) | `c=8`: `647.2 / 534.7` | TP=1–8 + Pool |
| **Qwen3.8-27B** | **`VeloQ1-4.50bpw`** (`18.6 GiB`) / NVFP4 / FP8 / EXL3 + `DFlash2-FIXED` | `87.9` (`TP=4`) / **`190.3` (`TP=8` `T=0.6`)** · RTX `TP=4`: `249.3` tok/s | `2,053` / `40.0` (8K) · `256K` ctx | `c=8`: `228.0` (GB10) · RTX `c=32`: `735.9` | TP=1–8 + RTX |
| **Qwen3.6-35B & `Loyal-6GB` / Qwen3.5** | **`Qwen3.6-VeloQ1-3.35bpw`** (`16.6 GiB`) · **`Loyal-6GB-Q2-Ternary`** (`~6 GiB` 27B) · `0.8B–122B` | Qwen3.6 VeloQ1: **`171–198` (`TP=1`) / `289.8` (`TP=8`)** · `0.8B`: `270.7` tok/s | `256K` ctx + Vision ViT | Qwen3.6 VeloQ1 `TP=1` `c=32`: **`633.4`** (`T=0.7`) | TP=1–8 |
| **Qwen3.8-Flash-Next** | EXL3 `1.66..6.05bpw` (`3.05bpw-DotH-MTP`) & `FP4-Local-DotH-MTP` | `127.7` / `113.5` (EXL3) · `95.3` / `79.2` (FP4L) tok/s | `4,209–4,300` PF (24K, `TP=8`) | `c=8`: `282.3 / 270.0` | TP=1–8 |
| **Ling-3.2-Air** | ModelOpt NVFP4 / Stock FP8 + Bundled NextN v2 | `167.0` (`175.7` `TP=8`) tok/s | `3,921` / `162.5` (13.3K) | `c=32`: **`1,015.1 / 919.8`** (`DP2×TP4`) | TP=1–8 + Pool |
| **Naive-N0.5-Flash** (309B) | EXL3 `3.5` / `4.0 bpw` + Official FP8 Block-7 Draft | `114.6` / `134.1` (`80.8` 256K) tok/s | `1,982` / `80.4` (11K) · `256K` ctx | `c=4`: `184.0 / 175.9` | TP=1 (Tiered)–8 |
| **RecursiveSI Flint-v1.1** | `Asym-TFQ5-3.0bpw` / NVFP4 / Bf12 + `Flint-DFlash2` | `116.1` / **`165.1` med · `184.9` peak** tok/s | `256` `B=4` · `581` `COPYPF` | `32` lanes | TP=1–8 |
| **Amazon Ergo** (1.1T / 56.9B) | `Asym-TFQ5-3.0bpw` (`426 GiB`) / Stock MXFP4 + `SealKV` + `Ergo-DSpark` | `51.1` / `35–40.8` tok/s (`TP=8`) | `634–726` (24K–41K) / `36.4` | warm prefix: `10,682 eff` (`564 ms`) | TP=4–8 |
| **Kimi-K3.1-Pro** (~2.8T) | `VeloQ1-1.86bpw` (`665.4 GiB`) + `DSpark-CHALICE-NVFP4` + GPU `MoonViT-V2` | `32.2–45.6` solo `T=1.0` tok/s (`TP=8`) | `647–782` PF @ 64K · `601 ms` 1080p ViT | `c=8`: **`75.0–80.3`** (`T=1.0`) | TP=8 |
| **Tencent Hy3** (295B-A21B) | NVFP4 (`kv=q4`) | `~25` tok/s | `256K` ctx | `32` lanes | TP=2–8 |

---

## Usage & preview guides

| Guide | Model family / Feature |
| :--- | :--- |
| [**BEST_WAYS_TO_RUN.md**](docs/usage-guides/BEST_WAYS_TO_RUN.md) | **Master index:** all families, public Hugging Face links & recommended recipes |
| [**COGNITIVE_PREVIEW.md**](docs/COGNITIVE_PREVIEW.md) | **`PREVIEW - BETA`:** Cognitive Runtime (`--cognitive-anti-spin`, `--cognitive-max-think`, `--cognitive-lookup`) |
| [**RTX_BLACKWELL_PREVIEW_OVERVIEW.md**](docs/RTX_BLACKWELL_PREVIEW_OVERVIEW.md) | **`PREVIEW - BETA`:** Discrete NVIDIA RTX / RTX PRO Blackwell (`x86_64-sm120f`) GPU matrix & overview |
| [**RTX_BLACKWELL_PERFORMANCE_PREVIEW.md**](docs/RTX_BLACKWELL_PERFORMANCE_PREVIEW.md) | **`PREVIEW - BETA`:** Measured 4-SKU RTX Blackwell benchmarks (`PRO 6000`, `5090`, `PRO 4000`, `5080`) |
| [**RTX_BLACKWELL_TP_SETUP_PREVIEW.md**](docs/RTX_BLACKWELL_TP_SETUP_PREVIEW.md) | **`PREVIEW - BETA`:** RTX Blackwell `TP=1/2/4` & `--expert-tier auto` step-by-step setup |
| [GLM_53_FLASH_SETUP.md](docs/usage-guides/GLM_53_FLASH_SETUP.md) | **New:** GLM-5.3-Flash & GLM-5.3 (`VeloQ1-2.25bpw`, `EXL3` & `BF16` + `DFlash2-LiteTree`) |
| [HY4_FLASH_SETUP.md](docs/usage-guides/HY4_FLASH_SETUP.md) | **New:** Tencent Hy4-flash (`VeloQ1` `3.35` & `2.00 bpw` + External Engram + 5L `DFly2` `DWarp`) |
| [NEMOCHONK_SETUP.md](docs/usage-guides/NEMOCHONK_SETUP.md) | **New:** Mistral NemoChonk-Nano-95B (`+ DWarp-v25`) & Flash-422B (`Pruned-MXFP4`) |
| [MUSE_GLIMMER_SETUP.md](docs/usage-guides/MUSE_GLIMMER_SETUP.md) | **New:** Meta Muse-Glimmer-1.5-30B (`NVFP4` & `BF16`/`BF12` + 5L `DFlash2` Assistant + Image/Video ViT) |
| [QWEN4_35B_SETUP.md](docs/usage-guides/QWEN4_35B_SETUP.md) | Qwen4-35B-A3B (`VeloQ2` 3-tier ladder, `VeloQ1`, `Asym-TFQ5`, `FP8`/`BF16`, `DWarp-v2-PQD`) |
| [DEEPSEEK_V41_FLASH_SETUP.md](docs/usage-guides/DEEPSEEK_V41_FLASH_SETUP.md) | DeepSeek-V4.1-Flash (`1214 VeloQ1-2.50bpw`, `1017 EXL3 + Engram`, Stock Native, Solo `TP=1` Tiered) |
| [GEMMA_4_SETUP.md](docs/usage-guides/GEMMA_4_SETUP.md) | Google Gemma 4 (`31B VeloQ1-7.83bpw`, NVFP4, EXL3 `mul1` & `26B-A4B` MoE + `DFlash`) |
| [MINICPM5_SETUP.md](docs/usage-guides/MINICPM5_SETUP.md) | MiniCPM5-15B-A2.5B (`VeloQ1-4.00bpw`, `Asym-TFQ5-3.00bpw` + `SealKV 512K` + `DotH-DWarp-v1`) |
| [INKLING_2_SMALL_SETUP.md](docs/usage-guides/INKLING_2_SMALL_SETUP.md) | Inkling-2-Small (`154 GiB VeloQ1-2.00bpw`: GB10 `TP=1..8`, RTX `TP=2`, & `1× RTX 5090` Tiered) |
| [INKLING_2_MINI_SETUP.md](docs/usage-guides/INKLING_2_MINI_SETUP.md) | Inkling-2-Mini (26.4B looped MoE + `DotH-DWarp-v1`) |
| [QWEN_27B_SETUP.md](docs/usage-guides/QWEN_27B_SETUP.md) | Qwen3.8-27B (`VeloQ1-4.50bpw`, NVFP4, FP8 & EXL3 `1.5..3.5bpw` + `DFlash2`) |
| [QWEN_35_36_FAMILY_SETUP.md](docs/usage-guides/QWEN_35_36_FAMILY_SETUP.md) | Qwen3.6 (`VeloQ1-3.35bpw`), **`Loyal-6GB-Q2-Ternary` (27B)**, Qwen3.5 (`0.8B–122B`) & drop-ins |
| [QWEN_38_FLASH_NEXT_SETUP.md](docs/usage-guides/QWEN_38_FLASH_NEXT_SETUP.md) | Qwen3.8-Flash-Next (EXL3 `1.66..6.05bpw` + `DotH-MTP` / `DFlash2`) |
| [QWEN_38_FLASH_NEXT_FP4_LOCAL_SETUP.md](docs/usage-guides/QWEN_38_FLASH_NEXT_FP4_LOCAL_SETUP.md) | Qwen3.8-Flash-Next (FP4-Local + `DotH-MTP`) |
| [LING_32_AIR_SETUP.md](docs/usage-guides/LING_32_AIR_SETUP.md) | Ling-3.2-Air (ModelOpt NVFP4 & Stock FP8 + NextN v2) |
| [NAIVE_N0.5_FLASH_SETUP.md](docs/usage-guides/NAIVE_N0.5_FLASH_SETUP.md) | Naive-N0.5-Flash (309B EXL3 + FP8 Block-7 Draft, `TP=1` Tiered..`TP=8`) |
| [FLINT_V11_SETUP.md](docs/usage-guides/FLINT_V11_SETUP.md) | RecursiveSI Flint-v1.1 (`Asym-TFQ5-3.0bpw` / NVFP4 + `Flint-DFlash2`) |
| [ERGO_SETUP.md](docs/usage-guides/ERGO_SETUP.md) | Amazon Ergo (1.1T `Asym-TFQ5-3.0bpw` + `SealKV` + `Ergo-DSpark`) |
| [KIMI_K31_PRO_SETUP.md](docs/usage-guides/KIMI_K31_PRO_SETUP.md) | Kimi-K3.1-Pro (~2.8T `VeloQ1-1.86bpw` + `DSpark-CHALICE-NVFP4` + `MoonViT-V2`) |
| [HY3_SETUP.md](docs/usage-guides/HY3_SETUP.md) | Tencent Hy3 (295B-A21B NVFP4) |
| [MANAGING_CACHE.md](docs/usage-guides/MANAGING_CACHE.md) | TP shard & local NVMe stage cache management (`--cached-models-*`, `--cached-stage-*`) |

More docs in [docs/](docs/): [PERFORMANCE.md](docs/PERFORMANCE.md) (benchmark tables & conventions), [VELO_FABRIC.md](VELO_FABRIC.md) (multi-box RoCEv2 transport), [OPERATIONS.md](docs/OPERATIONS.md), [KV_POOL.md](docs/KV_POOL.md), [VELO_FABRIC_BENCHMARKS.md](docs/VELO_FABRIC_BENCHMARKS.md), [README_ARCHIVE.md](docs/README_ARCHIVE.md), and [CHANGELOG.md](CHANGELOG.md).

---

## Requirements

- **NVIDIA GB10 (`aarch64`, `sm_121a`):** 1–8× DGX Spark or compatible OEM GB10 systems; multi-box TP uses ConnectX-7 / Velo-Fabric.
- **NVIDIA RTX / RTX PRO Blackwell (`x86_64`, `sm_120`, `PREVIEW - BETA`):** Linux `x86_64` (**Intel** or AMD hosts, `glibc >= 2.35`, e.g. Ubuntu 22.04+) + NVIDIA driver `R580+` + 1–4× discrete Blackwell `12.0` GPUs (`RTX 5060..5090`, `RTX PRO 4000..6000`). Prebuilt `x86_64` release bundle includes CUDA 13 cuBLAS redistributables (zero system CUDA Toolkit needed).
- **Source builds (optional):** Rust (`1.85+`, release builds standardize on `1.100.1`) + CUDA `13.0+` toolkit (`cargo build --release`; add `--no-default-features` on `x86_64` hosts without `libibverbs-dev`).

**Correctness gates are the contract:** greedy losslessness (SPRT-tested), batch invariance (`--probe-binv`), distribution-exact `temperature > 0` stochastic sampling, `0` new PTX `.local` spills, and TP byte-identity must all be green for a build to ship.

**Status:** actively developed — see [CHANGELOG.md](CHANGELOG.md) for the latest release (`v0.9.3`). Pair it with [VeloBenchmark](https://velobenchmark.com) for point-and-click benchmarking of any OpenAI-compatible endpoint.

---

## Sponsorship & support

VeloEngine is a **one-man project by [Stav Katsoulis](https://github.com/sf-stav)** — kernels, scheduler, transport, gates, docs, and releases are all done in one person's limited time. Bug reports and well-formed issues are always free and welcome. If you need something specific and soon — a model port, a feature, tuning for your workload, TP beyond your current topology — **special work requests are taken on at a price**: open an issue describing the work and it will be quoted.

## Acknowledgements

Community contributions are credited per-release in [CREDITS.md](CREDITS.md) and [CHANGELOG.md](CHANGELOG.md).

- [`cudarc`](https://github.com/coreylowman/cudarc) — Rust CUDA driver-API bindings.
- Hugging Face `tokenizers` / `safetensors`; `minijinja`; `axum` + `tokio`.
- Alibaba's Qwen team, DeepSeek, Google, inclusionAI, Meta, Mistral, NVIDIA, OpenBMB, RecursiveSI, Tencent, Thinking Machines Lab, Z.ai, z-lab — the model families this engine serves.
- [`tool-eval-bench`](https://github.com/SeraphimSerapis/tool-eval-bench/) — the quality benchmark harness.
- NVIDIA — DGX Spark & Blackwell architecture.

## AI full disclosure

This software is developed with strong assistance from open source LLM models (GLM & Kimi) and with experienced software architect humans leading the technical direction, many ideas, testing, and extensive debugging over a long time. We say this openly because it shaped how the project was built. If you are not happy with AI-developed code, this software is not for you. This would also not exist without existing knowledge and source code written by hand by actual humans — see [docs/README_ARCHIVE.md](docs/README_ARCHIVE.md) for the full community acknowledgement.
