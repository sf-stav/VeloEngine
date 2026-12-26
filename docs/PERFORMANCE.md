<!-- Public copy of the measured performance ledger (snapshot 2026-12-01, v0.9.0 family
     coverage added 2026-12-25, NemoChonk v0.9.1 updates added 2026-12-26). Full
     per-topology tables for every supported model family. -->

# VeloEngine — Latest Verified Performance Numbers by Model & Topology

**Snapshot Date:** 2026-12-01 *(families added 2026-12-25; NemoChonk `v0.9.1` updates added 2026-12-26)*  
**Target Codebase Baseline:** `master` @ `caa439ef` (`gb10_inference v0.8.1`), plus `v0.9.0` family additions and `v0.9.1` (`1a7f172b6`) NemoChonk updates  
**Purpose:** Single source of truth for updating the public `README.md` performance tables across all supported model families (`v0.9.0`, 22 model rows in `README.md`, including `GLM-5.3`, `Tencent Hy4-flash`, `Mistral NemoChonk`, `Meta Muse-Glimmer`, `Qwen4-35B-A3B`, `MiniCPM5`, `RecursiveSI Flint-v1.1`, `Amazon Ergo`, `Kimi-K3.1-Pro`) and all tensor-parallel (`TP=1, 2, 3, 4, 6, 8`) and Elastic Pool (`DP × TP`) topologies.

> [!NOTE]
> **Measurement Hardware & Conventions**
> - **Silicon:** NVIDIA GB10 / DGX Spark (`sm_121a`, 48 SMs, 128 GiB unified LPDDR5X, ~225–273 GB/s DRAM bandwidth).
> - **Multi-Node Fabric:** Dual-rail 200GbE ConnectX-7 RoCEv2 Ethernet over **Velo-Fabric** (no NCCL, no MPI).
> - **Numbers Policy:** Every cell below is a **directly measured live result** labeled with its exact pack, speculative drafter, KV precision, workload, and commit/date provenance. Unbenchmarked-but-supported topologies are marked `—` rather than estimated.
> - **Harness Key:**
>   - **Dec 1 Opt (`17a00be9`–`29230ad4`):** Locked 5-cell suite (`code_greedy` 384t `T=0`, `html_svg_greedy` 384t `T=0`, `story_t085` 384t `T=0.85`, `long_ctx` ~12K–14K needle recall, `concurrent_c4` 4×256t mixed).
>   - **Nov 30 Release Cert (`abe245e5` / `f4961812` / `978772c0`):** 7-cell regression suite (`code_greedy` 384t `T=0`, `code_sampled` 384t `T=0.85`, `story` 384t `T=0.85`, prefix-cache `~3.8K` multi-turn hit, `c=4` mixed, `24.3K` needle-in-a-haystack).
>   - **Nov 30 Naive Wave 6 (`68c816b7`):** Locked 7-cell Naive suite (`code_greedy`, `html_svg_greedy`, `code_t04`, `story_t085`, `11K` & `44K` needle prefill/decode, `c=4` mixed).
>   - **Nov 29 Overnight Cert (`4951a301`):** 8-box multi-regime suite (`code`/`story` 512t greedy & sampled, `8K`/`32K`/`64K`/`128K`/`160K` prefill & decode, `c=8` 8×512t code).
>   - **VeloBenchmark 0.4.2 (`1_DECODE_TEST`):** 4-turn mixed session median (ANSI C, Python, Philosophy, Story).

---

## 1. Quick Headline Summary (README-Ready Overview)

Best measured **default / lossless** performance per supported model family on NVIDIA GB10 clusters (see detailed per-topology tables in §§2–24 for full TP=1..8 scaling and opt-in speed flags):

| Model Family | Recommended Pack | Headline Topology | Code Decode (`T=0` / Sampled) | Story Decode | Long-Ctx Prefill / Decode | Multi-User Throughput (`sust / e2e`) | Supported Topologies |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **DeepSeek-V4.1-Flash** | EXL3 2.9 bpw + Engram | **TP=8** | **`141.5`** / **`149.3`** tok/s | **`101.0`** tok/s | **`6,864`** / `51.4` (`24K`) · `5,485` / **`81.6`** (`128K`) | `c=4`: **`241.7 / 214.2`** · `c=8`: **`313.4 / 253.9`** | TP=2, 3, 4, 6, 8 |
| **DeepSeek-V4.1-Flash** | Stock Native FP8/MXFP4 | **TP=8** | **`98.9`** / **`125.1`** tok/s | **`71.2`** tok/s | `4,677` (`TP=4`) / **`52.1`** (`TP=8`, `24K`) | `c=4`: **`187.6 / 146.6`** (`TP=6`) · `174.1 / 142.0` (`TP=8`) | TP=3, 4, 6, 8 |
| **Naive-N0.5-Flash** *(309B)* | EXL3 3.5 bpw + FP8 Draft | **TP=8** | **`114.6`** / **`134.1`** (`220.6` HTML) | **`85.5`** tok/s | **`1,982`** / **`80.4`** (`11K`) · **`1,888`** / **`76.5`** (`44K`) | `c=4`: **`184.0 / 175.9`** | TP=2, 3, 4, 6, 8 |
| **Gemma 4 26B-A4B MoE** | RedHatAI NVFP4 + DFlash | **TP=1 / TP=8** | `96.1` (`TP=1`) · **`240.1`** / **`178.2`** (`TP=8`\*) | `66.8` (`TP=1`) · **`163.0`** (`TP=8`\*) | `4,670` / `118.4` (`TP=1`, `13K`) · **`12,308`** / **`193.7`** (`TP=8`, `8K`) | `c=4`: `255.8` (`TP=1`) · `c=8`: **`1,106.5 / 1,007.1`** (`TP=8`\*) | TP=1, 2, 3, 4, 6, 8 |
| **Gemma 4 31B Dense** | RedHatAI NVFP4 + DFlash | **TP=4 / TP=8** | `87.8` (`TP=4`) · **`120.9`** / **`99.6`** (`TP=8`\*) | `68.8` (`TP=4`) · **`77.7`** (`TP=8`\*) | `4,297` / `117.0` (`TP=4`, `13K`) · **`2,803`** / **`58.9`** (`TP=8`, `128K`) | `c=4`: `246.8` (`TP=4`) · `c=8`: **`579.7 / 517.9`** (`TP=8`\*) | TP=1, 2, 3, 4, 6, 8 |
| **Ling-3.2-Air** | ModelOpt NVFP4 + NextN v2 | **TP=4 / TP=8** | **`167.0`** (`TP=4`) · **`175.7`** (`TP=8`\*) | **`153.0`** (`TP=4`) | **`3,921`** / **`162.5`** (`TP=4`, `13.3K`) | `c=4`: `300.6` (`TP=4`) · `c=32`: **`1,015.1 / 919.8`** (`DP2×TP4`) | TP=1..8 (NVFP4) · TP=2..8 (FP8) |
| **Inkling-2-Mini** | NVFP4 + **`DotH-DWarp-v1`** | **TP=1 / TP=4** | `73.6` med (`TP=1`) · **`168`** med / `137.2`–`160.5` (`TP=4`) | **`121.6`** (`TP=4`) | **`5,753`** / **`151.7`** (`TP=4`, `13K`) | `c=4`: **`274.0`** (`TP=4`) · `c=32`: **`2,028.8 / 1,068.7`** (`DP4×TP2`, stock) | TP=1, 2, 3, 4, 6, 8 + Pool |
| **Inkling-2-Mini** | NVFP4 + Stock `DSpark` | **TP=8** | **`208.9`** / **`162.7`** tok/s | **`142.0`** / `118.6` | **`7,869`** / **`157.2`** (`8K`) · **`6,667`** / **`106.8`** (`128K`) | `c=8`: **`647.2 / 534.7`** · `c=32`: **`1,128.0`** e2e (`DP2×TP4`) | TP=1, 2, 3, 4, 6, 8 + Pool |
| **Inkling-2-Small** *(393 GB)* | Stock Native NVFP4/MXFP8 | **TP=8** | **`112.2`** (`108.0` 512t) / **`95.4`** tok/s | **`79.6`** / `71.2` | **`3,416`** / `69.9` (`32K`) · **`1,512`** / **`89.9`** (`495K` FP16 KV) | `c=8`: `246.2 / 208.5` · `c=16`: **`342.4 / 273.4`** | TP=4, 6, 8 (Native) · TP=3..8 (EXL3) |
| **Qwen3.8-Flash-Next EXL3** | `3.05bpw-DotH-MTP` | **TP=4 / TP=8** | **`127.7`** / **`113.5`** (`TP=4`, `>220` C) | **`105.3`** (`TP=4`) | `3,704` / **`196.3`** (`TP=4`, `24K`) · **`4,209`** (`TP=8`, `24K`) | `c=4`: **`191.3 / 145.7`** (`TP=4`) · `c=8`: **`282.3 / 270.0`** (`TP=8`) | TP=1, 2, 4, 6, 8 |
| **Qwen3.8-Flash-Next FP4-Local** | `FP4-Local-DotH-MTP` | **TP=4 / TP=6** | **`95.3`** (`TP=4`) · `90.9` / **`79.2`** (`TP=6`) | **`84.6`** (`TP=6`) | `3,724` / **`137.7`** (`TP=6`, `24K`) · **`4,300`** (`TP=8`, `24K`) | `c=4`: **`136.3 / 105.6`** (`TP=6`) | TP=1, 2, 4, 6, 8 |
| **Qwen3.8-27B** | `NVFP4-FULL` + DFlash2 / MTP | **TP=4 / TP=8** | **`69.4`** / `52.3` (`TP=4` DF2) · **`72.2`** / **`66.6`** (`TP=8` MTP) | `50.4` / `42.9` (`TP=4` MTP) | `2,053` / `40.0` (`TP=4`, `8K`) · `1,493` / `30.6` (`128K`) | `c=8`: **`228.0 / 214.0`** (`TP=4`) | TP=1, 2, 3, 4, 6, 8 |
| **Qwen3.6-35B-A3B** | EXL3 3.5 bpw / NVFP4 + DFlash | **TP=8 / TP=4** | **`138.2`** / **`145.0`** (`TP=8` EXL3) · `84–100.5` (`TP=4` NVFP4†) | — | `1,248` (`TP=4` NVFP4†, `2K`) | — | TP=1, 2, 4, 8 |
| **Qwen3.5 Family** *(0.8B–122B)* | `NVFP4-MIXED` | **TP=1..8** | `270.7` (`0.8B` `TP=1`) · `108.2` / `124.1` (`9B` `TP=8`) · `46.1` (`122B` `TP=2`†) | `203.6` (`0.8B` `TP=1`) | `504` (`122B` `TP=2`†, `2K`) | `c=4`: `706.4 / 582.8` (`0.8B` `TP=1`) | TP=1, 2, 3, 4, 6, 8 |
| **Tencent Hy3** *(295B-A21B)* | `NVFP4` (`kv=q4`, `mxfp4=on`) | **TP=2** | **`~25`** tok/s *(single-user, `--mtp off`)* | — | Fits `256K` ctx (`~80.2 GB` wt + `~30 GB` KV/rank) | — | TP=2 |
| **GLM-5.3-Flash** | `VeloQ1-2.25bpw` (`97.6 GiB`) / `EXL3` / `BF16` + `DFlash2-LiteTree` | **TP=8** | `41.8` (`TP=1` `T=0.6`) · `107.2` (`TP=4` `T=0.6`) / **`150.7`** (`T=0.6`) · **`117.5`** (`T=1.0`) · **`155.0`** (`T=0.0`) | — | `256K` Sieve FP8 FlashMLA · `8.4 s` warm boot | — | TP=1, 2, 3, 4, 6, 8 |
| **GLM-5.3** *(744B-A40B non-Flash)* | `EXL3-K4-MC` (`~367 GiB`) / Stock `BF16` + `DFlash2` | — | — | — | — | — | TP=4, 6, 8 |
| **Tencent Hy4-flash** | `VeloQ1-3.35bpw-Quality` (`70.6 GiB`) / `2.00bpw-Speed` (`47.0 GiB`) + bundled 5L `DFly2` `DWarp` | **TP=2** | `39.1` (`TP=1` `T=0.7`) / **`63.5`** (`TP=2` `T=0.7`) | — | `320K` ctx + 4L External Engram (`1.77 s` 1024p ViT) | `c=4`: `70.5` · `c=8`: **`76.0`** (`TP=2`) | TP=1, 2, 3, 4, 6, 8 |
| **Mistral NemoChonk-Nano-95B** | `MXFP4` (`59.0 GiB`) + `DWarp-v25` | **TP=1 / TP=4** | `59.9` C / `51.3` long-DSA (`TP=1` `T=1.0`) · **`136.9`** (`TP=4` `T=1.0`, `16K`) | `37.5` / `33.5` (`TP=1`) · **`84.3` / `73.8`** (`TP=4`, `T=0/1.0`) | hybrid GDP-J3 + DSA + Latent-MoE + 30L Pixtral ViT (`2,470` `TP=1` TC PF) | `c=32`: **`640.9`** (`TP=4`) · `576.7` (`TP=2`) · `331.2` (`TP=1`) | TP=1, 2, 4, 8 |
| **Mistral NemoChonk-Flash-422B** | `Flash-422B-A24B` `Pruned-MXFP4` (`206.5 GiB`) | — | — | — | — | — | TP=2..8 |
| **Meta Muse-Glimmer-1.5-30B** | `NVFP4` (`17 GiB`) / `BF16` (`BF12`) + Official 5L `DFlash2` Assistant + 50L Image/Video ViT | **TP=2** | `103.2–110.4` Math · `60.5–74.7` C (`TP=1`) / **`180.0–184.5`** Math · **`118.1`** C (`TP=2`) | — | `256K`–`1M` ctx + image & video ViT (`12.0 s` boot) | `c=8`: **`241–250`** (`TP=2`) | TP=1, 2, 3, 4, 6, 8 + RTX |
| **Qwen4-35B-A3B** | `VeloQ2-4.00bpw` / `VeloQ1-2.26bpw` / `Asym-TFQ5` / `FP8` / `BF16` + `DWarp-v2-VeloQ2-PQD` | **TP=4 / TP=8** | `110.4–167.0` (`TP=1`) · `232.9` (`TP=2` `c=4`) · `259.2` (`TP=4`) / **`275–299.9`** (`TP=8` `T=1.0`) · **`280.5`** (`T=0.0`) | — | `250K` PF `97.7 s` (`2,522 /s`, NIAH PASS) · `1M` SealKV | `c=8`: **`490.6`** (`589.4` peak) | TP=1, 2, 3, 4, 6, 8 + RTX |
| **MiniCPM5-15B-A2.5B** | `VeloQ1-4.00bpw` (`KL=0.0237`) / `Asym-TFQ5-3.00bpw` + `DotH-DWarp-v1` | **TP=8** | `357.2` Math (`TP=1` `T=1.0`) / **`682.0`** Math (`T=0.7`) · **`621.1`** (`T=1.0`) · **`368.7`** Code | **`472.9`** `think` (`T=0.7`) | `2,093` (`33K` NIAH PASS) · `512K` SealKV | `c=32`: **`2,351.2`** agg (`DP2×TP4`) · `2,341.3` (`DP4×TP2`) | TP=1, 2, 4, 6, 8 + Pool |
| **RecursiveSI Flint-v1.1** | `Asym-TFQ5-3.0bpw` / NVFP4 / Bf12 + `Flint-DFlash2` | **TP=1 / TP=8** | `116.1` / **`165.1`** med · **`184.9`** peak tok/s | — | `256` `B=4` · `581` `COPYPF` | — | TP=1..8 |
| **Amazon Ergo** *(1.1T / 56.9B)* | `Asym-TFQ5-3.0bpw` (`426 GiB`) / Stock MXFP4 + `SealKV` + `Ergo-DSpark` | **TP=8** | **`51.1`** / **`35–40.8`** tok/s | — | `634–726` (`24K–41K`) / `36.4` | warm prefix: `10,682 eff` (`564 ms`) | TP=4, 6, 8 |
| **Kimi-K3.1-Pro** *(~2.8T)* | `VeloQ1-1.86bpw` (`665.4 GiB`) + `DSpark-CHALICE-NVFP4` + GPU `MoonViT-V2` | **TP=8** | **`32.2–45.6`** solo `T=1.0` | — | `647–782` PF @ `64K` · `601 ms` 1080p ViT | `c=8`: **`75.0–80.3`** (`T=1.0`) | TP=8 |

*\*Gemma 4 TP=8 and Ling-3.2-Air TP=8 rows were measured Nov 28–29 prior to the Dec 1 NVFP4 drafter (`fc85df00`) and Track 4A (`29230ad4`) optimizations; current `master` performance at TP=8 is expected to equal or exceed these numbers.*  
*†Older Oct 2026 baseline (see §11).*

---

## 2. DeepSeek-V4.1-Flash (`dsv41`)

- **Packs:**
  - **EXL3 2.9 bpw + Engram:** [`doth4580/DeepSeek-V4.1-Flash-1017-Mia-EXL3-2.9bpw-Engram`](https://huggingface.co/doth4580/DeepSeek-V4.1-Flash-1017-Mia-EXL3-2.9bpw-Engram) (`~386 GiB` total = `~197 GiB` EXL3 trunk + `~190 GiB` native FP8 Engram tables; 3-stage bundled DSpark, BF16 ViT, up to 1M ctx).
  - **Stock Native FP8/MXFP4 + Engram:** [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (`510.3 GB` / `475.3 GiB`, `4.34 bpw` effective linear weights).
- **Default Config:** `--kv-cache bf16`, `--mtp auto` (3-stage DSpark), `--dsv41-wire-bf16 off` (FP32 exact wire), `--dsv41-sp-laga auto`, `--prefix-cache on`.

### 2.1 EXL3 2.9 bpw + Engram — Scaling Across TP=2, 3, 4, 6, 8
*Source: Release Regression Cert (`abe245e5`, 2026-11-30; `ctx=65536`; TP=2 ran `--max-batch 2 --engram-row-cache-mib 256`; TP=3/4/6/8 ran `--max-batch 4`).*

| Topology | Warm/Session Boot | Free RAM (Head) | Code Greedy (`T=0`) | Code Sampled (`T=0.85`) | Story (`T=0.85`) | Prefix Hit TTFT (`~3.8K`) | `c=4` Agg Sust / E2E | `24.3K` LongCtx PF / Decode |
| :---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **TP=2** | `91 s` | `8.7 GiB` | `61.6 tok/s` | `91.4 tok/s` | `54.1 tok/s` | `1,717 → 175 ms` | `176.7 / 69.7 tok/s` | `2,316` / `6.9 tok/s` |
| **TP=3** | `290 s` | `35.3 GiB` | `90.9 tok/s` | `89.9 tok/s` | `67.7 tok/s` | *(5/5 recall)* | `149.2 / 126.5 tok/s` | `3,532` / `52.3 tok/s` |
| **TP=4** | `175 s` | `43.5 GiB` | `109.2 tok/s` | `112.8 tok/s` | `74.6 tok/s` | *(5/5 recall)* | `194.2 / 165.5 tok/s` | `5,201` / **`59.4 tok/s`** |
| **TP=6** | `257 s` | `59.8 GiB` | `125.7 tok/s` | `123.9 tok/s` | `91.4 tok/s` | *(5/5 recall)* | `210.3 / 187.7 tok/s` | `5,847` / `44.7 tok/s` |
| **TP=8** | `136 s` *(warm `54.1 s`)* | `67.7 GiB` | **`141.5 tok/s`** | **`149.3 tok/s`** | **`101.0 tok/s`** | *(5/5 recall)* | **`241.7 / 214.2 tok/s`** | **`6,864`** / `51.4 tok/s` |

- **TP=8 Long-Context Sweep & `c=8`** *(Overnight Cert `4951a301`, 2026-11-29, `--max-batch 8`)*:
  - `8K` PF / Dec: **`4,827` / `133.3 tok/s`**
  - `32K` PF / Dec: **`5,829` / `101.9 tok/s`**
  - `64K` PF / Dec: **`5,871` / `87.5 tok/s`**
  - `128K` PF / Dec: **`5,485` / `81.6 tok/s`**
  - **`c=8` Agg Sustained / E2E:** **`313.4` / `253.9 tok/s`**
- **TP=8 Opt-In BF16 Wire (`--dsv41-wire-bf16 on --dsv41-prefill-bf16-partials on`)** *(Track 1 `17a00be9`, 2026-12-01, locked 5-cell ~12K–14K)*:
  - `long_ctx` Prefill: **`6,949.9 tok/s`** (`+16.9%` vs `5,943.2` FP32 default; TTFT `2,046.9 → 1,750.4 ms`)
  - Short TTFT: **`86.8 ms`** (`-7.7%` vs `94.0 ms`)
  - `story_t085`: **`130.26 tok/s`** (`+23.5%` vs `105.47`) | `long_ctx` Decode: **`151.36 tok/s`** (`+1.1%`)
  - `c=4` Sustained: **`285.8 tok/s`** (`+8.0%`, `+6.0%` e2e)
  - *Note:* Default wire remains FP32 (`off`) for cross-TP exact parity; greedy `code` (`119.54` vs `136.89`) and `html_svg` (`149.03` vs `155.76`) fluctuate with DSpark acceptance trajectory under BF16 wire.
- **TP=8 Cold Weight Load (PR #54 `caa439ef`, 2026-12-01, 31.1 GB/rank NVMe):** **`4.42 GB/s`** (`7 s` trunk / **`10 s`** trunk + globals + ViT + DSpark — **`2.85×`** faster trunk load vs `1.55 GB/s` / `19 s`).

### 2.2 Stock Native FP8/MXFP4 + Engram — Scaling Across TP=3, 4, 6, 8
*Source: Release Regression Cert (`abe245e5`, 2026-11-30; `ctx=65536`; TP=3 ran `--max-batch 2 --engram-row-cache-mib 256`; TP=4/6/8 ran `--max-batch 4`). First-ship cold boot includes full blob hashing + RDMA shipping.*

| Topology | First-Ship Cold Boot | Free RAM (Head) | Code Greedy (`T=0`) | Code Sampled (`T=0.85`) | Story (`T=0.85`) | Prefix Hit TTFT (`~3.8K`) | `c=4` Agg Sust / E2E | `24.3K` LongCtx PF / Decode |
| :---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **TP=3** | `1,176 s` | `9.2 GiB` | `66.1 tok/s` | `83.1 tok/s` | `50.0 tok/s` | `1,445 → 167 ms` | `185.3 / 76.6 tok/s` | `3,293` / `8.6 tok/s` |
| **TP=4** | `1,049 s` | `19.6 GiB` | `75.5 tok/s` | `77.8 tok/s` | `59.9 tok/s` | `1,145 → 152 ms` | `141.8 / 120.5 tok/s` | **`4,677`** / `41.8 tok/s` |
| **TP=6** | `1,207 s` | `43.2 GiB` | `92.5 tok/s` | `104.4 tok/s` | `69.0 tok/s` | **`939 → 140 ms`** | **`187.6 / 146.6 tok/s`** | `3,976` / `46.3 tok/s` |
| **TP=8** | `1,973 s` | `54.8 GiB` | **`98.9 tok/s`** | **`125.1 tok/s`** | **`71.2 tok/s`** | `1,492 → 157 ms` | `174.1 / 142.0 tok/s` | `3,181` / **`52.1 tok/s`** |

*Cross-TP Parity:* Greedy code output verified **100% byte-for-byte identical** across TP=3, 4, 6, and 8; exact `24.3K` needle recall on all 4 topologies.

---

## 3. Naive-N0.5-Flash (`naive`)

- **Pack:** [`doth4580/Naive-N0.5-Flash-EXL3-3.5bpw`](https://huggingface.co/doth4580/Naive-N0.5-Flash-EXL3-3.5bpw) (`140.6 GB` / `130.9 GiB`, 309B MoE, 48L = 39 SWA + 9 sparse DSA) + [`NaiveAI/Naive-N0.5-Flash-FP8-Draft`](https://huggingface.co/NaiveAI/Naive-N0.5-Flash-FP8-Draft) (`1.31 GB`, 5-layer DSpark block-7).
- **Default Config (Wave 6 `68c816b7` / `6f0bf65f`):** `--kv-cache f16`, `--naive-wire-bf16 on` (exact FP32 canonical reduction), `--naive-draft-dtype auto` (load-time 4/6-MSE NVFP4 drafter, lossless target verify), `--naive-draft-shortlist on` (Top-S L2 Markov), `--prefix-cache on`.

### 3.1 Latest Wave 6 Performance — TP=4 & TP=8 (`68c816b7`, 2026-11-30)
*Measured on locked 7-cell suite (`--max-seq-len 65536 --max-batch 4 --prefix-cache on`).*

| Topology | Short TTFT | Code Greedy (`T=0`) | HTML/SVG Greedy (`T=0`) | Code Sampled (`T=0.4`) | Story (`T=0.85`) | `11K` LongCtx PF / Decode | `44K` LongCtx PF / Decode | `c=4` Agg Sust / E2E |
| :---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **TP=4** | `0.17 s` | **`71.36 tok/s`** | **`155.12 tok/s`** | **`100.02 tok/s`** | **`58.10 tok/s`** | **`1,483.5`** (`7.44 s`) / **`62.04 tok/s`** | **`1,415.0`** (`31.06 s`) / **`55.51 tok/s`** | **`118.21 / 113.37 tok/s`** |
| **TP=8** | **`0.11 s`** | **`114.63 tok/s`** | **`220.56 tok/s`** | **`134.05 tok/s`** | **`85.48 tok/s`** | **`1,981.5`** (`5.56 s`) / **`80.40 tok/s`** | **`1,887.8`** (`23.24 s`) / **`76.47 tok/s`** | **`184.01 / 175.89 tok/s`** |

- **TP=8 Chunk-0 (`m=2048`) Peak Prefill:** **`2,138.5 tok/s`** (`+59.6%` vs pre-Wave-6 Phase 0).
- **TP=8 FP32 Wire Escape Hatch (`--naive-wire-bf16 off`):** Verified Rust code decode **`97.2 tok/s`**, `5.4K` prefill **`1,840 tok/s`**.

### 3.2 Earlier Topologies & Extended Context Baselines *(Pre-Wave 6)*
*These measurements predate the Wave 1–6 optimizations above (which delivered `+24%` to `+50%` on TP=8 and `+13%` to `+166%` on TP=4) and serve as conservative baselines for TP=2, TP=6, and 64K–120K context:*

| Topology | Warm Boot (Staged Cache) | Baseline Metric | Source / Date |
| :---: | :---: | :--- | :--- |
| **TP=2** | `~210 s` | VeloBenchmark pure-code median **`51.9 tok/s`**, `8K` prefill **`501 tok/s`** | Setup guide (pre-Wave 6) |
| **TP=3** | — | Supported & unit-tested (`128`-aligned balanced TP); no dedicated E2E benchmark run yet | — |
| **TP=4** | `~106 s` | *(Superseded by §3.1 Wave 6 above)* | — |
| **TP=6** | `~75 s` | 200t mixed decode-only **`57.1 / 57.1 tok/s`** (greedy / sampled; wall `50.7 / 51.3`) | `d7f5ef55` / `e68f8564` (2026-11-27) |
| **TP=8 (`64K` / `120K`)** | `~50–58 s` | `64K` PF/Dec: `1,260 / 56.5 tok/s` · `120K` PF/Dec: `1,082 / 71.6 tok/s` *(pre-Wave 6)* | Overnight Cert `4951a301` (2026-11-29) |

---

## 4. Google Gemma 4 (`gemma4`)

- **Packs:**
  - **26B-A4B-it MoE NVFP4:** [`RedHatAI/gemma-4-26B-A4B-it-NVFP4`](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-NVFP4) (`16.5 GB`) + [`z-lab/gemma-4-26B-A4B-it-DFlash`](https://huggingface.co/z-lab/gemma-4-26B-A4B-it-DFlash) (`0.86 GB`, `block_size=16`).
  - **31B-it Dense NVFP4 *(recommended)*:** [`RedHatAI/gemma-4-31B-it-NVFP4`](https://huggingface.co/RedHatAI/gemma-4-31B-it-NVFP4) (`23.3 GB`) + [`z-lab/gemma-4-31B-it-DFlash`](https://huggingface.co/z-lab/gemma-4-31B-it-DFlash) (`3.07 GB`, `block_size=16`).
  - **31B-it Dense EXL3 4.0 bpw `mul1`:** [`igor255/gemma-4-31b-it-exl3-sc`](https://huggingface.co/igor255/gemma-4-31b-it-exl3-sc) (`SC_4.00bpw_H5_V6`, `18.9 GB`) + `z-lab/gemma-4-31B-it-DFlash`.
- **Default Config:** `--kv-cache bf12` (100% lossless), `--gemma4-draft-dtype auto` (load-time 4/6-MSE NVFP4 drafter + draft `lm_head`, 100% lossless BF16 target verify), `--prefix-cache on`, up to 256K ctx, multimodal ViT.

### 4.1 Gemma 4 26B-A4B-it MoE NVFP4 + DFlash

| Topology | Provenance & Drafter Mode | Short TTFT | Code Greedy (`T=0`) | Code Sampled | HTML/SVG (`T=0`) | Story (`T=0` / Sampled) | Long-Ctx Prefill / Decode | Concurrency (`sust / e2e`) |
| :---: | :--- | :---: | ---: | ---: | ---: | :---: | :--- | :---: |
| **TP=1** | **Track 3A (`fc85df00`, 2026-12-01)** · NVFP4 drafter | **`91.3 ms`** | **`96.13 tok/s`** | — | **`89.54 tok/s`** | — / **`66.79`** (`T=0.85`) | `~12–14K`: **`4,670.4`** / **`118.37 tok/s`** | `c=4`: **`255.8`** (`+10.7%` e2e) |
| **TP=8** | **Overnight Cert (`4951a301`, 2026-11-29)** · pre-NVFP4 drafter\* (`256K` ctx, warm boot `45.5 s`) | — | **`240.1 tok/s`** | **`178.2 tok/s`** (`T=1.0,p=0.95,k=64`) | — | **`208.5`** / **`163.0`** | `8K`: **`12,308`** / **`193.7`** · `32K`: **`12,021`** / `147.9` · `64K`: **`10,469`** / `154.0` · `128K`: **`8,256`** / **`151.8`** | `c=8`: **`1,106.5 / 1,007.1 tok/s`** |

- **TP=1 Cold Load (PR #54 `caa439ef`, 2026-12-01, SATA SSD, 16.4 GB):** **`46.66 s`** (`1.25×` vs `58.31 s`).
- *Supported topologies without dedicated E2E runs yet:* `TP=2, TP=3, TP=4, TP=6`.

### 4.2 Gemma 4 31B-it Dense NVFP4 + DFlash

| Topology | Provenance & Drafter Mode | Short TTFT | Code Greedy (`T=0`) | Code Sampled | HTML/SVG (`T=0`) | Story (`T=0` / Sampled) | Long-Ctx Prefill / Decode | Concurrency (`sust / e2e`) |
| :---: | :--- | :---: | ---: | ---: | ---: | :---: | :--- | :---: |
| **TP=1** | **Track 3B (`fc85df00`, 2026-12-01)** · NVFP4 drafter | **`204.9 ms`** | **`30.57 tok/s`** | — | **`29.51 tok/s`** | — / **`25.31`** (`T=0.85`) | `~12–14K`: **`1,642.9`** / **`41.46 tok/s`** | `c=4`: **`122.0`** (`+24.6%` e2e) |
| **TP=4** | **Track 3C (`fc85df00`, 2026-12-01)** · NVFP4 drafter | **`89.6 ms`** | **`87.80 tok/s`** | — | **`92.30 tok/s`** | — / **`68.79`** (`T=0.85`) | `~12–14K`: **`4,296.5`** / **`117.04 tok/s`** | `c=4`: `246.8` *(BF16 drafter `270.8`)* |
| **TP=8** | **Phase-1B (`a239f65f`/`4951a301`, 2026-11-29)** · pre-NVFP4 drafter\* (`256K` ctx, warm boot `~55 s`) | — | **`120.9 tok/s`** | **`99.6 tok/s`** (`T=1.0,p=0.95,k=64`) | — | **`95.0`** / **`77.7`** | `8K`: — / **`90.1`** · `32K`: — / **`87.9`** · `64K`: — / `65.8` · `128K`: **`2,803`** (`40.9 s`) / **`58.9`** · `160K`: **`2,157`** (`66.4 s`) / **`58.5`** | `c=8`: **`579.7 / 517.9 tok/s`** |

### 4.3 Gemma 4 31B-it Dense EXL3 4.0 bpw `mul1` + DFlash

| Topology | Provenance | Warm Boot | Code Greedy / Sampled | Story Greedy / Sampled | `8K` PF / Dec | `32K` PF / Dec | `64K` PF / Dec | `128K` PF / Dec | `c=8` Agg Sust / E2E |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TP=8** | **Phase-1B (`4951a301`, 2026-11-29)** · pre-NVFP4 drafter\* (`256K` ctx) | `65.1 s` | **`124.0`** / `96.0 tok/s` | `94.7` / **`80.1 tok/s`** | `3,137` / `83.5` | `2,887` / `73.6` | `2,524` / **`71.3`** | `1,807` (`63.5 s`) / `58.4` | `508.2 / 465.8 tok/s` |

*\*Note on Gemma 4 TP=8:* Track 3 (`fc85df00`, Dec 1) subsequently added the `4/6-MSE` NVFP4 drafter + draft `lm_head` (`+14%` to `+25%` decode & `-19%` to `-55%` TTFT on TP=1 & TP=4). TP=8 has not yet been re-benchmarked with the NVFP4 drafter enabled.

---

## 5. Ling-3.2-Air (`ling32`)

- **Packs:**
  - **ModelOpt NVFP4 + MXFP8 *(recommended)*:** [`timbuksu/Ling-3.2-Air-NVFP4`](https://huggingface.co/timbuksu/Ling-3.2-Air-NVFP4) (`75.3 GB` / `70.1 GiB`, 42L = 35 KDA + 7 MLA + bundled Layer-42 NextN/MTP v2 + 27L ViT; TP=1..8).
  - **Stock Upstream FP8-b128:** [`inclusionAI/Ling-3.2-air`](https://huggingface.co/inclusionAI/Ling-3.2-air) (`129.3 GB`; TP=2..8 — supported, no dedicated E2E benchmark table yet).
- **Default Config:** `--kv-cache bf12` (lossless), `--mtp auto` (NextN/MTP v2 + Sparse-KV draft / exact verify), `--kv-parallel auto` (Helix sequence-sharded MLA KV at `TP>=2, ctx>=64K`), `--hydragen-attn on`, `--prefix-cache on`.

### 5.1 ModelOpt NVFP4 — Single-User, Long-Context & Concurrency Scaling

| Topology | Provenance | Short TTFT | Short Decode (`T=0` / HTML / Story) | Long-Ctx Prefill / Decode | Multi-User Concurrency (`sust / e2e`) | Boot / Cold Load |
| :---: | :--- | :---: | :--- | :--- | :--- | :--- |
| **TP=1** | **Wave 5 (`88b9f418`) + Wave 6 (`0da0d621`, 2026-11-28) + PR #54 (`caa439ef`, 2026-12-01)** | — | **`57.3–58.7 tok/s`** (`--mtp on`) · `41.8 tok/s` (`--mtp off`) | `33K`: PF `370.6` / Dec **`44.5`** (`--mtp on`), `34.7` (`--mtp off`) · `58K`: Dec **`42.6`** (`--mtp on`), `30.7` (`--mtp off`) | `c=16` shared-prefix Hydragen: **`146.6 / 121.0 tok/s`** (`+31.4%` vs non-Hydragen) | Cold NVMe boot: **`60.88 s`** (`1.40×` vs `85.44 s`) |
| **TP=4** | **Track 4A (`29230ad4`, 2026-12-01)** · BM64 W8A8 + TC router + split-K | **`49.1 ms`** | Code **`166.95`** · HTML **`176.56`** · Story (`T=0.85`) **`153.04 tok/s`** | `~13.3K`: **`3,921.1`** (`+34.4%`, TTFT `-1,161 ms`) / **`162.47 tok/s`** | `c=4`: **`300.6 tok/s`** sustained (`+8.6%` sust / `+7.6%` e2e) | — |
| **TP=8** | **Wave 5 (`6bd36d08`) + Wave 7 (`7291e5d0`, 2026-11-28)** · pre-Track 4A\* | **`43 ms`** (`42 ms` `--mtp off`) | **`175.7 tok/s`** (`--mtp on`) · `103.3 tok/s` (`--mtp off`) | 256K MLA Helix kernel (`M=1`): **`182 µs`** (`bf12`) / **`145 µs`** (`fp8`) / **`120 µs`** (`nvfp4`) | `c=8`: `459.0 / 443.9` · `c=16`: `632.1 / 600.3` · `c=32`: `1,234.0 / 604.2` (`TTFT 3,511 ms`) | — |
| **`DP2 × TP4` Elastic Pool** *(8× GB10)* | **Wave 5 (`6bd36d08`, 2026-11-28)** · `16K` ctx, `256` out tok | **`97 ms`** (`c=8`) · **`334 ms`** (`c=32`, `10.5×` lower) | *(TP=4 single-stream speed per replica)* | *(TP=4 prefill speed per replica)* | `c=8`: **`512.3 / 479.1`** · `c=16`: **`755.5 / 701.2`** · **`c=32`: `1,015.1 / 919.8 tok/s`** (`+52%` e2e vs sym TP=8) | — |

*\*Note on Ling-3.2-Air TP=8:* Track 4A (`29230ad4`, Dec 1) subsequently delivered `+34.4%` prefill and `+6.3%` to `+8.6%` decode/concurrency on TP=4; TP=8 has not yet been re-benchmarked post-Track 4A. Supported topologies `TP=2, TP=3, TP=6` (and Stock FP8 `TP=2..8`) have no dedicated E2E benchmark run yet.

---

## 6. Inkling-2-Mini (`inkling2`)

- **Target Pack:** [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`~19 GB` stock NVFP4/MXFP8, 24 physical layers / 48 looped visits, 1M ctx, 23L ViT, bundled `mtp.safetensors` Stock `DSpark`).
- **Recommended Custom Drafter:** [`doth4580/Inkling-2-Mini-DotH-DWarp-v1`](https://huggingface.co/doth4580/Inkling-2-Mini-DotH-DWarp-v1) (`~1.1 GB`, auto-loads 321 MiB `4/6-MSE` NVFP4 `dwarp_nvfp4.safetensors`, activated via `--spec-source dwarp --draft-dir <dir>`, 100% lossless exact target verify).
- **Default Config:** `--inkling2-expert-act native`, `--kv-cache auto` (FP16), lossless `bf12` attn + `bf12` LM head, `--prefix-cache on`.

### 6.1 With Custom `DotH-DWarp-v1` NVFP4 Drafter (`--spec-source dwarp`)

#### A. VeloBenchmark 0.4.2 (`1_DECODE_TEST`, 4-Turn Mixed Session — `0f5d6ae1`, 2026-11-29)

| Topology | Drafter | Median Decode | TPOT | ANSI C (Med) | Python (Med) | Philosophy (Med) | Story (Med / Acc) | Delta vs Stock `DSpark` |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **TP=1** | **`DWarp-v1`** *(vs Stock `56.8`)* | **`73.6 tok/s`** | **`18.2 ms`** | **`94.2 tok/s`** | **`91.7 tok/s`** | **`56.4 tok/s`** | **`43.5 tok/s`** (`22%`) | **`+29.6%`** *(Rust probe: `84.1` vs `45.1` plain, `1.87×`)* |
| **TP=2** | **`DWarp-v1`** *(vs Stock `80.6`)* | **`111.0 tok/s`** | **`11.8 ms`** | **`135.0 tok/s`** | **`151.0 tok/s`** | **`88.9 tok/s`** | **`78.6 tok/s`** (`44%`) | **`+37.7%`** |
| **TP=4** | **`DWarp-v1`** *(vs Stock `122.0`)* | **`168.0 tok/s`** | **`8.7 ms`** | `195.0 tok/s` | `201.0 tok/s` | **`119.0 tok/s`** | **`104.0 tok/s`** (`38%`) | **`+37.7%`** *(TP=4 `c=4`: `233.2` mixed / `352.6` greedy; boot `37 s`)* |

#### B. Latest Track 4B Locked 5-Cell Suite on TP=4 (`29230ad4`, 2026-12-01)

| Topology & Wire Mode | Short TTFT | Code Greedy (`T=0`) | HTML/SVG (`T=0`) | Story (`T=0.85`) | `~12–14K` LongCtx PF / Decode | `c=4` Agg Sustained | Parity |
| :--- | :---: | ---: | ---: | ---: | :---: | ---: | :--- |
| **TP=4 — Default FP32 Wire** | **`85.6 ms`** | **`137.19 tok/s`** | **`122.02 tok/s`** | **`121.61 tok/s`** | **`5,753.4`** / **`151.68 tok/s`** | **`274.0 tok/s`** | 100% bit-exact greedy SHAs |
| **TP=4 — Opt-In `--inkling2-wire-bf16 on`** | **`83.8 ms`** | **`160.52 tok/s`** | **`127.15 tok/s`** | **`122.99 tok/s`** | `5,669.2` / `143.34 tok/s` | **`277.1 tok/s`** | Exact BF16 parity (`+23.1%` code vs P0) |

*Note:* `DWarp-v1` also supports `TP=3, TP=6, TP=8` (same CLI flags); E2E benchmarks for `DWarp-v1` at TP=3/6/8 are not yet separately tabulated.

### 6.2 With Bundled Stock `DSpark` (`mtp.safetensors`) — Full TP=1..8 & Elastic Pool Scaling

| Topology | Provenance | Short / Code Decode | Story / Copy-Edit | Long-Ctx Prefill / Decode | Multi-User Concurrency (`sust / e2e`) | Boot / Notes |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **TP=1** | VeloBench + Strata W3 (`b8b6c77a`, 2026-11-29) + PR #54 (`caa439ef`, 2026-12-01) | VeloBench med `56.8` · Strata `greedy_code` `55.8–57.4` | Story `41.7` · `copy_edit_sampled` **`114.8`** | `32K` Dec: **`96.7`** (`T=0`) / `60.4` (sampled) · `100K` Dec: **`96.0`** (FP16 & FP8 KV) | — | Cold NVMe boot (`stage-cache off`): **`17.83 s`** (`14.0 s` wt, `1.39×`) |
| **TP=2** | VeloBench (2026-11-29) & `v0.7.10` (2026-11-24) | VeloBench med **`80.6`** (ANSI C `131`, Python `137`) | Story `65.6` | `5.5K` SP PF: **`3,766`** | `c=4`: `83.2` (`v0.7.10`) | — |
| **TP=3** | `v0.7.10` (2026-11-24) | `c=1`: **`62.4`** | — | `5.5K` PF: `3,810` (FP32) / **`4,178`** (BF16 Ulysses) | `c=4`: **`167.2`** | — |
| **TP=4** | VeloBench + Strata W3 (`b8b6c77a`, 2026-11-29) | VeloBench med **`122.0`** (ANSI C `198`, Python `208`) | Story `90.0` · `copy_edit_greedy` **`188.0`** | `32K` Dec: **`209.6`** (`T=0`) / `130.8` (sampled) | `c=4`: **`212.5`** | — |
| **TP=6** | `v0.7.10` (2026-11-24) | `c=1`: **`70.6`** | — | `5.5K` PF: `4,637` / **`5,086`** (BF16) · `16K` PF: `4,475` / **`4,887`** | `c=4`: **`193.8`** | — |
| **TP=8** | Overnight Cert (`4951a301`, 2026-11-29) + Wave 5 (`6bd36d08`, 2026-11-28) | Code **`208.9`** (`T=0`) / **`162.7`** (sampled) | Story **`142.0`** (`T=0`) / **`118.6`** (sampled) | `8K`: **`7,869`** / **`157.2`** · `32K`: **`7,862`** / **`166.0`** · `64K`: **`7,366`** / `105.1` · `128K`: **`6,667`** / **`106.8`** | `c=8`: **`647.2 / 534.7`** · `c=16`: `894.6 / 729.8` · `c=32`: `787.7` e2e (`TTFT 5,346 ms`) | Warm boot: **`35.5 s`** |
| **Elastic Pool** *(8× GB10)* | Wave 5 (`6bd36d08`, 2026-11-28) | `DP2×TP4` `c=1`: `123.9` · `DP4×TP2` `c=1`: `104.1` | — | — | `DP2×TP4` `c=32`: **`1,128.0`** e2e (`935 ms` TTFT) · `DP4×TP2` `c=32`: **`2,028.8 sust / 1,068.7 e2e`** (`638 ms` TTFT) | See §13 for full pool breakdown |

---

## 7. Inkling-2-Small (`inkling2`)

- **Packs:**
  - **Stock Native NVFP4/MXFP8 *(recommended for 4–8 nodes)*:** [`thinkingmachines/Inkling-2-Small`](https://huggingface.co/thinkingmachines/Inkling-2-Small) (`393.5 GB` / `366.5 GiB`, 48L, 384E top-8, bundled 5L/8-tap MTP, 23L ViT, 1M ctx; TP=4/6/8).
  - **Community EXL3 `mul1` 3.48 bpw:** [`0xSero/Inkling-2-Small-EXL3-3.48bpw`](https://huggingface.co/0xSero/Inkling-2-Small-EXL3-3.48bpw) (`273.8 GB` / `255.0 GiB`, fits TP=3/4/6/8).

### 7.1 Stock Native NVFP4/MXFP8 — TP=8 (100% Lossless Default: FP16 KV + `bf12` Attn/Head)
*Source: Velo-Fabric Wave 4B/8 Final (`7291e5d0`, 2026-11-28) & Overnight Cert (`4951a301`, 2026-11-29).*

| Metric (`TP=8`, `8× GB10`, 100% Lossless Default) | Measured Result | Notes |
| :--- | ---: | :--- |
| **Warm 8-Box Boot (`65K` / `524K` ctx)** | **`14.4 s`** / **`15.7–16.0 s`** | `O_DIRECT` stage cache (`5.99 GB/s` NVMe) |
| **Code Greedy (`Rust 1536t` / `512t`)** | **`112.2`** / **`108.0 tok/s`** | `0-ULP` exact SHA parity |
| **Code Sampled (`T=0.85`)** | **`95.4 tok/s`** | Exact target distribution |
| **Prose / Story (`T=0` / `T=0.85`)** | **`79.6`** / **`71.2 tok/s`** | `80.9 tok/s` peak |
| **`8K` / `32K` / `64K` / `128K` Prefill (`tok/s`)** | **`3,282`** / **`3,416`** / **`3,287`** / **`2,996`** | Ulysses SP + Pre-Quant SP MoE AG |
| **`8K` / `32K` / `64K` / `128K` Decode (`tok/s`)** | **`72.1`** / **`69.9`** / **`67.5`** / **`61.4`** | Full FP16 KV |
| **`495K` Ultra-Long Context Prefill / Decode** | **`1,512.4`** / **`89.9 tok/s`** | Full FP16 KV, 0 sparsity, TC `6Q` verify |
| **`c=8` Agg Sustained / E2E** | **`246.2`** / **`208.5 tok/s`** | `--max-batch 8` |
| **`c=16` Agg Sustained / E2E** | **`342.4`** / **`273.4 tok/s`** | `--max-batch 16`, graphed `draft_multi` |

- **Opt-In Speed / VRAM Levers on TP=8** *(Strata W3 A/B harness `b8b6c77a`, 2026-11-29, `--history-drafts off`; default OFF because outputs shift slightly; 3/3 tool calling PASS on all)*:
  - **Lossless Default:** `51.4 GiB/rank` | Code Greedy `70.3 tok/s` | Copy-Edit Sampled `157.1 tok/s`
  - **`--inkling2-mxfp8-to-nvfp4` (L40–47 `4/6-MSE`):** **`46.5 GiB/rank`** (`-38 GiB` cluster) | Code Greedy **`90.3 tok/s`** (`+28.6%`) | Copy-Edit **`185.7 tok/s`** (`+18.2%`)
  - **`--inkling2-tail-skip 0.08` (prune weak ranks 6–8):** `51.4 GiB/rank` | Code Greedy **`98.5 tok/s`** (`+40.2%`) | Copy-Edit **`197.9 tok/s`** (`+26.0%`)
- *Supported Native topologies without dedicated E2E runs yet:* `TP=4` (requires `--kv-cache fp8` + recommended `--inkling2-mxfp8-to-nvfp4`) and `TP=6`.

### 7.2 Community EXL3 `mul1` 3.48 bpw (`0xSero/Inkling-2-Small-EXL3-3.48bpw`)
*Source: EXL3 `mul1` validation (`eb6c3cbe`, 2026-11-27).*

| Topology | Code Greedy (`T=0`) | Code Sampled | Copy-Edit | Notes |
| :---: | ---: | ---: | ---: | :--- |
| **TP=3** | `25.59 tok/s` | `24.11 tok/s` | — | Minimum topology (`~91 GiB`/rank) |
| **TP=4** | `33.52 tok/s` | `32.09 tok/s` | `68.07 tok/s` | `~69 GiB`/rank |
| **TP=6** | — | — | — | Supported (`~46 GiB`/rank); not E2E benchmarked |
| **TP=8** | **`45.80 tok/s`** | **`45.28 tok/s`** | **`89.44 tok/s`** | `~35 GiB`/rank |

---

## 8. Qwen3.8-Flash-Next EXL3 (`exl3_serve`)

- **Pack:** [`doth4580/Qwen3.8-Flash-Next-EXL3-3.05bpw-DotH-MTP`](https://huggingface.co/doth4580/Qwen3.8-Flash-Next-EXL3-3.05bpw-DotH-MTP) (`86.2 GB` / `80.3 GiB`, `kv=q8`, bundled DotH-MTP `k=7`, BF16 ViT, 256K ctx). Also supports `4.05bpw-DotH-MTP` (`~0.86×` 3.05 bpw rate at TP=1/2, `~120 tok/s` at TP=4).
- **Topology Geometry:** `TP=1, 2, 4, 6, 8` (`TP=3` unsupported by `num_kv_heads=2` / `kv_span`).
- **Source:** Release Regression Cert (`abe245e5`, 2026-11-30) + PR #54 `io_uring` integration (`978772c0`, 2026-11-30, `ctx=65536`, `24.3K` needle).

| Topology | Boot (`io_uring` / prior) | Free RAM (Head) | Code Greedy (`T=0`) | Code Sampled (`T=0.85`) | Story (`T=0.85`) | Prefix Hit TTFT (`~3.8K`) | `c=4` Agg Sust / E2E | `24.3K` LongCtx PF / Decode |
| :---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **TP=1** | **`147 s`** *(was `376 s`)* | `37.0 GiB` | `58.8–59.7 tok/s` | `60.0 tok/s` | `56.8 tok/s` | `2,687 → 145 ms` | `95.0–95.9 / 84.2 tok/s` | `1,779` / `122.3–124.3 tok/s` |
| **TP=2** | `736 s` *(pre-PR #54)* | `37.1 GiB` | `102.4 tok/s` | `91.6 tok/s` | `86.7 tok/s` | `1,353 → 106 ms` | `154.5 / 135.7 tok/s` | `2,935` / `166.1 tok/s` |
| **TP=4** *(sweet spot)* | **`230 s`** *(was `585 s`)* | `50.9 GiB` | **`127.7 tok/s`** *(ANSI C `>220`)* | `105.2–113.5 tok/s` | **`104.5–105.3 tok/s`** | `1,069 → 107 ms` | **`191.3 / 145.7 tok/s`** | `3,704` / **`196.3 tok/s`** |
| **TP=6** | `669 s` *(pre-PR #54)* | `56.4 GiB` | `115.2 tok/s` | **`124.6 tok/s`** | `94.8 tok/s` | `1,074 → 89 ms` | `184.5 / 142.5 tok/s` | `3,689` / `134.4 tok/s` |
| **TP=8** | `480 s` *(warm `158 s`)* | `57.5 GiB` | `112.7 tok/s` | `104.8–109.7 tok/s` | `86.3–91.7 tok/s` | **`957 → 93 ms`** | `138.7 / 120.0 tok/s` | **`4,209`** / `113.4 tok/s` |

- **TP=8 Extended Context & `c=8`** *(Overnight Cert `4951a301`, 2026-11-29)*:
  - `8K` PF / Dec: `4,048` / `124.8 tok/s`
  - `32K` PF / Dec: `4,057` / `101.3 tok/s`
  - `64K` PF / Dec: `3,973` / `125.2 tok/s`
  - `128K` PF / Dec: **`3,807` / `101.9 tok/s`**
  - **`c=8` Agg Sustained / E2E:** **`282.3` / `270.0 tok/s`**

---

## 9. Qwen3.8-Flash-Next FP4-Local (`fp4l_fwd`)

- **Pack:** [`doth4580/Qwen3.8-Flash-Next-FP4-Local-DotH-MTP`](https://huggingface.co/doth4580/Qwen3.8-Flash-Next-FP4-Local-DotH-MTP) / [`nvidia/Qwen3.8-Flash-Next-FP4-Local`](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local) (`97–103 GB`, ModelOpt NVFP4 experts + MXFP8 dense + BF16 head/MTP sidecar, `kv=q8`, 256K ctx).
- **Topology Geometry:** `TP=1, 2, 4, 6, 8` (`TP=3` unsupported; TP=6 odd-`N=9` fixed in `f4961812`).
- **Source:** Release Regression Cert (`abe245e5` / TP=6 `f4961812`, 2026-11-30; `ctx=65536`; TP=1 auto-fit `batch=3`, TP=2/4/6/8 `batch=4`) + Track 2 TP=1 (`d7adb4c5`, 2026-12-01).

| Topology | Boot *(pre-PR #54)* | Free RAM (Head) | Code Greedy (`T=0`) | Code Sampled (`T=0.85`) | Story (`T=0.85`) | Prefix Hit TTFT (`~3.8K`) | `c=4` Agg Sust / E2E | `24.3K` LongCtx PF / Decode |
| :---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **TP=1** | `278 s` | `24.7 GiB` | `40.7 tok/s` | `37.0 tok/s` | `35.0 tok/s` | `3,298 → 224 ms` | `88.4 / 51.4 tok/s` | `1,843` / `62.4 tok/s` |
| **TP=2** | `1,062 s` | `28.5 GiB` | `78.7 tok/s` | `76.5 tok/s` | `60.4 tok/s` | `1,393 → 168 ms` | `131.9 / 102.0 tok/s` | `3,042` / `99.3 tok/s` |
| **TP=4** | `710 s` | `45.7 GiB` | **`95.3 tok/s`** | `73.0 tok/s` | `78.2 tok/s` | `1,080 → 154 ms` | `134.2 / 100.9 tok/s` | `3,734` / `107.5 tok/s` |
| **TP=6** | `247 s` *(warm)* | `53.4 GiB` | `90.9 tok/s` | **`79.2 tok/s`** | **`84.6 tok/s`** | `1,088 → 141 ms` | **`136.3 / 105.6 tok/s`** | `3,724` / **`137.7 tok/s`** |
| **TP=8** | `679 s` | `53.6 GiB` | `87.8 tok/s` | `73.2 tok/s` | `83.0 tok/s` | **`956 → 151 ms`** | `106.0 / 93.3 tok/s` | **`4,300`** / `116.1 tok/s` |

- **Track 2 TP=1 Gains (`d7adb4c5`, 2026-12-01, locked 5-cell ~12K–14K, 100% bit-identical SHAs):**
  - `long_ctx` Prefill: **`1,696.2 tok/s`** (`+7.9%` vs `1,572.1`, TTFT `-618 ms`) | Short TTFT: **`302.6 ms`** (`-23.8%` vs `397.0 ms`) | Code Greedy `39.85` (`+1.6%`) | HTML/SVG `39.61` (`+1.3%`) | Story `36.53` | `long_ctx` Decode `52.18` | `c=4` `114.9 sust / 49.3 e2e` (`+10.5%` e2e).
- **Cross-TP Parity:** Greedy code output verified **100% byte-for-byte identical** across **all 5 topologies** (`TP=1, 2, 4, 6, 8`).

---

## 10. Qwen3.8-27B (`batch`/`gpu` NVFP4 & EXL3)

- **Packs:**
  - **NVFP4-FULL *(recommended)*:** [`doth4580/Qwen3.8-27B-NVFP4-FULL`](https://huggingface.co/doth4580/Qwen3.8-27B-NVFP4-FULL) (`16.3 GB`) + [`doth4580/Qwen3.8-27B-DFlash2-NVFP4-RTNcal-FIXED`](https://huggingface.co/doth4580/Qwen3.8-27B-DFlash2-NVFP4-RTNcal-FIXED) (`1.63 GB`) or bundled MTP.
  - **Official FP8:** [`Qwen/Qwen3.8-27B-FP8`](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) (`30.9 GB`, use `--df2-round-shard off`; supported across TP=1/2/4, no dedicated E2E benchmark table yet).
  - **EXL3 3.05 / 3.5 bpw:** [`doth4580/Qwen3.8-27B-exl3-3.05bpw`](https://huggingface.co/doth4580/Qwen3.8-27B-exl3-3.05bpw) (`13.6 GB`).

### 10.1 Qwen3.8-27B `NVFP4-FULL` — Scaling Across TP=1, 2, 3, 4, 6, 8

| Topology | Drafter / Config | Code Greedy (`T=0`) | Code Sampled | Story (`T=0` / Sampled) | Long-Ctx Prefill / Decode | Multi-User Concurrency | Provenance |
| :---: | :--- | ---: | ---: | :---: | :--- | :--- | :--- |
| **TP=1** | DFlash 2 (`kv=bf16`) | `29.3 tok/s` *(agent `39.3` w/ `--mtp-lanes-sampled`)* | — | — | — | `c=4`: `60` · `c=8`: `86–88` · `c=16`: **`149`** agg | `59590c13` (2026-11-15) |
| **TP=2** | DFlash 2 (`block 16`, `rshard off`) | **`39.1 tok/s`** | **`43.3 tok/s`** | — | — | — | `e68f8564` (2026-11-27) |
| **TP=3** | DFlash 2 | **`39.4 tok/s`** | `33.4 tok/s` | — | — | — | Waves 1–3 (2026-11-27) |
| **TP=4** | DFlash 2 (`block 16`) | **`69.4 tok/s`** | **`52.3 tok/s`** | — | — | — | `e68f8564` (2026-11-27) |
| **TP=4** | Bundled MTP (`256K` ctx, warm boot `56.1 s`) | `56.0 tok/s` | `40.3 tok/s` | `50.4` / `42.9` | `8K`: **`2,053`** / `40.0` · `32K`: `1,931` / `35.2` · `64K`: `1,518` / `27.8` · `128K`: `1,493` / `30.6` | `c=8`: **`228.0 / 214.0 tok/s`** (`sust / e2e`) | Overnight Cert `4951a301` (2026-11-29) |
| **TP=6** | DFlash 2 | `41.2 tok/s` | `38.8 tok/s` | — | — | — | Waves 1–3 (2026-11-27) |
| **TP=8** | DFlash 2 (`rshard off` / `rshard on`) | `57.0` / **`65.8 tok/s`** | **`63.3`** / `58.2 tok/s` | — | `256K` ctx (`rshard off`): `48.0` / `43.8` | — | `e68f8564` (2026-11-27) |
| **TP=8** | Bundled MTP | **`72.2 tok/s`** | **`66.6 tok/s`** | — | — | — | `e68f8564` (2026-11-27) |

### 10.2 Qwen3.8-27B EXL3 *(Older October 2026 Baseline)*

| Topology | Pack & Drafter | Decode (`tok/s`) | Provenance |
| :---: | :--- | ---: | :--- |
| **TP=1** | `3.05 bpw` (DFlash 2 / MTP VeloBench) | `28.4–36.4` (DF2) · **`51.8`** (MTP VeloBench) | Oct 2026 baseline |
| **TP=2** | `3.05 bpw` / `3.5 bpw` | `33.9–34.8` (`3.05`) · **`60.3`** (`3.5`) | Oct 2026 baseline |
| **TP=4** | `3.05 bpw` | `52.2–53.7` | Oct 2026 baseline |

---

## 11. Qwen3.5 / Qwen3.6 Family & Drop-Ins

Covers **Qwen3.6-35B-A3B**, **Qwen3.5-0.8B through 122B-A10B**, and compatible Qwen3.5-architecture drop-ins (`Ornith-1.5-122B`, `Kwaipilot-KAT-Coder-V2.5-Dev`, `VeriLoop-E2`).

| Model & Pack | Topology | Code Greedy (`T=0`) | Sampled / Story | Prefill / Prefix Cache | Concurrency (`c=4` sust / e2e) | Provenance & Freshness |
| :--- | :---: | ---: | ---: | :--- | :---: | :--- |
| **Qwen3.6-35B-A3B EXL3 3.5 bpw** (`kv=q8`) | **TP=2** | `80.6 tok/s` | **`124.7 tok/s`** | — | — | `30a9e7bc` (2026-11-27) |
| **Qwen3.6-35B-A3B EXL3 3.5 bpw** (`kv=q8`) | **TP=4** | `82.9 tok/s` | **`117.6 tok/s`** | — | — | `30a9e7bc` (2026-11-27) |
| **Qwen3.6-35B-A3B EXL3 3.5 bpw** (`kv=q8`) | **TP=8** | **`138.2 tok/s`** | **`145.0 tok/s`** | — | — | `e68f8564` (2026-11-27) |
| **Qwen3.6-35B-A3B NVFP4-MIXED + DFlash** | **TP=1** | `70.1–80.1 tok/s` | — | `2K` PF: `1,045 tok/s` | — | *Oct 2026 baseline* |
| **Qwen3.6-35B-A3B NVFP4-MIXED + DFlash** | **TP=2** | `84.3–98.3 tok/s` | — | — | — | *Oct 2026 baseline* |
| **Qwen3.6-35B-A3B NVFP4-MIXED + DFlash** | **TP=4** | `84.2–100.5 tok/s` | — | `2K` PF: `1,248 tok/s` | — | *Oct 2026 baseline* |
| **Qwen3.5-122B-A10B NVFP4-MIXED** | **TP=1** | `25.5–26.2 tok/s` *(plain)* | — | — | — | *Oct 2026 baseline* |
| **Qwen3.5-122B-A10B NVFP4-MIXED** | **TP=2** | `46.1 tok/s` *(code)* | `32.6 tok/s` *(prose)* | `2K` PF: `504 tok/s` | `c=4`: `14.5–15.0` / lane | *Oct 2026 baseline* |
| **Qwen3.5-9B NVFP4-MIXED** | **TP=2** | `77.2 tok/s` | `94.1 tok/s` | — | — | `30a9e7bc` (2026-11-27) |
| **Qwen3.5-9B NVFP4-MIXED** | **TP=3** | `72.1 tok/s` | `79.8 tok/s` | — | — | `30a9e7bc` (2026-11-27) |
| **Qwen3.5-9B NVFP4-MIXED** | **TP=4** | `102.0 tok/s` | **`130.7 tok/s`** | — | — | `30a9e7bc` (2026-11-27) |
| **Qwen3.5-9B NVFP4-MIXED** | **TP=6** | `78.2 tok/s` | `87.6 tok/s` | — | — | `30a9e7bc` (2026-11-27) |
| **Qwen3.5-9B NVFP4-MIXED** | **TP=8** | **`108.2 tok/s`** | `124.1 tok/s` | — | — | `30a9e7bc` (2026-11-27) |
| **Qwen3.5-9B EXL3 3.5 bpw** | **TP=8** | `98.0 tok/s` | **`128.1 tok/s`** | — | — | `30a9e7bc` (2026-11-27) |
| **Qwen3.5-4B NVFP4-MIXED** | **TP=1 / 2 / 4** | `56.4` / `68.8` / `73.6 tok/s` | — | — | — | *Oct 2026 baseline* |
| **Qwen3.5-2B NVFP4-MIXED** | **TP=1 / 2 / 4** | `95.7` / `104.9` / `101.7 tok/s` | — | — | — | *Oct 2026 baseline* |
| **Qwen3.5-0.8B NVFP4-MIXED** | **TP=1** | **`270.7 tok/s`** | `217.4` (`code`) / `203.6` (`story`) | Pfx `~3.8K`: `260 → 40–42 ms` (`6.5×`, boot `3 s`) | **`706.4 / 582.8 tok/s`** | Release Cert `abe245e5` (2026-11-30) |

---

## 12. Tencent Hy3 295B-A21B NVFP4 *(Preview)*

- **Pack:** [`doth4580/Tencent-Hy3-295B-A21B-NVFP4`](https://huggingface.co/doth4580/Tencent-Hy3-295B-A21B-NVFP4) (`169.6 GB` / `157.9 GiB`, 12 shards).
- **Verified Configuration:** `TP=2` (`--kv-cache q4 --mxfp4 on --mtp off --prefix-cache off --moe-no-fold --max-seq-len 262144`).

| Topology | Weights / Rank | KV / Rank (`256K`, `q4`) | Single-User Decode | Status |
| :---: | ---: | ---: | ---: | :--- |
| **TP=2** | `~80.2 GB` | `~30.0 GB` (`~118.2 GB` total) | **`~25 tok/s`** | Verified preview baseline (`HY3_SETUP.md`) |

---

## 13. GLM-5.3-Flash & GLM-5.3 (`glm53`, MLA + DSA + KDA MoE)

- **Packs:** [`doth4580/GLM-5.3-Flash-VeloQ1-2.25bpw`](https://huggingface.co/doth4580/GLM-5.3-Flash-VeloQ1-2.25bpw) (`97.64 GiB`, fits `1× GB10`), `zai-org/GLM-5.3-Flash` (`EXL3` / `BF16`), plus the full non-Flash `GLM-5.3` (`744B-A40B`, `rope_dim=64`) `EXL3-K4-MC` (`~367 GiB`) / `zai-org/GLM-5.3-BF16`.
- **Drafter:** [`doth4580/GLM-5.3-Flash-DFlash2-LiteTree`](https://huggingface.co/doth4580/GLM-5.3-Flash-DFlash2-LiteTree) (`2.19 GiB`); full `GLM-5.3` pairs with `incoai/GLM-5.3-DFlash2` (`~2.4 GiB`).
- **Flags:** `--glm53-litetree auto --kv-cache bf12 --kv-pool lazy --prefix-cache on --max-batch 32 --max-seq-len 262144 --max-tokens 65536`.

| Topology | `T=0.0` Greedy | `T=0.6` / `T=1.0` Sampled | Warm boot |
| :---: | ---: | ---: | ---: |
| **TP=1** (`1× GB10`) | — | `41.8` (`T=0.6`) | — |
| **TP=4** | — | `107.2` (`T=0.6`) · `87.3` (`T=1.0`) | `9.5 s` |
| **TP=8** | **`155.0`** | **`150.7`** (`T=0.6`) · **`117.5`** (`T=1.0`) | `8.4 s` |

- `256K` Sieve FP8 FlashMLA (`bf12 -> e4m3` union-only MLA conversion) across `32` concurrent lanes. `TP=2/3/6` supported with identical flags.
- **GLM-5.3 non-Flash (`744B-A40B`):** supported on `TP=4, 6, 8`; **no live E2E benchmark published yet** — cells are `—`, not estimates.

---

## 14. Tencent Hy4-flash (`hy4flash`)

- **Packs:** `VeloQ1-3.35bpw-Quality` (`70.6 GiB`) and `2.00bpw-Speed` (`47.0 GiB`); both ship the bundled 5-layer `DFly2` block-diffusion speculator (zero-retrain `DWarp`).
- **Architecture:** `42`-layer hybrid `Indexed-Sparse MLA + SWA-512 + 4-stream IHC4 + Latent-MoE + 4-layer External Engram + Vision ViT`.
- **Flags:** `TP=1` solo, or `TP=2/4/8` over Velo-Fabric RoCEv2.

| Workload | Measured |
| :--- | :--- |
| Solo Code `T=0.7` (`TP=1`) | **`39.1 tok/s`** |
| Solo Code `T=0.7` (`TP=2`) | **`63.5 tok/s`** (faster than `T=0.0` greedy while lossless) |
| `c=4` (`TP=2`) | `70.5 tok/s` |
| `c=8` (`TP=2`) | **`76.0 tok/s`** |
| Vision ViT `1024×1024` (`4096`-patch) | `1.77 s` |
| Context | `320K` ctx + 4-layer External Engram, `~11.7 GiB` auto Engram RAM cache |

---

## 15. Mistral NemoChonk (`nemochonk`)

- **Packs:** [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (`59.0 GiB`, fits `1× GB10` or `1× 96 GB RTX PRO 6000`) and [`doth4580/NemoChonk-Flash-422B-A24B-Pruned-MXFP4`](https://huggingface.co/doth4580/NemoChonk-Flash-422B-A24B-Pruned-MXFP4) (`206.5 GiB`).
- **Drafter:** [`doth4580/NemoChonk-Nano-95B-A7B-DWarp-v25`](https://huggingface.co/doth4580/NemoChonk-Nano-95B-A7B-DWarp-v25) (`1.30 GiB`, `OPQSpec NVFP4` `0.58 GiB` VRAM or `BF16`/`BF12`).
- **Architecture:** hybrid `GDP-J3 + DSA + Latent-MoE` + `30`-layer Pixtral vision (`vid_pool=2x` on rank 0).

### 15.1 `v0.9.0` Baseline (`ed5b4c11`, `2026-12-25`)

| Topology | Code / Long-DSA Decode | Prose Decode (`T=0.0 / T=1.0`) | `c=4 / 8 / 16` Code (`T=1.0`) | `c=32` Aggregate |
| :---: | ---: | ---: | ---: | ---: |
| **TP=1** | `59.9` Code · `51.3` long-DSA (`T=1.0`) · `53.7` `c1` (`T=0.0` `NVFP4`) | `38.3` / `33.3` (`NVFP4`) · `37.0` / `31.8` (`BF12`) | `97.4` / `136.2` / `194.5` (`BF12`) | **`331.2`** (`T=1.0`) / `352.3` (`T=0.0`, `BF12`) · `273.1` (`NVFP4`) |
| **TP=2** | `78.8` (`T=1.0`) / `88.0` (`T=0.0`) · `128.9` (`32K` `T=1.0`) | `58.9` / `52.1` | `157.7` / `222.8` / `346.7` | **`576.7`** (`T=1.0`) / `592.6` (`T=0.0`) |
| **TP=4** | `107.9` (`T=1.0`) / `127.2` (`T=0.0`) · **`136.9`** (`16K` `T=1.0`) | **`84.3` / `73.8`** | `228.9` / `301.7` / `442.0` | **`640.9`** (`T=1.0`) / `636.3` (`T=0.0`) |

### 15.2 `v0.9.1` Single-Box Roofline, Default Memory Footprint & Stability (`feat/nemochonk-lossless-frontier` / `1a7f172b6`, `2026-12-26`)

| Measurement (GB10 `TP=1`, `bf12` Default, `--dense-w2-col`/`--moe-w2-col`/`--moe-w1-bp` Opt-In Off) | Measured Result |
|---|---|
| **Staged Weight VRAM (`live_nano_roofline_profile`, `1× GB10`)** | **`54.04 GiB`** *(reclaims `-23.11 GiB` vs `77.15 GiB` with duplicate col-sparse buffers loaded)* |
| **Graphed Trunk / LM-Head / MTP (`live_nano_roofline_profile`, `1× GB10`)** | Trunk `m=1`: **`34.60 ms`** (`28.91 tok/s` plain, was `51.41 ms`) · `m=4`: **`43.27 ms`** (was `94.90 ms`) · `MTP m=1`: **`1.35 ms`** (`4.06 ms` `x3`, was `2.38 ms`) · TC Prefill: `1,912` (`m=512`) / **`2,470 tok/s`** (`m=2048`) |
| **`1024`-Token `DWarp-v25` `bf12` vs `bf16` (`1× GB10`, `2026-12-26`)** | `bf12` (`0.92 GiB`): **`59.66`** (`C T=0`) / **`57.22`** (`C T=1.0`) / **`37.50`** (`Prose T=0`) / **`33.46 tok/s`** (`Prose T=1.0`); `bf16`: `58.18` / `52.90` / `37.09` / `30.02 tok/s` |
| **Long-Context & Multi-Lane `MTP` Stability (`1a7f172b6`, `1× GB10`)** | `8K` (`9,999`) -> `28K` (`33,785, cached=8,190`) -> `55K` (`67,445, cached=8,190`) -> `110K` (`130,751`) + `c=8` `MTP` `T=1.0` (**`144.7 tok/s`** agg, `768` tok); `0` errors under `compute-sanitizer --tool memcheck` (`13/13` GPU suites, incl. `#81`/`#82` `s_ties > 512`) |

**RTX PRO 6000 (96 GB, `x86_64-sm120f`, **PREVIEW - BETA**):** `Nano-95B` + `DWarp-v25` was measured live — see `docs/RTX_BLACKWELL_PERFORMANCE_PREVIEW.md` §2.4 (`1_FULL_TEST` 14 turns through `166K` prompt tokens; `c=32: 1,467 tok/s`, `c=16: 1,070`, `c=8: 985`, `c=4: 775`; `192K` prefill `13,274 ptok/s`). Topology was not recorded in that session, so it is not attributed to `TP=1` or `TP=2` here.
- **NemoChonk-Flash-422B-A24B:** supported on `TP=2..8`. Pre-fix `v0.9.0` (`ed5b4c11`, `2026-12-26`) `TP=8` `1_FULL_TEST` completed Turns 1–10 (`83.2`–`92.7 tok/s` wall-inclusive on initial Code turns, `62.8`–`67.3 tok/s` Philosophy/Story/Reasoning, `27.8K` Turn 10 at `cached=8192`) before hitting the `55.5K` Rank-2 bug resolved in `v0.9.1` (`1a7f172b6`). Clean full post-`1a7f172b6` cluster sweeps remain pending — headline table cells stay `—`.

---

## 16. Meta Muse-Glimmer-1.5-30B (`museglimmer`)

- **Packs:** `NVFP4` (`17 GiB`) or `BF16` (`BF12`) trunk, plus the official 5-layer `DFlash2` assistant and the `50`-layer image/video ViT.
- **Architecture:** `52`-layer dense multimodal.

| Topology | Math | Code | `c=8` | Context |
| :---: | ---: | ---: | ---: | :--- |
| **TP=1** | `103.2–110.4` | `60.5–74.7` | — | `256K`–`1M` ctx + image & video ViT |
| **TP=2** (RoCEv2) | **`180.0–184.5`** | **`118.1`** | **`241–250`** | `12.0 s` boot |

- `TP=3, 4, 6, 8` and RTX Blackwell (`x86_64`) supported with the same flags.

---

## 17. Qwen4-35B-A3B (`qwen4`)

- **Packs:** `VeloQ2-4.00bpw` *(recommended all-around)*, `VeloQ2-4.50bpw-bf16ple`, `VeloQ1-2.26bpw`, `Asym-TFQ5` (`2.33–4.00 bpw`), official `FP8` (`60.16 GB`) and unquantized `BF16` (`113.68 GB`).
- **Drafter:** `DotH-DWarp-v2-VeloQ2-PQD` / `DFlash2-NVFP4` / bundled native `MTP.0`.

| Topology | `T=0.0` Greedy | Sampled `T=1.0` | `c=4` | `c=8` |
| :---: | ---: | ---: | ---: | ---: |
| **TP=1** (`VeloQ1-2.26bpw`) | `147.1` | `110.4–167.0` (`DWarp`) | `170.7` | — |
| **TP=2** | — | `197–206` | `232.9` | `306.8` |
| **TP=3** | — | `219.5` | `228.4` | `351.1` |
| **TP=4** | `211.8` | **`264–283`** (`259.2`) | `258.4` | `405.4` |
| **TP=6** | `256.9` | `258.8` | `285.9` | `452.9` |
| **TP=8** | **`280.5`** (`298.8` @131K) | **`275–299.9`** (`dflash2-rq`) | `299.5` | **`490.6`** (`589.4` peak) |

- `250K` prefill `97.7 s` (`2,522 tok/s`, NIAH PASS); `1M` SealKV; `3.70K tok/s` QSA prefill and `0.40 ms` `PrefixPool` restore at `TP=8`.
- **Stock `FP8`:** `TP=1` `47.9 tok/s` (`T=1.0`) / `84.9` agg `c=4`; `TP=4` `101.1` / `162.6` agg, `1,573 tok/s` prefill, `169 ms` prefix-hit.
- **Stock `BF16`:** `TP=1` `36.7` / `58.8` agg `c=4`; `TP=4` `72.6` / `112.1` agg.
- **RTX Blackwell (preview):** `5090` `518–664 tok/s`; `TP=2` `c=32` `1,519 tok/s`; `16.9K tok/s` `64K` prefill.

---

## 18. MiniCPM5-15B-A2.5B (`minicpm5`)

- **Packs:** `VeloQ1-4.00bpw` (`KL=0.0237`) or `Asym-TFQ5-3.00bpw` + `DotH-DWarp-v1`; `SealKV` `512K` context.

| Workload | Measured |
| :--- | :--- |
| `TP=8` Math `T=0.7` (`Dyn-EP` + `DWarp-v1`) | **`682.0 tok/s`** (`AL=10.11`, `TTFT 25.6 ms`) |
| `TP=8` Math `T=1.0` | **`621.1 tok/s`** |
| `TP=8` `think` `T=0.7` | `472.9 tok/s` |
| `TP=8` Code `T=0.7` | `368.7 tok/s` |
| `TP=1` Math `T=1.0` | `357.2 tok/s` (`4.6×` AR) |
| `TP=1` `c=32` | `775.4 agg tok/s` |
| Elastic Pool `DP2×TP4` `c=32` `T=0.7` | **`2,351.2 agg tok/s`** |
| Elastic Pool `DP4×TP2` `c=32` | **`2,341.3 agg tok/s`** (`94.2 tok/s/lane`) · `2,238.3` at `T=1.0` |
| Elastic Pool `DP8×TP1` `c=8` | `1,795 tok/s` (`261.5 tok/s/lane`) |
| `33K` NIAH | `2,093` prefill (PASS) |

- Gates: synthetic CPU vs GPU parity `cos 1.000000`, `compute-sanitizer --tool memcheck` `0` errors with `FP8 + SealKV K4V2 + DWarp-v1` and CUDA graphs.

---

## 19. RecursiveSI Flint-v1.1 (`flint`)

- **Model:** `39.8B` total / `2.5B` active MoE coding-agent build (`49` hybrid layers: `35` SWA-513 + `14` NoPE full-attention, `256` routed SwiGLU experts).
- **Packs:** `Flint-v1.1-Asym-TFQ5-3.0bpw` *(recommended)*, official `RecursiveSI/flint-v1.1-nvfp4` (`22.86 GB`), and lossless `RecursiveSI/flint-v1.1` `BF16` (`59.99 GB` -> `Bf12`).
- **Drafter:** `Flint-DFlash2`.

| Pack | `M=1` Decode | `T=1.0` |
| :--- | ---: | ---: |
| `Asym-TFQ5-3.0bpw` (exact spec default) | — | **`165.1` med · `184.9` peak** |
| `RecursiveSI/flint-v1.1-nvfp4` | **`116.1`** | `165.1` |
| `RecursiveSI/flint-v1.1` `BF16`/`Bf12` | `43.2` | `67.0` |
| Plain `M=1` (`--mtp off`) | `116.05` | `113.43` (`52.66` story, `43.16` long) |

- Quality: `-36.7%` held-out Forward-KL vs official `flint-v1.1-nvfp4` (`0.399781` vs `0.631404`, `-51.5%` on `<think>` math) at `-20.2%` size.
- `256` `B=4`, `581` `COPYPF`, `32` lanes. Gates: `--probe-flint-binv` `0.000000e0`, `--probe-flint-dflash2` `cos 0.999918`.

---

## 20. Amazon Ergo 1.1T / 56.9B (`ergo`)

- **Packs:** `doth4580/Ergo-Asym-TFQ5-3.0bpw` (`426.4 GiB`) or `Amazon-FMR/Ergo` native OCP `MXFP4` (`584 GiB`, `65` shards); `Ergo-DSpark` drafter; `SealKV K4V2` (`131,072` ctx).

| Topology | Decode | Prefill | Notes |
| :---: | ---: | ---: | :--- |
| **TP=8** | **`51.1`** (`T=1.0`) / `35–40.8` | **`634–726`** (`24K–41K`) | `SealKV`, `Hub-EP m=20` |
| **TP=4** | — | — | supported |

- Warm prefix hit: **`10,682` effective tok/s** at `564 ms` TTFT. `TP=6` supported.

---

## 21. Kimi-K3.1-Pro (`kimi`)

- **Pack:** `doth4580/Kimi-K3.1-Pro-VeloQ1-1.86bpw` (`665.4 GiB`) + `DSpark-CHALICE-NVFP4` drafter + GPU `MoonViT-V2` vision. `263K` ctx / `64K` out, `TP=8` (`8× GB10`, dual-rail 200GbE RoCEv2).

| Workload (`TP=8`) | Measured |
| :--- | :--- |
| Solo decode `T=1.0` | **`32.2–45.6 tok/s`** |
| Prefill @ `64K` | **`647–782 tok/s`** |
| `c=8` aggregate (`T=1.0`) | **`75.0–80.3 tok/s`** |
| 1080p ViT | `601 ms` |
| `--kv-cache nvfp4-mla` | bf12 / bf16 / nvfp4 MLA, INT8 TC DSA indexer |

---

## 22. Multi-User Elastic Pool (`DP × TP`) Scaling on 8× GB10

When serving 8–32 concurrent users on an 8-box cluster, `--exec-mode elastic-pool --pool-tp <W>` splits the 8 boxes into `DP` independent `TP=W` replicas, trading negligible single-user latency for dramatically higher aggregate throughput and `5.7×–10.5×` lower TTFT.

*Source: Velo-Fabric Wave 5 (`6bd36d08`, 2026-11-28; `16K` ctx, `256` output tokens per request).*

| Model | Cluster Topology (`8× GB10`) | `c=1` Decode | `c=8` E2E / Sust (`TTFT`) | `c=16` E2E / Sust (`TTFT`) | `c=32` E2E / Sust (`TTFT`) | Gain vs Symmetric `TP=8` (`c=32`) |
| :--- | :--- | ---: | :---: | :---: | :---: | :--- |
| **Ling-3.2-Air NVFP4** | Symmetric `TP=8` | **`175.7`** | `443.9 / 459.0` | `600.3 / 632.1` | `604.2 / 1,234.0` (`3,511 ms`) | Baseline |
| **Ling-3.2-Air NVFP4** | **`DP2 × TP4`** (`--pool-tp 4`) | — | **`479.1 / 512.3`** (`97 ms`) | **`701.2 / 755.5`** (`168 ms`) | **`919.8 / 1,015.1`** (**`334 ms`**) | **`+52%` e2e · `10.5×` lower TTFT** |
| **Inkling-2-Mini** *(Stock `DSpark`)* | Symmetric `TP=8` | **`208.9`** | `534.7 / 647.2` *(Nov 29)* | `729.8 / 894.6` | `787.7` e2e (`5,346 ms`) | Baseline |
| **Inkling-2-Mini** *(Stock `DSpark`)* | **`DP2 × TP4`** (`--pool-tp 4`) | `123.9` | **`560.4`** e2e (`267 ms`) | **`794.9 / 1,016.2`** (`512 ms`) | **`1,128.0`** e2e (**`935 ms`**) | **`+43%` e2e · `5.7×` lower TTFT** |
| **Inkling-2-Mini** *(Stock `DSpark`)* | **`DP4 × TP2`** (`--pool-tp 2`) | `104.1` | **`571.1`** e2e (`198 ms`) | `775.3 / 1,462.3` (`339 ms`) | `1,068.7` / **`2,028.8`** (**`638 ms`**) | **`+36%` e2e · `8.4×` lower TTFT** |
| **Inkling-2-Mini** *(Stock `DSpark`)* | **`DP8 × TP1`** (`--pool-tp 1`) | `56.8` | `407.6` e2e | `606.2` e2e | `827.7` e2e (**`525 ms`**) | **`10.2×` lower TTFT** |

---

## 23. Cold-Load (`io_uring` PR #54) & Fast Warm-Boot Reference

`master` @ `caa439ef` includes the universal `io_uring` `ShardReader` + reusable host buffers + UMA-safe eviction sweep across all model loaders (`EXL3`, `DSV4.1`, `FP4L`, `Ling-3.2-Air`, `Inkling-2`, `Gemma 4`, `Naive`), alongside local `O_DIRECT` stage caches where supported.

### 14.1 Cold-Load Speedups (`caa439ef` & `978772c0`, 2026-11-30 / 2026-12-01)

| Model & Topology | Storage / Footprint | Before | **After (`io_uring` PR #54)** | Speedup |
| :--- | :--- | ---: | ---: | :---: |
| **DeepSeek-V4.1-Flash EXL3** (`TP=8`) | Local NVMe, `31.1 GB`/rank | `19 s` trunk (`1.55 GB/s`) · `23 s` total wt | **`7 s`** trunk (**`4.42 GB/s`**) · **`10 s`** total wt | **`2.85×`** trunk / **`2.30×`** total |
| **Qwen3.8-Flash-Next EXL3 3.05 bpw** (`TP=1`) | Local storage, `86.2 GB` | `285 s` wt / `376 s` boot | **`116 s`** wt / **`147 s`** boot | **`2.46×`** wt / **`2.56×`** boot |
| **Qwen3.8-Flash-Next EXL3 3.05 bpw** (`TP=4`) | Local storage, `86.2 GB` | `200 s` wt / `585 s` boot | **`115 s`** wt / **`230 s`** boot | **`1.74×`** wt / **`2.54×`** boot |
| **Ling-3.2-Air NVFP4** (`TP=1`) | Local NVMe, `75.3 GB` | `85.44 s` boot | **`60.88 s`** boot | **`1.40×`** (`-24.6 s`) |
| **Inkling-2-Mini** (`TP=1`, `stage-cache off`) | Local NVMe, `21.3 GB` | `19.4 s` wt / `23.91 s` boot | **`14.0 s`** wt / **`17.83 s`** boot | **`1.39×`** wt / **`1.34×`** boot |
| **Gemma 4 26B-A4B NVFP4** (`TP=1`) | SATA SSD, `16.4 GB` | `58.31 s` boot | **`46.66 s`** boot | **`1.25×`** (`-11.7 s`) |

### 14.2 Warm-Boot Times (Local `O_DIRECT` Stage Cache / Cached Blobs)

| Model & Topology | Warm Boot Time | Notes |
| :--- | :---: | :--- |
| **Inkling-2-Small** (`393.5 GB`, `TP=8`) | **`14.4 s`** (`65K`) / **`15.7–16.0 s`** (`524K`) | `O_DIRECT` stage cache (`5.99 GB/s` NVMe) |
| **Inkling-2-Mini** (`TP=4` DWarp / `TP=8` Stock) | **`37.0 s`** (`TP=4`, `0.5 s` DWarp) / **`35.5 s`** (`TP=8`) | `~13–15 s` steady warm restart |
| **Gemma 4 26B-A4B / 31B NVFP4 / 31B EXL3** (`TP=8`) | **`45.5 s`** / **`~55.0 s`** / **`65.1 s`** | Cached per-rank blobs |
| **Naive-N0.5-Flash** (`140.6 GB`, `TP=8 / 6 / 4 / 2`) | **`~50–58 s`** / **`~75 s`** / **`~106 s`** / **`~210 s`** | `~/.cache/gb10_tp/naive-load/` staged cache |
| **DeepSeek-V4.1-Flash EXL3** (`TP=8`) | **`54.1 s`** *(pre-PR #54)* | Faster on `caa439ef` (`10 s` weight phase) |
| **Qwen3.8-27B NVFP4** (`TP=4`) | **`56.1 s`** | Cached per-rank blobs |
| **Qwen3.5-0.8B NVFP4** (`TP=1`) | **`3.0 s`** | Single-shard NVFP4 |

---

## 24. Coverage, Freshness & `README.md` Authoring Notes

Use these notes when deciding footnotes or follow-up benchmark runs before/after updating `README.md`:

1. **TP=8 Cells That Are Conservative Lower Bounds on `master` (`caa439ef`):**
   - **Gemma 4 26B-A4B & 31B (`TP=8`):** Measured `2026-11-29` (`4951a301`) *before* Dec 1 Track 3 (`fc85df00`) added the load-time `4/6-MSE` NVFP4 drafter + draft `lm_head` (which lifted TP=1 & TP=4 decode by `+14%` to `+25%` and cut TTFT by `-19%` to `-55%`).
   - **Ling-3.2-Air NVFP4 (`TP=8`):** Measured `2026-11-28` (`6bd36d08` / `7291e5d0`) *before* Dec 1 Track 4A (`29230ad4`) added BM64 L2-cached MXFP8 prefill (`+34.4%` prefill on TP=4), BF16 TC router, and split-K decode GEMVs (`+6.3%` to `+8.6%` decode/concurrency on TP=4).
   - **Naive-N0.5-Flash (`TP=2`, `TP=6`, and `TP=8` `64K/120K`):** Measured *before* Nov 30 Wave 6 (`68c816b7`, which lifted TP=4/TP=8 decode by `+13%` to `+166%` and prefill by `+36%` to `+48%`).
2. **Older October 2026 Baselines (Consider Tagging or Re-Running If Featured Prominently):**
   - `Qwen3.8-27B EXL3` (`TP=1/2/4`), `Qwen3.6-35B-A3B NVFP4-MIXED + DFlash` (`TP=1/2/4`), `Qwen3.5-122B-A10B NVFP4-MIXED` (`TP=1/2`), and `Qwen3.5-2B/4B` (`TP=1/2/4`).
3. **Supported Topologies Without Dedicated E2E Benchmark Runs Yet:**
   - **Naive-N0.5-Flash:** `TP=3`
   - **Gemma 4 26B-A4B:** `TP=2, TP=3, TP=4, TP=6` · **Gemma 4 31B NVFP4:** `TP=2, TP=3, TP=6` · **Gemma 4 31B EXL3:** `TP=1, TP=2, TP=3, TP=4, TP=6`
   - **Ling-3.2-Air NVFP4:** `TP=2, TP=3, TP=6` · **Ling-3.2-Air Stock FP8:** `TP=2, TP=3, TP=4, TP=6, TP=8`
   - **Inkling-2-Mini + `DWarp-v1`:** `TP=3, TP=6, TP=8`
   - **Inkling-2-Small Native:** `TP=4, TP=6` · **Inkling-2-Small EXL3:** `TP=6`
   - **Qwen3.8-27B Official FP8:** `TP=1, TP=2, TP=4`
   - **GLM-5.3-Flash:** `TP=2, TP=3, TP=6` · **GLM-5.3 non-Flash (`744B-A40B`):** all topologies (`TP=4, 6, 8` supported, no live E2E benchmark published yet)
   - **Tencent Hy4-flash:** `TP=3, TP=4, TP=6, TP=8` (measured `TP=1` and `TP=2` only)
   - **Mistral NemoChonk-Nano-95B:** `TP=8` (plus full post-`v0.9.1` `1a7f172b6` cluster sweeps across `TP=1..8` & opt-in `--dense-w2-col`/`--moe-w2-col`/`--moe-w1-bp`) · **NemoChonk-Flash-422B-A24B:** full post-`v0.9.1` `1a7f172b6` sweeps (`TP=2..8` supported; headline cells stay `—` until a complete post-fix suite finishes)
   - **Meta Muse-Glimmer-1.5-30B:** `TP=3, TP=4, TP=6, TP=8` (measured `TP=1` and `TP=2`)
   - **Qwen4-35B-A3B:** all `TP=1..8` measured for `Asym-TFQ5`; `VeloQ2-4.00bpw` per-topology sweep outstanding
   - **MiniCPM5-15B-A2.5B:** `TP=2, TP=4, TP=6` single-lane cells (elastic-pool cells exist)
   - **RecursiveSI Flint-v1.1:** `TP=2..8` (measured `TP=1` and `TP=8`)
   - **Amazon Ergo:** `TP=4, TP=6` (measured `TP=8` only)
   - **Kimi-K3.1-Pro:** `TP=1..4, TP=6` not supported/measured — `TP=8` only
   - **Drop-In Qwen3.5 Packs (`Ornith-1.5-122B`, `KAT-Coder-V2.5`, `VeriLoop-E2`, `Qwen3.6-27B`):** Functional drop-ins on the Qwen3.5/3.6 engine; no separate E2E benchmark tables recorded.
4. **`v0.9.0` Family Coverage (added 2026-12-25):**
   - Sections 13–21 and their headline-matrix rows were added on 2026-12-25 from **measured results already published in the `v0.9.0` setup guides and `README.md`** (`docs/usage-guides/*_SETUP.md`), not from a new benchmark run.
   - Provenance for those cells is the guide each came from; the `v0.8.1` harness keys above do **not** apply to them, and commit/date provenance is therefore omitted rather than invented.
   - `Mistral NemoChonk-Nano-95B` on RTX PRO 6000 is documented in `docs/RTX_BLACKWELL_PERFORMANCE_PREVIEW.md` §2.4.
   - Two supported models still carry `—` in the headline matrix: `GLM-5.3` non-Flash (`744B-A40B`) and `Mistral NemoChonk-Flash-422B-A24B`.
5. **`v0.9.1` NemoChonk Updates (added 2026-12-26):**
   - Section 15.1 adds the `v0.9.0` Prose (`Story`) and `c=1..16` measurements from the `DWarp-v25` completion report (`c17e3643d`/`ed5b4c11`, `2026-12-25`).
   - Section 15.2 records directly measured `TP=1` roofline, `54.04 GiB` default staged weight footprint, `bf12` vs `bf16` `1024`-tok prompts, and `8K → 110K` + `c=8` / `compute-sanitizer` verification on `feat/nemochonk-lossless-frontier` / `1a7f172b6` (`2026-12-26`). Full multi-node `1_FULL_TEST` + `c=32` sweeps on `1a7f172b6` remain pending.
