# GLM-5.3-Flash & GLM-5.3 (`VeloQ1-2.25bpw`, `EXL3-K4-MC` & Stock `BF16` + `DFlash2-LiteTree`) — step-by-step setup

This guide walks through bringing up **[zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)** (and full **[zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3)**) on **VeloEngine** (`velo_inference v0.9.0+`) across **all supported Velo-Fabric topologies (`TP=1, 2, 3, 4, 6, 8`)** on NVIDIA GB10 / DGX Spark as well as discrete NVIDIA RTX Blackwell GPUs (including `L1 VRAM + L2 DDR5` tiered MoE streaming via `--expert-tier auto`).

> **Key Architectural & Performance Highlights (`VeloEngine v0.9.0`):**
> - **Single-Box `TP=1` to 8-Box `TP=8` Scaling:** [`doth4580/GLM-5.3-Flash-VeloQ1-2.25bpw`](https://huggingface.co/doth4580/GLM-5.3-Flash-VeloQ1-2.25bpw) compresses the `305.8 GiB` upstream checkpoint down to **`97.64 GiB`** (`3.13×` smaller), fitting comfortably on a **single 128 GB DGX Spark (`TP=1`)** at `256K` context while scaling cleanly to **`117.5 tok/s` (`T=1.0`) / `150.7 tok/s` (`T=0.6`) / `155.0 tok/s` (`T=0.0`)** at `TP=8` (`99.0%` CUDA graph replay, `8.4 s` warm boot).
> - **Lossless `DFlash2 + LiteTree` Speculation (`--glm53-litetree auto`, default ON):** [`doth4580/GLM-5.3-Flash-DFlash2-LiteTree`](https://huggingface.co/doth4580/GLM-5.3-Flash-DFlash2-LiteTree) bundles the block-diffusion `DFlash2` backbone with our `8.0 MB` LSE-renormalized `LiteTree` residual tree-scoring head (`Tree-KDA` `0-ULP` DFS rollback/commit + `Tree-DSA` `kpool=4` ancestor-masked sparse attention + Philox4x32-10 Gumbel Sample-and-Match at `T > 0`), lifting `b=2` branch hit rate `+10.2%..+12.2%` and sampled `T=0.6..1.0` throughput up to **`+18.2%`**.
> - **256K Sieve FP8 FlashMLA & Lazy VMM KV:** Supports lossless `bf12`, `fp8` (Sieve union-only `bf12 -> e4m3` MLA conversion unlocking full `256K` FlashMLA), and `nvfp4` inline MLA KV across `32` concurrent lanes (`--max-batch 32`).

---

## 1. Verified Public Model & Drafter Packs on Hugging Face

### Target Model Packs (Choose One)

| Hugging Face Repository | Format & Variant | On-Disk Size | Topologies | Notes |
| :--- | :--- | :---: | :--- | :--- |
| **[`doth4580/GLM-5.3-Flash-VeloQ1-2.25bpw`](https://huggingface.co/doth4580/GLM-5.3-Flash-VeloQ1-2.25bpw)** *(Recommended)* | **`VeloQ1` 2.25 bpw** (`TFP5` RTAQ+CMPQ+GHA MoE + Gold `BF16` MLA/DSA/KDA core auto-packed to lossless `bf12`) | **`97.64 GiB`** | `TP=1, 2, 3, 4, 6, 8` (GB10) · RTX Blackwell (`--expert-tier auto` or `2× 96 GB`) | Self-contained (`67` files); fits **1× 128 GB GB10** solo with `256K` context |
| **[`wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC-MUL1`](https://huggingface.co/wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC-MUL1)** | `EXL3` 4-bit `mul1` MoE + multi-core (`original` BF16 / compact EXL3 core) | `~163.6 GiB` | `TP=2, 3, 4, 6, 8` | Community EXL3 multi-core pack |
| **[`Mia-AiLab/GLM-5.3-Flash-EXL3-2.5bpw`](https://huggingface.co/Mia-AiLab/GLM-5.3-Flash-EXL3-2.5bpw)** | `EXL3` `2.5 bpw` | `~98 GiB` | `TP=1, 2, 3, 4, 6, 8` | Compact EXL3 variant |
| **[`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash)** / **[`zai-org/GLM-5.3-Flash-BF16`](https://huggingface.co/zai-org/GLM-5.3-Flash-BF16)** | Official Stock Upstream (`BF16`) | `305.81 GiB` | `TP=4, 6, 8` (or `--expert-tier auto`) | Unmodified upstream weights |
| **[`wrldsuksgo2mars/GLM-5.3-EXL3-K4-MC`](https://huggingface.co/wrldsuksgo2mars/GLM-5.3-EXL3-K4-MC)** / **[`zai-org/GLM-5.3-BF16`](https://huggingface.co/zai-org/GLM-5.3-BF16)** | Full **GLM-5.3** (non-Flash `rope_dim=64`) | `~367 GiB` (`EXL3`) | `TP=4, 6, 8` | Pair with [`incoai/GLM-5.3-DFlash2`](https://huggingface.co/incoai/GLM-5.3-DFlash2) |

### Speculative Drafters (`--draft-dir`, 100% Lossless at `T == 0` and `T > 0`)

| Hugging Face Repository | Format & Capabilities | On-Disk Size | Target Pairing |
| :--- | :--- | :---: | :--- |
| **[`doth4580/GLM-5.3-Flash-DFlash2-LiteTree`](https://huggingface.co/doth4580/GLM-5.3-Flash-DFlash2-LiteTree)** *(Recommended)* | Block-diffusion `DFlash2` + bundled **`litetree/` (`8.0 MB`)** LSE-renormalized residual tree scorer (`--glm53-litetree auto`) | **`2.19 GiB`** | Any `GLM-5.3-Flash` pack (`VeloQ1`, `EXL3`, or Stock `BF16`) |
| **[`incoai/GLM-5.3-Flash-DFlash2`](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2)** | Stock upstream `DFlash2` linear block-diffusion speculator | `2.18 GiB` | Any `GLM-5.3-Flash` pack |
| **[`incoai/GLM-5.3-DFlash2`](https://huggingface.co/incoai/GLM-5.3-DFlash2)** | Stock upstream `DFlash2` speculator for full non-Flash `GLM-5.3` | `~2.4 GiB` | Full `GLM-5.3` packs |

*(Note: Every `GLM-5.3-Flash` checkpoint also supports built-in `MTP` + `CopySpan` + `SuffixDraft` when `--draft-dir` is omitted.)*

---

## 2. Download the Pack & Companion Drafter (Head Only)

Install the Hugging Face CLI (`curl -LsSf https://hf.co/cli/install.sh | bash -s`) and download onto the **head** machine (VeloEngine resolves cached Hugging Face repo IDs directly for both `--model-dir` and `--draft-dir`, and streams per-rank slices to peer nodes automatically):

```bash
hf download doth4580/GLM-5.3-Flash-VeloQ1-2.25bpw
hf download doth4580/GLM-5.3-Flash-DFlash2-LiteTree
```

---

## 3. Launch Recipes (`256K` Context, `64K` Max Output, `32` Lanes, Port `9000`)

### 3.1 Single DGX Spark / GB10 (`TP=1`)

```bash
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir doth4580/GLM-5.3-Flash-VeloQ1-2.25bpw \
  --draft-dir doth4580/GLM-5.3-Flash-DFlash2-LiteTree \
  --glm53-litetree auto \
  --kv-cache fp8 --kv-pool lazy --prefix-cache on \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536
```
*(Measured `TP=1` throughput: `41.8 tok/s` at `T=0.6`, `39.2 tok/s` on `5.3K` `Tree-DSA` NIAH, `27.3–28.6 tok/s` across 12-prompt `T=1.0`, `98.8%` CUDA graph replay.)*

### 3.2 Multi-Node GB10 Cluster (`TP=2, 3, 4, 6, 8` over Velo-Fabric RoCEv2)

Start one worker supervisor on **each peer machine** once:

```bash
velo_inference --node --port 29500
```

Then launch the head (replace `192.0.2.x` with your peer IPs):

```bash
# TP=3 (head + 2 peers — balanced uneven head/MoE sharding, full DFlash2-LiteTree support)
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir doth4580/GLM-5.3-Flash-VeloQ1-2.25bpw \
  --draft-dir doth4580/GLM-5.3-Flash-DFlash2-LiteTree \
  --tp 3 --nodes 192.0.2.12:29500,192.0.2.13:29500 \
  --glm53-litetree auto \
  --kv-cache bf12 --kv-pool lazy --prefix-cache on \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536

# TP=4 (head + 3 peers — 107.2 tok/s @ T=0.6, 87.3 tok/s @ T=1.0, 9.5s warm boot)
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir doth4580/GLM-5.3-Flash-VeloQ1-2.25bpw \
  --draft-dir doth4580/GLM-5.3-Flash-DFlash2-LiteTree \
  --tp 4 --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --glm53-litetree auto \
  --kv-cache bf12 --kv-pool lazy --prefix-cache on \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536

# TP=6 (head + 5 peers — balanced uneven head/MoE sharding, full DFlash2-LiteTree support)
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir doth4580/GLM-5.3-Flash-VeloQ1-2.25bpw \
  --draft-dir doth4580/GLM-5.3-Flash-DFlash2-LiteTree \
  --tp 6 --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500 \
  --glm53-litetree auto \
  --kv-cache bf12 --kv-pool lazy --prefix-cache on \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536

# TP=8 (head + 7 peers — 150.7 tok/s @ T=0.6, 117.5 tok/s @ T=1.0, 155.0 tok/s @ T=0.0, 8.4s warm boot)
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir doth4580/GLM-5.3-Flash-VeloQ1-2.25bpw \
  --draft-dir doth4580/GLM-5.3-Flash-DFlash2-LiteTree \
  --tp 8 --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --glm53-litetree auto \
  --kv-cache bf12 --kv-pool lazy --prefix-cache on \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536
```

### 3.3 Discrete NVIDIA RTX Blackwell (`x86_64` PREVIEW — Resident `TP=2` or Tiered `TP=1`)

- **2× RTX PRO 6000 Blackwell (`96 GB × 2`, `TP=2` resident):** Runs `GLM-5.3-Flash-VeloQ1-2.25bpw` + `DFlash2-LiteTree` 100% resident in GDDR7 VRAM via single-host PCIe `ipc-p2p` (`--tp 2 --nodes 127.0.0.1:29501`).
- **1× 32 GB `RTX 5090` / 1× 96 GB `RTX PRO 6000` (`TP=1` Tiered MoE Streaming with `128+ GiB` Host DDR5):** Add `--expert-tier auto` to keep hot MoE experts + dense MLA/KDA in L1 VRAM while streaming cold routed experts from pinned Host DDR5 (`0.00 GB` NVMe decode reads):

```bash
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir doth4580/GLM-5.3-Flash-VeloQ1-2.25bpw \
  --draft-dir doth4580/GLM-5.3-Flash-DFlash2-LiteTree \
  --expert-tier auto --glm53-litetree auto \
  --kv-cache nvfp4 --kv-pool lazy --prefix-cache on \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536
```

---

## 4. Verification Smoke Checks (`reasoning_effort: 0` & Sampled `T > 0`)

```bash
# 1. Verify thinking disabled (`reasoning_effort: 0` -> 0 reasoning tokens)
curl -sf http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "glm-5.3-flash",
    "messages": [{"role": "user", "content": "What is 29 * 31? Reply with the integer only."}],
    "max_tokens": 32,
    "temperature": 0,
    "reasoning_effort": 0
  }'

# 2. Verify lossless sampled (`T = 0.7`) LiteTree + DFlash2 speculative decoding
curl -sf http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "glm-5.3-flash",
    "messages": [{"role": "user", "content": "Implement a lock-free ring buffer in Rust with unit tests."}],
    "max_tokens": 1024,
    "temperature": 0.7,
    "top_p": 0.95,
    "reasoning_effort": "medium"
  }'
```
