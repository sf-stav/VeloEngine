# NemoChonk (`NemoChonk-Nano-95B-A7B` + `DWarp-v2.5` & `NemoChonk-Flash-422B-A24B` Pruned/Stock `MXFP4`) — step-by-step setup

This guide walks through bringing up both **[mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)** (`95B` total / `7B` active) and **[doth4580/NemoChonk-Flash-422B-A24B-Pruned-MXFP4](https://huggingface.co/doth4580/NemoChonk-Flash-422B-A24B-Pruned-MXFP4)** / **[mistralai/NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)** (`422B` total / `24B` active) on **VeloEngine** (`velo_inference v0.9.0+`, updated for **`v0.9.1`** lossless frontier flags) across **`TP = 1, 2, 3, 4, 6, 8`** (and `PP = 2`) on NVIDIA GB10 / DGX Spark and discrete NVIDIA RTX Blackwell GPUs.

> **Highlights in `VeloEngine v0.9.0`:**
> - **Full Native Hybrid `GDP-J3 + DSA MQA + Wide Residual + Latent-MoE + 30L Pixtral Vision` Engine:**
>   - Tensor-Core / Split-K lossless `DSA MQA`, FP8 TC batched indexer with Box+Ball pruning, Hydragen shared-prefix decode, read-only `GDP/SIMT16`, `BM=32` dense split-K, `MXFP4 NT=2` swizzled grouped MoE, `BF16` wire + `DPDL` + `SP` prefill + `EP2D` / circulant EP, and `32`-lane continuous batching (`--max-batch 32`).
> - **Custom `DWarp v2.5 + OPQSpec NVFP4` Drafter for `Nano-95B-A7B` ([`doth4580/NemoChonk-Nano-95B-A7B-DWarp-v25`](https://huggingface.co/doth4580/NemoChonk-Nano-95B-A7B-DWarp-v25)):**
>   - Post-Layer-0 slot & sampling conditioning + `DSA-Global` (`>2,500` tok) + `SoftCarry`, shipping **both** `OPQSpec NVFP4` (`--df2-dtype nvfp4`, `0.58 GiB` VRAM, `51.3 tok/s` long-DSA `T=1.0`, `59.9 tok/s` code `T=1.0`) and `BF16`/`BF12` (`331.2 tok/s` `c=32` at `TP=1`, **`576.7 tok/s`** at `TP=2`, **`640.9 tok/s` `c=32` & `136.9 tok/s` `16K` `T=1.0`** at `TP=4`)!
> - **Pruned `206.5 GiB` `Flash-422B-A24B` Pack ([`doth4580/NemoChonk-Flash-422B-A24B-Pruned-MXFP4`](https://huggingface.co/doth4580/NemoChonk-Flash-422B-A24B-Pruned-MXFP4)):**
>   - Cuts `-34.03 GiB` (`240.53 -> 206.50 GiB`) via exact ReLU² cubic output-energy pruning on 16 early MoE layers (`< 0.40%` max layer energy drop, `100%` untouched late MoE, `MTP.0`, dense `BF16`, and Pixtral vision), unlocking comfortable **2-node `TP=2` GB10 serving** (`~97 GiB/rank` with `--dense-dtype mxfp8`) and scaling across `TP = 2, 3, 4, 6, 8`!

---

## 1. Verified Public Model & Drafter Packs on Hugging Face

### Part A — `NemoChonk-Nano-95B-A7B` (`59.0 GiB`, Fits `1× GB10` or `1× 96 GB RTX PRO 6000` Solo!)

| Hugging Face Repository | Role & Format | On-Disk Size | Notes |
| :--- | :--- | :---: | :--- |
| **[`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)** *(Target)* | Official Stock OCP `MXFP4` MoE + `BF16` dense + 30L Pixtral Vision + built-in `mtp_layers.0` | **`58.98 GiB`** | Runs `TP=1..8` (`bf12` lossless dense default, or `--dense-dtype mxfp8`) |
| **[`doth4580/NemoChonk-Nano-95B-A7B-DWarp-v25`](https://huggingface.co/doth4580/NemoChonk-Nano-95B-A7B-DWarp-v25)** *(Recommended Drafter)* | **DWarp v2.5** (`model.safetensors` `BF16` + `nvfp4.safetensors` `OPQSpec NVFP4` `prot=4`) | **`1.30 GiB`** | Use `--df2-dtype nvfp4` for `0.58 GiB` interactive `TP=1`, or default `bf12` for `c=32` / `TP=2..4` |
| **[`tlwu/NemoChonk-Nano-95B-A7B-UBTree`](https://huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-UBTree)** *(Alt Drafter)* | `UBTree` block-diffusion speculator (`b=6`, `tree=8`) | `1.04 GiB` | Compatible via `--draft-dir` |
| **[`tlwu/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-DFlash2)** / **[`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2)** / **[`DominicVonk/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/DominicVonk/NemoChonk-Nano-95B-A7B-DFlash2)** | Community `DFlash2` speculators | `~1.0–1.1 GiB` | Auto-detected via `--draft-dir` |

*(You may also omit `--draft-dir` completely to run `Nano-95B`'s built-in `mtp_layers.0` multi-step `MTP` drafter!)*

### Part B — `NemoChonk-Flash-422B-A24B` (`206.5 GiB` Pruned / `240.6 GiB` Stock)

| Hugging Face Repository | Role & Format | On-Disk Size | Topologies |
| :--- | :--- | :---: | :--- |
| **[`doth4580/NemoChonk-Flash-422B-A24B-Pruned-MXFP4`](https://huggingface.co/doth4580/NemoChonk-Flash-422B-A24B-Pruned-MXFP4)** *(Recommended)* | Early-layer (`L05..L40`) ReLU² energy-pruned OCP `MXFP4` (`-34.0 GiB`) + untouched `L42..L86`, `MTP.0`, dense `BF16` & 30L Pixtral ViT | **`206.50 GiB`** | **`TP=2, 3, 4, 6, 8`** (`TP=1` via `--expert-tier auto`) |
| **[`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)** | Official Stock Unpruned OCP `MXFP4` + `BF16` dense + 30L Pixtral ViT + `MTP.0` | `240.57 GiB` | `TP=3, 4, 6, 8` (`TP=1/2` via `--expert-tier auto`) |

---

## 2. Download Commands (Head Only)

```bash
# Option A: NemoChonk-Nano-95B-A7B + our DWarp v2.5 + OPQSpec NVFP4 drafter (60.3 GiB total)
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview
hf download doth4580/NemoChonk-Nano-95B-A7B-DWarp-v25

# Option B: NemoChonk-Flash-422B-A24B Pruned MXFP4 (206.5 GiB; includes built-in MTP.0 + Pixtral vision)
# hf download doth4580/NemoChonk-Flash-422B-A24B-Pruned-MXFP4
```

---

## 3. Launch Recipes (`256K` Context, `64K` Max Output, `32` Lanes, Port `9000`)

### 3.1 `NemoChonk-Nano-95B-A7B` — Single GB10 (`TP=1`) or `1× 96 GB RTX PRO 6000`

```bash
# Interactive / T>0 recommended: OPQSpec NVFP4 drafter (0.58 GiB VRAM, 48.8-59.9 tok/s Code T=1.0, 273 tok/s c=32)
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --draft-dir doth4580/NemoChonk-Nano-95B-A7B-DWarp-v25 \
  --df2-dtype nvfp4 --df2-block 6 --df2-tree 8 --df2-cand-sel on \
  --kv-pool lazy --kv-pool-gb 24 --prefix-cache on \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536
```
*(For peak `c=32` batch throughput on `TP=1` — `331.2 tok/s` `T=1.0` / `352.3 tok/s` `T=0.0` — omit `--df2-dtype nvfp4` to run the `BF12` drafter path.)*

### 3.2 `NemoChonk-Nano-95B-A7B` — Multi-Node `TP=2` / `TP=4` (`640.9 tok/s` `c=32` @ `T=1.0`)

Start `velo_inference --node --port 29500` on each peer machine first:

```bash
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --draft-dir doth4580/NemoChonk-Nano-95B-A7B-DWarp-v25 \
  --tp 4 --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --df2-block 6 --df2-tree 8 --df2-cand-sel on \
  --kv-pool lazy --kv-pool-gb 24 --prefix-cache on \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536
```

### 3.3 `NemoChonk-Flash-422B-A24B-Pruned-MXFP4` — `TP=2`, `TP=4`, or `TP=8` (Built-In `MTP` + Pixtral Vision)

```bash
# TP=2 (2x 128 GB GB10 — ~97.1 GiB/rank with --dense-dtype mxfp8 + lazy FP8 KV)
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir doth4580/NemoChonk-Flash-422B-A24B-Pruned-MXFP4 \
  --tp 2 --nodes 192.0.2.12:29500 \
  --dense-dtype mxfp8 --kv-cache fp8 --kv-pool lazy --prefix-cache on \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536

# TP=4 or TP=8 (lossless bf12 dense + bf12 KV, ~48.6 GiB/rank at TP=4 / ~24.3 GiB/rank at TP=8)
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir doth4580/NemoChonk-Flash-422B-A24B-Pruned-MXFP4 \
  --tp 4 --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --kv-cache bf12 --kv-pool lazy --prefix-cache on \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536
```
*(On smaller discrete RTX Blackwell setups such as `1× 32 GB RTX 5090` with `96+ GiB` Host DDR5 for `Nano-95B`, or `2× 96 GB RTX PRO 6000` with `256+ GiB` DDR5 for `Flash-422B`, add `--expert-tier auto` to enable L1 VRAM + L2 DDR5 tiered MoE expert streaming!)*

---

## 4. Optional & Advanced Tuning Flags (`NemoChonk` / `v0.9.1+`)

All launch flags below are optional; defaults prioritize `0-KL` accuracy, `32`-lane concurrency, and safe memory ceilings out of the box.

### 4.1 Precision, KV Cache, Tiering & MoE Topology

| Flag | Choices / Default | Behavior |
|---|---|---|
| `--dense-dtype` | `auto` \| `bf12` \| `bf16` \| `mxfp8` \| `int8-g128` \| `nvfp4` \| `nvfp4-safe` *(def: `auto` → `bf12`)* | Sets storage/compute precision for non-routed dense, GDP, and shared projections. `bf12` is `0-ULP` lossless (`-25%` VRAM vs raw `bf16`); `mxfp8` lowers `TP=2` `Flash-422B` footprint to `~97.1 GiB/rank`; `nvfp4-safe` protects DSA full-attention (`w_qkv`, `wo`, `wq_b`, `wk`) in `bf12`. |
| `--kv-cache` | `default` \| `bf12` \| `f16` \| `fp8` \| `nvfp4` *(def: `bf12`)* | KV cache precision (`bf12` lossless default; `fp8` saves KV memory on large multi-user/multi-node contexts). |
| `--kv-pool` / `--kv-pool-gb` | `off` \| `full` \| `lazy` *(def: `off`)*, `<N>` GiB | CUDA VMM lazy KV pool across `32` concurrent lanes (`--max-batch 1..=32`); idle lanes cost negligible RAM. |
| `--expert-tier` | `auto` \| `vram` \| `ram` \| `ssd` *(def: `auto`)* | Tiered MoE streaming (`auto` keeps weights resident when they fit, or streams cold experts from L2 pinned Host DDR5 / L3 NVMe; pair with `--expert-vram-gb`, `--expert-ram-gb`, `--tier-nvme-dirs`). |
| `--moe-layout` | `inner-tp` \| `ep` \| `ep2d` *(def: `inner-tp`)* | Selects MoE expert sharding across TP ranks (`ep2d` enables 2D EP×TP2 hybrid on `TP=4/6/8`). |
| `--ep-mirror` | flag *(def: `off`)* | Enables circulant buddy-rank EP mirroring for `--moe-layout ep` on `TP >= 3`. |

### 4.2 Lossless `ReLU²` Sparsity & Decode Frontier (`v0.9.1+`)

NemoChonk uses clamped `ReLU²`, which zeroes out a large fraction of intermediate activations per token. Under default `auto`, duplicate column-sparse / bit-plane weight copies stay **disabled** so solo `Nano-95B` keeps a compact staged footprint (`54.04 GiB` vs `77.15 GiB` when pre-packed with duplicate sparse buffers):

| Flag | Choices / Default | Behavior |
|---|---|---|
| `--moe-w1-alive-mask` | `on` \| `off` *(def: `on`)* | Static `0-KL` dead-neuron bitmask skipping routed MXFP4 neurons whose `W1` row or `W2` column is identically zero. |
| `--cs-lm-head` | `auto` \| `on` \| `off` *(def: `auto`)* | `0-ULP` 16-segment Cauchy-Schwarz pruning table for `bf12` `262K` LM head on greedy (`temperature == 0`) decode (`m <= 4`, auto-bypassed under `--numerics bitwise`). |
| `--dense-w2-col` | `auto` \| `on` \| `off` *(def: `auto` → off)* | **Opt-in (`on`):** pre-packs column-sparse `W2` buffers (`0-ULP`) to skip runtime-zero `ReLU²` neurons across Dense FFN, Shared MoE `W2`, and MTP Shared `W2`. |
| `--moe-w2-col` | `auto` \| `dual` \| `off` *(def: `auto` → off)* | **Opt-in (`dual`):** pre-packs column-sparse routed MXFP4 `W2` buffers (`0-KL`) to skip runtime-zero `ReLU²` neurons during decode/verify when sufficient RAM/VRAM is available. |
| `--moe-w1-bp` | `auto` \| `on` \| `off` *(def: `auto` → off)* | **Opt-in (`on`):** bijective conformal bit-plane MXFP4 `W1` progressive pruning (`P0+P1` screen before `P2`) at small decode batches (`m <= 8`, `d_lat <= 1536`). |
| `--moe-w1-conf` | `<float>` *(def: `1.008`)* | Cauchy-Schwarz conformal multiplier for `--moe-w1-bp` (`>= 1.0` guarantees strict `0.0000 KL` pruning intervals; `< 1.0` is opt-in reduced precision). |

### 4.3 Speculative Decoding (`DWarp` / `DFlash2` / `MTP`) & Prefix / Governance

| Flag | Choices / Default | Behavior |
|---|---|---|
| `--df2-dtype` | `auto` \| `bf12` \| `nvfp4` \| `nvfp4-safe` *(def: `auto` → `bf12`)* | Drafter weight format; `nvfp4` selects `0.58 GiB` `OPQSpec NVFP4` in `DWarp-v25`. |
| `--df2-block` / `--df2-tree` / `--df2-cand-sel` | `<N>`, `<N>`, `on` \| `off` | Overrides draft block width (e.g. `6`), verify tree budget (`8`), and adaptive candidate selection. |
| `--df2-shortlist` | `auto` \| `<N>` \| `0` *(def: `auto`)* | Reduced draft `lm_head` shortlist (`auto` uses `131072` rows / `v0.9.1+` Tier-0/Tier-1 `FR-Spec` + dynamic per-slot `OOV-64`) with `100%` lossless full-vocab target verification (`0` disables). |
| `--df2-rec-head` / `--df2-rec-head-path` | `auto` \| `on` \| `off`, `<path>` | Optional gated recurrent shortlist selector sidecar (`v0.9.1+`, auto-engaged if `<draft-dir>/rec_shortlist_head.safetensors` exists; `on` requires it). |
| `--df2-ctree` / `--df2-ctree-nodes` / `--df2-ctree-beam` | `auto` \| `on` \| `off`, `0` (`auto`), `4` | Single-pass conditional beam-search draft tree (`auto` engages on high-SM discrete Blackwell). |
| `--mtp` / `--mtp-depth` / `--mtp-depth-mode` | `auto` \| `on` \| `off`, `1..=7`, `dynamic` \| `fixed` | Controls built-in `mtp_layers.0` when `--draft-dir` is omitted (`dynamic` starts at depth 3 and adapts up to `--mtp-depth`). |
| `--mtp-prec` / `--mtp-conf-stop` / `--mtp-curvek` | `auto` \| `bf12` \| `nvfp4`, `0.25`, `auto` \| `on` \| `off` | Built-in MTP precision (`0-KL` output via exact trunk verify), early-stop probability threshold (`0.0` disables), and EWMA depth survival selector. |
| `--prefix-cache` / `--prefix-tail-ckpt` | `on` \| `off` *(def: `on`)*, `0` \| `1` \| `2` \| `3` *(def: `1`)* | Controls prefix KV reuse (`3` enables `v0.9.1+` zero-extra-chunk message-boundary split). |
| `--gaad` / `--gaad-tools` | `auto` \| `on` \| `off` *(def: `auto`)* | Grammar-as-a-Drafter for JSON schemas and structural XML/JSON tool calls across `C=1..32`. |
| `--spec-verify` / `--numerics` | `block` \| `token` *(def: `block`)*, `auto` \| `bitwise` *(def: `auto`)* | Sampled verification (`block` exact block verify vs `token` Leviathan); `bitwise` enforces run/prefix/load invariance (disables `cs-lm-head` and col-sparse opts). |

---

## 5. Verification Smoke Checks (`reasoning_effort: 0` & Sampled `T > 0`)

```bash
# 1. Verify thinking disabled (`reasoning_effort: 0` -> 0 reasoning tokens)
curl -sf http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nemochonk",
    "messages": [{"role": "user", "content": "Reply with READY only."}],
    "max_tokens": 16,
    "temperature": 0,
    "reasoning_effort": 0
  }'

# 2. Verify lossless sampled (`T = 0.8`) DWarp v2.5 / MTP decoding
curl -sf http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nemochonk",
    "messages": [{"role": "user", "content": "Write a SIMD-friendly C++20 radix sort for uint64_t keys."}],
    "max_tokens": 1024,
    "temperature": 0.8,
    "top_p": 0.95,
    "reasoning_effort": "low"
  }'
```
