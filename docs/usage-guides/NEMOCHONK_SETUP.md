# NemoChonk (`NemoChonk-Nano-95B-A7B` + `NemoChonk-Flash-422B-A24B` — `VeloMTP3` Baked Packs) — step-by-step setup

This guide walks through bringing up **[doth4580/NemoChonk-Nano-95B-A7B-VeloMTP3](https://huggingface.co/doth4580/NemoChonk-Nano-95B-A7B-VeloMTP3)** (`95B` total / `7B` active) and **[doth4580/NemoChonk-Flash-422B-A24B-VeloMTP3](https://huggingface.co/doth4580/NemoChonk-Flash-422B-A24B-VeloMTP3)** (`422B` total / `24B` active) on **VeloEngine** (`velo_inference v0.9.3+`) across **`TP = 1, 2, 3, 4, 6, 8`** on NVIDIA `GB10` / DGX Spark and discrete NVIDIA RTX Blackwell GPUs.

Both packs are **complete and self-contained**: the upstream Mistral trunk ships untouched (the target model's output distribution is mathematically unchanged) together with our **3-Tap Residual MTP** drafter baked directly into the consolidated safetensors shards (`VeloDraft-MTP3-Nano-95B v2.1` and `VeloDraft-MTP3-Flash-422B v1.1`). `velo_inference v0.9.3+` detects the baked `mtp_fc_3tap.weight` on cold load and on warm NVMe stage-cache reload and turns on 3-tap speculative decoding automatically — **no `--draft-dir`, no `--mtp-patch`**.

The upstream stock packs (`mistralai/NemoChonk-*-Preview`), the `Pruned-MXFP4` Flash-422B pack and the standalone `DWarp-v25` drafter remain fully supported; their downloads and recipes are kept in §2 and §4.4.

> **Highlights in `VeloEngine v0.9.3`:**
> - **3-Tap Residual MTP auto-load:** packs that ship `mtp_fc_3tap.weight` engage across `TP = 1..8` (`Nano-95B`) and `TP = 4, 6, 8` (`Flash-422B`) with zero extra flags; the engine logs `+ MTP(depth=3, 3-tap)` and `spec=mtp3t1-7(dyn)+block-verify+copy+suffix`. The 3-tap head fuses deep and mid trunk taps with the final hidden state and every drafted token is validated against the untouched trunk, so output stays lossless at `T = 0` and under exact rejection sampling at `T > 0`.
> - **`--speed-profile exact|balanced|max`:** one flag selects the fidelity/throughput tier for the whole NemoChonk stack (§3).
> - **Full Hybrid `GDP-J3 + DSA MQA + Wide Residual + Latent-MoE + 30L Pixtral Vision` engine:** `32`-lane continuous batching (`--max-batch 32`), lazy CUDA VMM KV pool, prefix cache, universal `reasoning_effort`, and Helix sequence-sharded KV (`--kv-parallel auto`).

---

## 1. Verified Public Model & Drafter Packs on Hugging Face

### Part A — `NemoChonk-Nano-95B-A7B` (`59.0 GiB`, fits `1× GB10` or `1× 96 GB RTX PRO 6000` solo)

| Hugging Face Repository | Role & Format | On-Disk Size | Notes |
| :--- | :--- | :---: | :--- |
| **[`doth4580/NemoChonk-Nano-95B-A7B-VeloMTP3`](https://huggingface.co/doth4580/NemoChonk-Nano-95B-A7B-VeloMTP3)** *(Recommended)* | Upstream trunk bit-exact (`60,836` tensors) + baked **`VeloDraft-MTP3-Nano-95B v2.1`** 3-tap MTP (`27` baked tensors, `mtp_fc_3tap.weight` `[3072, 9216]` `BF16`) | **`59.04 GiB`** | Self-contained single download (`consolidated-00001..00004-of-00004.safetensors`); 3-tap MTP auto-loads on `TP = 1..8` |
| [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) *(Stock)* | Official Stock OCP `MXFP4` MoE + `BF16` dense + 30L Pixtral Vision + stock 1-layer `mtp_layers.0` | `58.98 GiB` | `TP = 1..8`; stock MTP, or add a drafter via `--draft-dir` |
| [`doth4580/NemoChonk-Nano-95B-A7B-DWarp-v25`](https://huggingface.co/doth4580/NemoChonk-Nano-95B-A7B-DWarp-v25) *(Alternative Drafter)* | **DWarp v2.5** (`model.safetensors` `BF16` + `nvfp4.safetensors` `OPQSpec NVFP4` `prot=4`) | `1.30 GiB` | `--draft-dir`; `--df2-dtype nvfp4` for the `0.58 GiB` interactive `TP=1` path, default `bf12` for `c=32` / `TP=2..4` |
| [`tlwu/NemoChonk-Nano-95B-A7B-UBTree`](https://huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-UBTree) · [`tlwu/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-DFlash2) · [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2) · [`DominicVonk/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/DominicVonk/NemoChonk-Nano-95B-A7B-DFlash2) | Community `UBTree` / `DFlash2` speculators | `~1.0–1.1 GiB` | Auto-detected via `--draft-dir` |

### Part B — `NemoChonk-Flash-422B-A24B` (`240.7 GiB` VeloMTP3 / `206.5 GiB` Pruned / `240.6 GiB` Stock)

| Hugging Face Repository | Role & Format | On-Disk Size | Topologies |
| :--- | :--- | :---: | :--- |
| **[`doth4580/NemoChonk-Flash-422B-A24B-VeloMTP3`](https://huggingface.co/doth4580/NemoChonk-Flash-422B-A24B-VeloMTP3)** *(Recommended)* | Upstream trunk bit-exact (`77,415` tensors) + baked **`VeloDraft-MTP3-Flash-422B v1.1`** 3-tap MTP (`18` tensors, `354.71M` params, `mtp_fc_3tap.weight` `[5632, 16896]` `BF16`) + 30L Pixtral ViT | **`240.74 GiB`** | **`TP = 4, 6, 8`** (`13` shards; needs `>= 4` boxes) |
| [`doth4580/NemoChonk-Flash-422B-A24B-Pruned-MXFP4`](https://huggingface.co/doth4580/NemoChonk-Flash-422B-A24B-Pruned-MXFP4) *(Pruned)* | Early-layer (`L05..L40`) ReLU² energy-pruned OCP `MXFP4` (`-34.0 GiB`) + untouched `L42..L86`, `MTP.0`, dense `BF16` & 30L Pixtral ViT | `206.50 GiB` | `TP = 2, 3, 4, 6, 8` (`TP=1` via `--expert-tier auto`); stock 1-layer MTP (no 3-tap) |
| [`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) *(Stock)* | Official Stock Unpruned OCP `MXFP4` + `BF16` dense + 30L Pixtral ViT + `MTP.0` | `240.57 GiB` | `TP = 3, 4, 6, 8` (`TP=1/2` via `--expert-tier auto`) |

---

## 2. Download Commands (Head Only)

```bash
# Option A (Recommended): Nano-95B-A7B VeloMTP3 — one self-contained pack, 3-tap MTP baked in (59.04 GiB)
hf download doth4580/NemoChonk-Nano-95B-A7B-VeloMTP3 \
  --local-dir ~/models/doth4580/NemoChonk-Nano-95B-A7B-VeloMTP3

# Option B (Recommended, multi-node): Flash-422B-A24B VeloMTP3 (240.74 GiB — needs >= 4 boxes)
hf download doth4580/NemoChonk-Flash-422B-A24B-VeloMTP3 \
  --local-dir ~/models/doth4580/NemoChonk-Flash-422B-A24B-VeloMTP3

# Option C (stock trunk + separate drafter): Nano-95B Preview + DWarp v2.5 (60.3 GiB total)
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --local-dir ~/models/mistralai/NemoChonk-Nano-95B-A7B-Preview
hf download doth4580/NemoChonk-Nano-95B-A7B-DWarp-v25 \
  --local-dir ~/models/doth4580/NemoChonk-Nano-95B-A7B-DWarp-v25

# Option D: Flash-422B Pruned MXFP4 (206.5 GiB; stock 1-layer MTP + Pixtral vision)
# hf download doth4580/NemoChonk-Flash-422B-A24B-Pruned-MXFP4 \
#   --local-dir ~/models/doth4580/NemoChonk-Flash-422B-A24B-Pruned-MXFP4
```

`--model-dir` also accepts the Hugging Face repo id directly (e.g. `--model-dir doth4580/NemoChonk-Nano-95B-A7B-VeloMTP3`): the engine resolves it to a local `hf` cache snapshot at startup and logs `[hf] --model-dir ... -> local snapshot <path>`. On multi-node runs, pass the same `--model-dir` (repo id, or an identical local path) on every box.

---

## 3. Speed Profiles (`--speed-profile exact|balanced|max`)

`--speed-profile` selects one fidelity/throughput tier for the entire NemoChonk stack (trunk dense precision, GDP recurrent state, dense prefill path, MoE routing, DSA indexer). The default is `exact`.

| Profile | Fidelity vs `exact` | What it changes |
| :--- | :--- | :--- |
| **`exact`** *(default)* | `0-ULP` bit-exact: the same logits as the `bf12` reference stack | `bf12` dense weights, `FP32` GDP recurrent state, `bf16` dense prefill, exact top-10 MoE routing, `W6Cert` certified LM head |
| **`balanced`** *(opt-in)* | Explicitly reduced precision, bounded KL | `exact` + surgical `WHT16-NVFP4` + `MXFP8` dense weights, native Blackwell `cuBLASLt` quantized dense prefill (`M >= 33`), `FP16` RNE GDP state (register math stays `FP32`), `W4Cert` certified LM head |
| **`max`** *(opt-in)* | Widest of the three | `balanced` + edge-protected adaptive MoE routing (`--moe-k-min 6`) + prefill-only 16-bit rank DSA Top-K (`--dsa-idx-u8`; decode/verify stays exact `FP32`) |

- Accepted values: `exact` (aliases `lossless`, the default), `balanced` (alias `fast`), `max` (alias `turbo`). Any other value fails at startup with `--speed-profile <value>: expected exact (default), balanced, or max`.
- `--numerics bitwise` always forces `exact` (it wins over an explicit `--speed-profile`).
- A tier is a bundle of individual knobs: `--gdp-state`, `--prefill-dtype`, `--moe-k-min`, `--dsa-idx-u8` and `--relu2-tau` (§5.1) can each be set on their own and override what the profile picked. Note that `--relu2-tau` defaults to `0.0` (off) under **every** profile — `max` does not turn on ReLU² thresholding by itself.
- Pick `exact` for bit-exact parity with the upstream reference, `max` for throughput, `balanced` when you want most of the speed-up with a tighter accuracy bound.

---

## 4. Launch Recipes (`256K` Context, `64K` Max Output, `32` Lanes, Port `9000`)

The multi-node examples use RFC 5737 placeholder addresses (`192.0.2.11`–`192.0.2.18`). The head runs on its own box (`192.0.2.12` in the examples) and `--nodes` lists only the **peers**.

### 4.1 `NemoChonk-Nano-95B-A7B-VeloMTP3` — Single Box (`TP=1`)

```bash
# exact (0-ULP bit-exact trunk + 3-tap MTP)
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ~/models/doth4580/NemoChonk-Nano-95B-A7B-VeloMTP3 \
  --speed-profile exact --prefill-chunk 8192 \
  --max-seq-len 262144 --max-tokens 65536 --max-batch 32 \
  --kv-pool lazy --kv-pool-gb 20 --prefix-cache on

# max (throughput)
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ~/models/doth4580/NemoChonk-Nano-95B-A7B-VeloMTP3 \
  --speed-profile max --moe-w2-col dual --prefill-chunk 8192 \
  --max-seq-len 262144 --max-tokens 65536 --max-batch 32 \
  --kv-pool lazy --kv-pool-gb 20 --prefix-cache on
```

### 4.2 `NemoChonk-Nano-95B-A7B-VeloMTP3` — Multi-Node `TP=2` / `TP=3` / `TP=4`

Start the peer worker on **each** peer box first:

```bash
velo_inference --node --port 29500
```

Then start the head (example: `TP=4`, head on `192.0.2.12`):

```bash
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ~/models/doth4580/NemoChonk-Nano-95B-A7B-VeloMTP3 \
  --tp 4 --nodes 192.0.2.11:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --speed-profile max --moe-w2-col dual --prefill-chunk 8192 \
  --max-seq-len 262144 --max-tokens 65536 --max-batch 32 \
  --kv-pool lazy --kv-pool-gb 24 --prefix-cache on
```

Peer list (`--nodes` names the peers only — the head is not listed):

| `TP` | `--nodes` |
| :---: | :--- |
| `2` | `192.0.2.11:29500` |
| `3` | `192.0.2.11:29500,192.0.2.13:29500` |
| `4` | `192.0.2.11:29500,192.0.2.13:29500,192.0.2.14:29500` |

- For `exact`, swap `--speed-profile max` for `--speed-profile exact`. `--moe-w2-col dual` is a `0-KL` option that is independent of the profile (it pre-packs a second, column-sparse copy of the routed W2 buffers); it is kept in the multi-node recipes because `TP >= 2` has the RAM headroom for it, and left out of the `TP=1` `exact` recipe to keep the staged footprint minimal.
- Use the same `--model-dir` on every box.

### 4.3 `NemoChonk-Flash-422B-A24B-VeloMTP3` — `TP=4`, `TP=6`, `TP=8`

Start `velo_inference --node --port 29500` on each peer box first, then:

```bash
# TP=4 (4 boxes, ~83.4 GiB/box staged)
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ~/models/doth4580/NemoChonk-Flash-422B-A24B-VeloMTP3 \
  --tp 4 --nodes 192.0.2.11:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --speed-profile max --moe-w2-col dual --prefill-chunk 8192 \
  --max-seq-len 262144 --max-tokens 65536 --max-batch 32 \
  --kv-pool lazy --kv-pool-gb 14 --prefix-cache on

# TP=6 (6 boxes, ~56.3-57.7 GiB/box staged)
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ~/models/doth4580/NemoChonk-Flash-422B-A24B-VeloMTP3 \
  --tp 6 --nodes 192.0.2.11:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500 \
  --speed-profile max --moe-w2-col dual --prefill-chunk 8192 \
  --max-seq-len 262144 --max-tokens 65536 --max-batch 32 \
  --kv-pool lazy --kv-pool-gb 20 --prefix-cache on

# TP=8 (8 boxes, ~43.4 GiB/box staged; see the --kv-parallel note below)
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ~/models/doth4580/NemoChonk-Flash-422B-A24B-VeloMTP3 \
  --tp 8 --nodes 192.0.2.11:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --speed-profile max --moe-w2-col dual --kv-parallel heads --prefill-chunk 8192 \
  --max-seq-len 262144 --max-tokens 65536 --max-batch 32 \
  --kv-pool lazy --kv-pool-gb 24 --prefix-cache on
```

- **Bit-exact trunk precision:** replace `--speed-profile max` with `--speed-profile exact` (`bf12` dense + `FP32` GDP state). At `TP=4` that fits a 128 GB box without `--moe-w2-col dual`; at `TP=6`/`TP=8` keep `--moe-w2-col dual` only if the staged footprint still leaves headroom.
- **`--kv-parallel` at `TP=8`:** `auto` (the default) selects Helix sequence-sharded KV whenever `TP >= 4`, `--max-seq-len >= 65536` and the all-to-all link is up. On `v0.9.3`, pass `--kv-parallel heads` explicitly at `TP=8` — that is the tested configuration for this release. The Helix `kv_world = 8` code path is fixed in the next release, after which `--kv-parallel heads` can be dropped.
- **`--prefill-chunk 8192`:** valid for NemoChonk on any `TP` (the NemoChonk solo chunk is clamped to `64..=16384`; its default is `8192` on `TP >= 4` and `4095` on `TP <= 3`).
- **Thinking control:** the server supports the universal `reasoning_effort` values (`0`, `"none"`, `"off"`, `"low"`, `"medium"`, `"high"`, `"max"`).

### 4.4 Alternative Recipes — Stock Packs, `DWarp-v25`, `Pruned-MXFP4`

```bash
# Nano-95B Preview + DWarp v2.5 drafter, TP=1 (T>0 interactive: OPQSpec NVFP4 drafter)
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ~/models/mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --draft-dir ~/models/doth4580/NemoChonk-Nano-95B-A7B-DWarp-v25 \
  --df2-dtype nvfp4 --df2-block 6 --df2-tree 8 --df2-cand-sel on \
  --kv-pool lazy --kv-pool-gb 24 --prefix-cache on \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536
```
*(For peak `c=32` batch throughput on `TP=1`, omit `--df2-dtype nvfp4` to run the `BF12` drafter path.)*

```bash
# Nano-95B Preview + DWarp v2.5, TP=4
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ~/models/mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --draft-dir ~/models/doth4580/NemoChonk-Nano-95B-A7B-DWarp-v25 \
  --tp 4 --nodes 192.0.2.11:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --df2-block 6 --df2-tree 8 --df2-cand-sel on \
  --kv-pool lazy --kv-pool-gb 24 --prefix-cache on \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536

# Flash-422B Pruned MXFP4, TP=2 (~97.1 GiB/rank with --dense-dtype mxfp8 + lazy FP8 KV)
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ~/models/doth4580/NemoChonk-Flash-422B-A24B-Pruned-MXFP4 \
  --tp 2 --nodes 192.0.2.11:29500 \
  --dense-dtype mxfp8 --kv-cache fp8 --kv-pool lazy --prefix-cache on \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536

# Flash-422B Pruned MXFP4, TP=4 or TP=8 (lossless bf12 dense + bf12 KV)
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ~/models/doth4580/NemoChonk-Flash-422B-A24B-Pruned-MXFP4 \
  --tp 4 --nodes 192.0.2.11:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --kv-cache bf12 --kv-pool lazy --prefix-cache on \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536
```
*(On smaller discrete RTX Blackwell setups such as `1× 32 GB RTX 5090` with `96+ GiB` Host DDR5 for `Nano-95B`, or `2× 96 GB RTX PRO 6000` with `256+ GiB` DDR5 for `Flash-422B`, add `--expert-tier auto` to enable L1 VRAM + L2 DDR5 tiered MoE expert streaming.)*

---

## 5. Optional & Advanced Tuning Flags (`NemoChonk` / `v0.9.1+`)

All launch flags below are optional; defaults prioritize `0-KL` accuracy, `32`-lane concurrency, and safe memory ceilings out of the box. Most of them are listed in `velo_inference --help-advanced`.

### 5.1 Precision, KV Cache, Tiering & MoE Topology

| Flag | Choices / Default | Behavior |
|---|---|---|
| `--speed-profile` | `exact` \| `balanced` \| `max` *(def: `exact`)* | Fidelity/throughput tier for the whole NemoChonk stack (see §3). `--numerics bitwise` forces `exact`. |
| `--gdp-state` | `auto` \| `fp32` \| `fp16` *(def: `auto`)* | GDP recurrent state storage dtype (register math stays `FP32`): `auto` → `fp32` in `exact`, `fp16` RNE in `balanced`/`max`. `fp16` also halves GDP state snapshots and state DRAM traffic. |
| `--prefill-dtype` | `auto` \| `bf16` \| `quant` *(def: `auto`)* | Dense prefill Tensor-Core GEMM path (`M >= 33`): `auto` → `bf16` in `exact`, native Blackwell `cuBLASLt` `W8A8`/`W4A4` quantized prefill in `balanced`/`max`. |
| `--moe-k-min` | `<N>` *(def: `0`)* | Opt-in edge-protected adaptive MoE active-expert minimum (`0` = off / fixed top-k; `6` = default under `--speed-profile max`, protecting edge layers at `k_min = 9`). |
| `--dsa-idx-u8` | `auto` \| `on` \| `off` *(def: `auto`)* | Opt-in prefill-only 16-bit rank DSA Top-K selection (`auto` = off in `exact`/`balanced`, on in `max`; decode/verify stays exact `FP32`). |
| `--relu2-tau` | `<float>` *(def: `0.0`)* | Squared-ReLU activation deadzone threshold (`0.0` = exact default; **not** enabled by any speed profile). |
| `--dense-dtype` | `auto` \| `bf12` \| `bf16` \| `mxfp8` \| `int8-g128` \| `nvfp4` \| `nvfp4-safe` *(def: `auto` → `bf12`)* | Sets storage/compute precision for non-routed dense, GDP, and shared projections. `bf12` is `0-ULP` lossless (`-25%` VRAM vs raw `bf16`); `mxfp8` lowers `TP=2` `Flash-422B` footprint to `~97.1 GiB/rank`; `nvfp4-safe` protects DSA full-attention (`w_qkv`, `wo`, `wq_b`, `wk`) in `bf12`. |
| `--kv-cache` | `default` \| `bf12` \| `f16` \| `fp8` \| `nvfp4` *(def: `bf12`)* | KV cache precision (`bf12` lossless default; `fp8` saves KV memory on large multi-user/multi-node contexts). |
| `--kv-parallel` | `auto` \| `heads` \| `helix` *(def: `auto`)* | MLA KV-cache sharding across TP ranks. `auto` selects 16-token striped Helix sequence-sharded KV when `TP >= 4`, `--max-seq-len >= 65536` and the all-to-all fabric is ready (cuts per-box KV RAM and KV DRAM reads by `W×` with an exact online-softmax merge); `heads` keeps the legacy replicated KV. On `v0.9.3` use `--kv-parallel heads` at `TP=8` (§4.3). |
| `--kv-pool` / `--kv-pool-gb` | `off` \| `full` \| `lazy` *(def: `off`)*, `<N>` GiB | CUDA VMM lazy KV pool across `32` concurrent lanes (`--max-batch 1..=32`); idle lanes cost negligible RAM. |
| `--prefill-chunk` | `<N>` *(def: `8192` at `TP >= 4`, `4095` at `TP <= 3`)* | Solo prefill chunk size; NemoChonk clamps it to `64..=16384`. |
| `--expert-tier` | `auto` \| `vram` \| `ram` \| `ssd` *(def: `auto`)* | Tiered MoE streaming (`auto` keeps weights resident when they fit, or streams cold experts from L2 pinned Host DDR5 / L3 NVMe; pair with `--expert-vram-gb`, `--expert-ram-gb`, `--tier-nvme-dirs`). |
| `--moe-layout` | `inner-tp` \| `ep` \| `ep2d` *(def: `inner-tp`)* | Selects MoE expert sharding across TP ranks (`ep2d` enables 2D EP×TP2 hybrid on `TP=4/6/8`). |
| `--ep-mirror` | flag *(def: `off`)* | Enables circulant buddy-rank EP mirroring for `--moe-layout ep` on `TP >= 3`. |

### 5.2 Lossless `ReLU²` Sparsity & Decode Frontier (`v0.9.1+`)

NemoChonk uses clamped `ReLU²`, which zeroes out a large fraction of intermediate activations per token. Under default `auto`, duplicate column-sparse / bit-plane weight copies stay **disabled** so solo `Nano-95B` keeps a compact staged footprint (`54.04 GiB` vs `77.15 GiB` when pre-packed with duplicate sparse buffers):

| Flag | Choices / Default | Behavior |
|---|---|---|
| `--moe-w1-alive-mask` | `on` \| `off` *(def: `on`)* | Static `0-KL` dead-neuron bitmask skipping routed MXFP4 neurons whose `W1` row or `W2` column is identically zero. |
| `--cs-lm-head` | `auto` \| `on` \| `off` *(def: `auto`)* | `0-ULP` 16-segment Cauchy-Schwarz pruning table for `bf12` `262K` LM head on greedy (`temperature == 0`) decode (`m <= 4`, auto-bypassed under `--numerics bitwise`). |
| `--dense-w2-col` | `auto` \| `on` \| `off` *(def: `auto` → off)* | **Opt-in (`on`):** pre-packs column-sparse `W2` buffers (`0-ULP`) to skip runtime-zero `ReLU²` neurons across Dense FFN, Shared MoE `W2`, and MTP Shared `W2`. |
| `--moe-w2-col` | `auto` \| `inplace` \| `on` \| `dual` \| `off` *(def: `auto` → off)* | **Opt-in:** pre-packs column-sparse routed MXFP4 `W2` buffers (`0-KL`) to skip runtime-zero `ReLU²` neurons during decode/verify. `dual` keeps the dense and the column-sparse copy side by side (fastest, costs the extra RAM); `inplace` / `on` use the in-place form with no second copy. |
| `--moe-w1-bp` | `auto` \| `on` \| `off` *(def: `auto` → off)* | **Opt-in (`on`):** bijective conformal bit-plane MXFP4 `W1` progressive pruning (`P0+P1` screen before `P2`) at small decode batches (`m <= 8`, `d_lat <= 1536`). |
| `--moe-w1-conf` | `<float>` *(def: `1.008`)* | Cauchy-Schwarz conformal multiplier for `--moe-w1-bp` (`>= 1.0` guarantees strict `0.0000 KL` pruning intervals; `< 1.0` is opt-in reduced precision). |

### 5.3 Speculative Decoding (`MTP` / `DWarp` / `DFlash2`) & Prefix / Governance

| Flag | Choices / Default | Behavior |
|---|---|---|
| `--mtp` / `--mtp-depth` / `--mtp-depth-mode` | `auto` \| `on` \| `off`, `1..=7`, `dynamic` \| `fixed` | Controls the built-in MTP head (stock `mtp_layers.0`, or the baked 3-tap head in the `VeloMTP3` packs). `dynamic` starts at depth 3 and adapts up to `--mtp-depth`. |
| `--mtp-patch` | `<path>` *(def: unset)* | Optional 3-tap residual MTP **overlay** safetensors file or directory: overlays `mtp_*` weights and `mtp_fc_3tap` without altering trunk logits (`0-KL` lossless). Not needed for the `VeloMTP3` packs — their `mtp_fc_3tap.weight` is already in the shards and auto-loads on `v0.9.3+`. |
| `--mtp-prec` / `--mtp-conf-stop` / `--mtp-curvek` | `auto` \| `bf12` \| `nvfp4`, `0.25`, `auto` \| `on` \| `off` | Built-in MTP precision (`0-KL` output via exact trunk verify), early-stop probability threshold (`0.0` disables), and EWMA depth survival selector. |
| `--df2-dtype` | `auto` \| `bf12` \| `nvfp4` \| `nvfp4-safe` *(def: `auto` → `bf12`)* | Drafter weight format; `nvfp4` selects the `0.58 GiB` `OPQSpec NVFP4` path in `DWarp-v25`. |
| `--df2-block` / `--df2-tree` / `--df2-cand-sel` | `<N>`, `<N>`, `on` \| `off` | Overrides draft block width (e.g. `6`), verify tree budget (`8`), and adaptive candidate selection. |
| `--df2-shortlist` | `auto` \| `<N>` \| `0` *(def: `auto`)* | Reduced draft `lm_head` shortlist (`auto` uses `131072` rows / `v0.9.1+` Tier-0/Tier-1 `FR-Spec` + dynamic per-slot `OOV-64`) with `100%` lossless full-vocab target verification (`0` disables). |
| `--df2-rec-head` / `--df2-rec-head-path` | `auto` \| `on` \| `off`, `<path>` | Optional gated recurrent shortlist selector sidecar (`v0.9.1+`, auto-engaged if `<draft-dir>/rec_shortlist_head.safetensors` exists; `on` requires it). |
| `--df2-ctree` / `--df2-ctree-nodes` / `--df2-ctree-beam` | `auto` \| `on` \| `off`, `0` (`auto`), `4` | Single-pass conditional beam-search draft tree (`auto` engages on high-SM discrete Blackwell). |
| `--prefix-cache` / `--prefix-tail-ckpt` | `on` \| `off` *(def: `on`)*, `0` \| `1` \| `2` \| `3` *(def: `1`)* | Controls prefix KV reuse (`3` enables the `v0.9.1+` zero-extra-chunk message-boundary split). |
| `--gaad` / `--gaad-tools` | `auto` \| `on` \| `off` *(def: `auto`)* | Grammar-as-a-Drafter for JSON schemas and structural XML/JSON tool calls across `C=1..32`. |
| `--spec-verify` / `--numerics` | `block` \| `token` *(def: `block`)*, `auto` \| `bitwise` *(def: `auto`)* | Sampled verification (`block` exact block verify vs `token` Leviathan); `bitwise` enforces run/prefix/load invariance and forces `--speed-profile exact`. |

---

## 6. Verification Smoke Checks (`reasoning_effort: 0` & Sampled `T > 0`)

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

# 2. Verify lossless sampled (`T = 0.8`) 3-tap MTP / DWarp decoding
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

- **Confirm the 3-tap head engaged:** the server log of a `VeloMTP3` pack must show `+ MTP(depth=3, 3-tap)` and `spec=mtp3t1-7(dyn)+block-verify+copy+suffix` at load. If it shows a plain `MTP(depth=3)` without `3-tap`, the `mtp_fc_3tap.weight` entry was not found — check that `--model-dir` points at the `VeloMTP3` pack root.
- **Confirm the profile:** the boot banner reports the resolved `--speed-profile`; `exact` is the default when the flag is omitted.
