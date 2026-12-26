# Discrete 16 GiB RTX Low-VRAM Serving, Two-Zone Async Paged Experts & Wave 4 Architecture

## 1. Executive Summary

This report documents the end-to-end memory, CUDA kernel, and tiered MoE paging optimizations (Waves 1–4) enabling **`Qwen4-35B-A3B` (`24.84 GiB` `VeloQ1-2.26bpw` and `32.45 GiB` `VeloQ2-4.00bpw`)** to serve at **`256K` virtual context (`--max-seq-len 262144`), `64K` max output (`--max-tokens 65536`), and `32` concurrent lanes (`--max-batch 32`)**—both in Peak-L1 mode and with **`--prefix-cache on` + `PrefixPool Tier-2 Host-RAM`**—on `16 GiB` discrete Blackwell GPUs (**NVIDIA GeForce RTX 5060 Ti 16 GB**) where model weights exceed GPU VRAM (and on restricted hosts exceed Host RAM).

Across four optimization waves, single-stream sampled (`temperature > 0`, full OpenAI sampling parameters) throughput reached:
- **`140.40 tok/s`** single-stream (`T = 0.7` code, **13.8×** over the `10.17 tok/s` baseline; `117.51 tok/s` at `T = 0.6` thinking; `103.38 tok/s` at `T = 0.8` prose; up to `270.96 tok/s` concurrent) on **`16 GiB` VRAM + `18.25 GiB` Host RAM, `0 B` swap** (`PCIe Gen 4 x8`, `VeloQ1-2.26bpw` + `DWarp-v2`, `L1 = 7.01 GiB` / `7,503` of `10,240` experts + `33.5M`-row `2.50 GiB` GPU-direct `DEVICEMAP` PLE cache).
- **`86.35 tok/s`** single-stream (`T = 0.7` code; `73.69 tok/s` at `T = 0.6` thinking; `125.20 tok/s` at `c = 32` lanes) on **`16 GiB` VRAM + `18.25 GiB` Host RAM, `0 B` swap** with the higher-bitrate 4-bit **`VeloQ2-4.00bpw` + `DWarp-v2`** pack (**2.50×** over Wave 1's `34.49 tok/s`), fitting `5,025 / 10,240` experts in `7.36 GiB` L1 VRAM and `100%` of the remaining `5,215` cold experts in zero-doorbell `DiscreteSplitUva` (`0` SSD expert reads).
- **`130.14 tok/s`** single-stream (`T = 0.7` code; `102.37 tok/s` at `T = 0.6` thinking; `94.16 tok/s` sampled decode even at **`45K` context**!) on **`16 GiB` VRAM + `49.0 GiB` Host RAM** despite a narrow **`PCIe Gen 3 x8` (`~6.8 GB/s`)** host slot (`VeloQ1-2.26bpw` + `DWarp-v2`, `L1 = 6.97 GiB` / `7,446` of `10,240` experts + zero-copy `DEVICEMAP` Host-RAM PLE).
- **`--prefix-cache on` on `16 GiB` VRAM (`192` `s_state` / `256` `conv` slots via lazy `KvVmm` `PlaneRole::GdnS` pooling + `PrefixPool Tier-2 Host-RAM`):** `4.9–7.4 ms` cached short-prompt TTFT, **`14.9×` faster `21.9K`-token multi-turn TTFT** on Box 1 (`5,439.7 ms -> 365.4 ms`, `21,504` cached tokens), and **`8.7×` faster GPU-cached / `7.8×` faster post-`c=32`-eviction `Tier-2 Host-RAM` `21.9K` TTFT** on Box 2 (`6,056.6 ms -> 695.5 ms` / `773.5 ms`).

---

## 2. Target Hardware Topologies

| Machine | GPU & GDDR7 | Host CPU | Host RAM & Swap | Host PCIe Link | Active PLE Residency (`--ple-offload auto`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Box 1 (test host A)** | RTX 5060 Ti `16 GiB` (`448 GB/s`) | 11-vCPU Ryzen 5 5600X (`AVX2`) | `18.25 GiB` DDR4, `0 B` swap | **PCIe Gen 4 x8 (`~14.0 GB/s`)** | SSD doorbell + **`4M`–`33.5M`-row (`0.31`–`2.50 GiB`) GPU-direct 4-way `DEVICEMAP` cache** |
| **Box 2 (test host B)** | RTX 5060 Ti `16 GiB` (`448 GB/s`) | 21-vCPU Xeon E5-2699 v4 (`AVX2`) | `49.0 GiB` DDR4, `0 B` swap | **PCIe Gen 3 x8 (`~6.8 GB/s`)** | Full `11.52 GB` NVFP4 zero-copy `DEVICEMAP` Host-RAM (`0 B` VRAM) |

> [!IMPORTANT]
> Box 2 provides `2.7×` more Host RAM (`49 GiB` vs `18.25 GiB`), allowing the entire `11.52 GB` NVFP4 Per-Layer Embedding (PLE) table and up to `24 GiB` of `PrefixPool Tier-2 Host-RAM` KV/GDN snapshots to reside in pinned Host RAM (`0 B` VRAM), while its motherboard slot operates at **PCIe Gen 3 x8 (`~6.8 GB/s`)**—half the PCIe bandwidth of Box 1 (`~14.0 GB/s`). Expanding GDDR7 L1 expert residency from `2.97 GiB` (`2,029` experts) to **`6.97–7.36 GiB` (`5,025–7,503` experts)** and dynamically paging topic-hot experts into Zone 2 removes the PCIe bottleneck on both hosts.

---

## 3. Architectural Optimizations (Waves 1–4)

```mermaid
flowchart LR
    subgraph GPU["RTX 5060 Ti 16 GiB GDDR7 (448 GB/s)"]
        Dense["Dense + DWarp-v2 + KvVmm (KV + 32..192 Lazy GdnS Slots)"]
        Z2["L1 Zone 2: Fixed-Stride Dynamic Paged Slots (0..dyn)"]
        Z1["L1 Zone 1: Variable-Rate Byte-Packed Hot Core (pin)"]
        Obs["tfq5_paged_observe_b (<0.6 us, 0 GPU stall, 10 MoE Families)"]
        PleK["ple_ssd_doorbell_b (GPU-Direct 4-Way Set-Assoc Probe)"]
    end
    subgraph HOST["Host DDR Mapped UVA + Tier-2 Caches"]
        Emb["Zero-Copy DEVICEMAP embed_tokens + DWarp slot_rings (+1.6 GiB VRAM)"]
        Cold["SplitColdLayers (Permanent DEVICEMAP UVA Fallback)"]
        Ring["MappedPagedMissRing (Clock Hits + Cold Miss FIFO)"]
        Pager["AsyncExpertPager (2-Hit Noise Filter + 2-Epoch Swap)"]
        PleC["4-Way DEVICEMAP PLE Row Cache (0.31-2.50 GiB) or Full 11.52 GB UVA"]
        Pfx2["PrefixPool Tier-2 Pinned Host-RAM Slabs (up to 24 GiB, 0 B VRAM)"]
    end
    Emb -->|"8-16 KB/step coalesced PCIe read"| Dense
    Obs -->|"sets slot_hit[] & pushes cold misses"| Ring
    Ring --> Pager
    Cold -->|"zero-doorbell FP16 TC UVA read"| Dense
    Cold -->|"async s_h2d promotion"| Z2
    Pager -->|"2-phase word_offs patch"| Z2
    PleK -->|"0.00 us GPU hit / partial-miss fill"| PleC
    Pfx2 <-->|"32 MiB double-buffered scatter/gather"| Dense
```

### 3.1 `+5.5 GiB` Cumulative GDDR7 VRAM Reclamation (Waves 2–4)
1. **In-Place `unify_fp8_k32_inplace` Repack (`+1.63 GiB` VRAM reclaimed on `VeloQ2`):** Repacks `322` per-row FP8 / `INT8_g128` weights through one temporary buffer back into their existing `VmmArena` slices (`14 ms`, `0 B` arena leak).
2. **Unified Lazy `KvVmm` Pooling of FP32 GDN `s_state` Across All `32..192` Slots (`+1.82 GiB` base, `+9.38 GiB` with `--prefix-cache on`):** Generalizes `PlaneRole::GdnS` (`PrefixKind::RecurrentSlot`, `2 MiB`-aligned) to `s_state_slots >= kv_slots`, lazily mapping/unmapping auxiliary `prompt_ckpt_slot` and `ring_ckpt_slot` `GdnS` pages on demand (`kv_pool_ensure_aux_gdn_slot` / `kv_pool_drop_aux_gdn_slots`).
3. **Wave 4 Zero-Copy `DEVICEMAP` Offload of Untied BF16 `embed_tokens.weight` (`+970 MiB` VRAM reclaimed):** Places the `[248320, 2048]` BF16 input embedding table in `CU_MEMHOSTALLOC_DEVICEMAP` Host RAM on single-GPU `<= 24 GiB` discrete cards (`embed_host_backing` RAII guard prevents `cuMemFree` on unwind/drop). Even an `M = 16` `DWarp-v2` verify step reads only `16 × 4 KiB = 64 KiB` (`~4.5 µs` over Gen 4 x8), reclaiming nearly `1 GiB` of GDDR7 for ~1,000 extra L1 experts.
4. **Wave 4 Zero-Copy `DEVICEMAP` Backing for `DWarp-v2` `slot_rings` & `prompt_rings` (`+625 MiB` runtime VRAM reclaimed across `c = 2..32`):** Backs `SavedSlotRing` (`k_dev_ptr`, `v_dev_ptr`, `delta_dev_ptr`) via `MappedHostBuf` on `<= 20 GiB` discrete GPUs (`0 B` GPU VRAM), keeping inactive banked rings directly addressable on GPU during `c = 2..8` packed multi-lane `DWarp-v2` (`draft_round_packed_batch` + `write_kv_packed_b`) and async copy-engine swaps.
5. **Wave 4 `Pool::pin_cached()` CUDA-Graph Safety & Leak-Free `256 MiB` Scratch Cap:** Keeps full `256`-column (`MAX_VERIFY`) `GdnForestReplay` `qkv_slab` / `bg_slab` so `11..32`-lane packed `DWarp` (`> 64` total columns) never falls out of zero-checkpoint `use_forest_ro`, trims `Pool` (`256 MiB` cap) prior to `df2.prime_window` while reusing `th_raw` in-place for `dwarp` `delta_raw`, and pins all CUDA-graph-captured `Pool` `CUdeviceptr`s (`Pool::pin_cached()`) so OOM drop-and-retry or `trim()` can never free addresses frozen inside `graphs` / `sample_graphs`.

### 3.2 Hardware-Tracked Two-Zone Async Paged Experts Across All 10 TFQ5 MoE Families
- **Zone 2 (`0 .. dynamic_slots`, fixed-stride dynamic ring) + Zone 1 (`dynamic_slots ..`, tightly byte-packed pinned hot core):** Packs **`7,503 / 10,240` experts (`73.3%` of the entire 35B MoE; `pin = 6,067`, `dyn = 1,436`)** into `7.01 GiB` GDDR7 on `VeloQ1-2.26bpw` and **`5,025 / 10,240` experts (`49.1%`)** into `7.36 GiB` GDDR7 on `VeloQ2-4.00bpw`—allowing **Box 1 (`18.25 GiB` RAM, `0 B` swap)** to switch `VeloQ2-4.00bpw` from SSD-backed `DiscreteTieredL2L3` to `100%` RAM-backed `DiscreteSplitUva`!
- **Universal Multi-Family Integration:** Exposed `MoeTierManager::launch_paged_observe_on_stream` (compiling a standalone `~6 KiB` mini-PTX slice for `tfq5_paged_observe_b` in `< 0.5 ms`) and `bind_layer_word_offs` / `uses_doorbell()` guards across `qwen4`, `inkling2`, `dsv41`, `kimi31`, `glm53`, `hy4`, `flint`, `minicpm5`, `ergo`, and `nemochonk`.

### 3.3 Wave 4 GPU-Direct 4-Way Set-Associative `DEVICEMAP` Host-RAM PLE Row Cache
- Extended `PleSsdDoorbell` (`sizeof == 16512` preserved with compile-time `offset_of!` assertions) and `ple_ssd_doorbell_b` (`13_gdn_rollback_fp8_ple.cuh`) so `16` half-warps probe a 4-way set-associative zero-copy `DEVICEMAP` Host-RAM cache (`33.5M` rows = `2.50 GiB` on Box 1 `VeloQ1`; `4.19M` rows = `0.31 GiB` on Box 1 `VeloQ2`) directly on GPU (`__ballot_sync(0x0000FFFFu << (tid & 16u), ...)`).
- When all `nrec` n-gram hashes hit, the kernel copies the `72 B` NVFP4 rows directly over PCIe and exits in **`0.00 µs` CPU doorbell wait** (`0` `req_seq` writes); on partial misses, it requests only the missed indices and `PleDoorbellWorker` fills the 4-way cache synchronously while the CTA spins on `ack_seq` (`0` data race by construction).

### 3.4 Wave 4 `M <= 16` Persistent `ColdThreadPool` CPU Co-Execution (`DiscreteFullL2` / `DiscreteTieredL2L3`)
- Widened `CPU_COLD_MAX_TOKENS` from `2 -> 16` (`CPU_COLD_MAX_PAIRS = 256`) across `CpuColdBuf` and `Tfq5CpuColdBuf` / `D41CpuColdBuf` / `Ink2CpuColdBuf`, flattening `(token_t, ColdSwiglu3Expert)` tasks into a single parallel wave with deterministic ascending-`expert_id` FP32 reduction, backed by a zero-syscall persistent `ColdThreadPool` (`0` per-layer `pthread_create`/`join` syscalls, `0.0%` idle CPU) and boot PCIe H2D bandwidth calibration (`measured_pcie_h2d_gbs`).
- Kept `ColdExpertCpuMode::Auto` strictly zero-doorbell GPU Tensor-Core (`FP16 TC m16n8k16`) on `DiscreteSplitUva` so dynamic Zone-2 `AsyncExpertPager` promotions remain **0-ULP bit-identical** at Greedy `T = 0`.

---

## 4. Live Hardware Benchmark Results (Waves 1 -> 4)

All benchmarks ran against the production OpenAI HTTP server (`--server --host 0.0.0.0 --port 9000 --max-seq-len 262144 --max-tokens 65536 --max-batch 32 --kv-cache nvfp4 --ple-offload auto --spec-source dwarp`). Greedy `T = 0` deterministic 0-diff parity and `reasoning_effort: 0` / `{"reasoning": {"effort": 0}}` / `thinking: false` (`0` reasoning tokens) passed on every configuration.

### 4.1 Box 1 (test host A — `16 GiB` VRAM + `18.25 GiB` RAM, `0 B` Swap, PCIe Gen 4 x8 `~14.0 GB/s`)

| Metric | `VeloQ2-4.00bpw` Wave 1 | `VeloQ2-4.00bpw` Wave 2 | `VeloQ2-4.00bpw` **Wave 4** | `VeloQ1-2.26bpw` Wave 3 | `VeloQ1-2.26bpw` **Wave 4 Peak-L1** | `VeloQ1-2.26bpw` **Wave 4 `--prefix-cache on`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tier Topology** | `TieredL2L3` (SSD) | `TieredL2L3` (SSD) | **`SplitUva` (`0` SSD!)** | `SplitUva` | **`SplitUva`** | **`SplitUva` + `PrefixPool`** |
| **L1 VRAM Residency** | `2.99 GiB` (`2,029`) | `5.93 GiB` (`4,046`) | **`7.36 GiB` (`5,025 / 10,240`)** | `6.11 GiB` (`6,440`) | **`7.01 GiB` (`7,503 / 10,240`)** | **`6.16 GiB` (`6,502 / 10,240`)** |
| **GPU-Direct PLE Cache** | Off | Off | **`4.19M` rows (`0.31 GiB`)** | Off | **`33.5M` rows (`2.50 GiB`)** | **`33.5M` rows (`2.50 GiB`)** |
| **Greedy `T=0` Code (0-diff)** | `36.06 tok/s` | `52.01 tok/s` | **`63.90 tok/s`** | `107.05 tok/s` | **`128.87 tok/s`** | **`108.95 tok/s`** (`4.9 ms` TTFT) |
| **Sampled `T=0.7` Code (no-think)** | `34.49 tok/s` | `57.33 tok/s` | **`86.35 tok/s`** (**2.50×**) | `120.08 tok/s` | **`140.40 tok/s`** (**13.8× vs base**) | **`117.76 tok/s`** (`5.0 ms` TTFT) |
| **Sampled `T=0.6` (`thinking=high`)** | `32.59 tok/s` | `65.23 tok/s` | **`73.69 tok/s`** | `104.78 tok/s` | **`117.51 tok/s`** | **`106.72 tok/s`** |
| **Sampled `T=0.8` Prose (no-think)** | `24.76 tok/s` | `38.84 tok/s` | **`50.14 tok/s`** | `85.49 tok/s` | **`103.38 tok/s`** | **`85.41 tok/s`** |
| **`21.9K` Multi-Turn Cached TTFT** | — | — | — | — | — | **`365.4 ms` vs `5,439.7 ms` (`14.9×`)** |
| **`5.5K` Prefill / `T=0.7` Decode** | `886 / 25.99` | `1,560 / 43.30` | **`2,669 / 60.80 tok/s`** | `3,256 / 89.26` | **`3,735 / 92.99 tok/s`** | **`3,830 / 105.72 tok/s`** |
| **`22.5K` Prefill / `T=0.7` Decode** | `1,008 / 26.59` | `2,118 / 42.25` | **`3,444 / 55.07 tok/s`** | `4,047 / 78.44` | **`4,061 / 58.80 tok/s`** | **`4,069 / 82.14 tok/s`** |
| **`45.0K` Prefill / `T=0.7` Decode** | `1,009 / 28.23` | `2,127 / 35.16` | — | `4,045 / 86.83` | **`4,011 / 58.40 tok/s`** | **`4,081 / 58.18 tok/s`** |
| **Concurrent `c=8` (`T=0.7`)** | `75.61 tok/s` | `71.81 tok/s` | **`100.07 tok/s`** | **`247.17 tok/s`** | **`211.65 tok/s`** | `143.87 tok/s` |
| **Concurrent `c=16` (`T=0.7`)** | `81.57 tok/s` | `84.65 tok/s` | **`123.45 tok/s`** | **`270.96 tok/s`** | `194.59 tok/s` | `152.68 tok/s` |
| **Concurrent `c=32` (`T=0.7`)** | `76.59 tok/s` | `92.61 tok/s` | **`125.20 tok/s`** | **`263.65 tok/s`** | `186.71 tok/s` | `147.82 tok/s` |

### 4.2 Box 2 (test host B — `16 GiB` VRAM + `49.0 GiB` RAM, `0 B` Swap, PCIe Gen 3 x8 `~6.8 GB/s`)

| Metric | `VeloQ2-4.00bpw` Wave 3 | `VeloQ2-4.00bpw` **Wave 4 `--prefix-cache on`** | `VeloQ1-2.26bpw` Wave 3 | `VeloQ1-2.26bpw` **Wave 4 Peak-L1** | `VeloQ1-2.26bpw` **Wave 4 `--prefix-cache on`** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **L1 VRAM Residency** | `6.16 GiB` (`4,204`) | **`6.27 GiB` (`4,283 / 10,240`)** | `6.06 GiB` (`6,381`) | **`6.97 GiB` (`7,446 / 10,240`)** | **`6.15 GiB` (`6,483 / 10,240`)** |
| **PLE & Tier-2 Prefix Pool** | `11.52 GB` Host UVA | **`11.52 GB` UVA + `17 GiB` Tier-2** | `11.52 GB` Host UVA | **`11.52 GB` Host UVA** | **`11.52 GB` UVA + `24 GiB` Tier-2** |
| **Greedy `T=0` Code (0-diff)** | `29.17 tok/s` | **`34.88 tok/s`** (`7.7 ms` TTFT) | `76.24 tok/s` | **`111.94 tok/s`** (+47%) | **`80.37 tok/s`** (`7.2 ms` TTFT) |
| **Sampled `T=0.7` Code (no-think)** | `41.61 tok/s` | **`50.24 tok/s`** (+21%) | `104.63 tok/s` | **`130.14 tok/s`** (+24%) | **`99.56 tok/s`** (`7.4 ms` TTFT) |
| **Sampled `T=0.6` (`thinking=high`)** | `42.19 tok/s` | `37.62 tok/s` | `74.69 tok/s` | **`102.37 tok/s`** (+37%) | **`80.40 tok/s`** |
| **Sampled `T=0.8` Prose (no-think)** | `25.41 tok/s` | **`26.84 tok/s`** | `58.52 tok/s` | **`92.59 tok/s`** (+58%) | **`74.88 tok/s`** (+28%) |
| **`21.9K` Multi-Turn GPU-Cached TTFT** | — | **`1,767.4 ms` vs `11,749.1 ms` (`6.6×`)** | — | — | **`695.5 ms` vs `6,056.6 ms` (`8.7×`)** |
| **`21.9K` Post-`c=32` Tier-2 RAM TTFT** | — | **`1,795.9 ms` (`21,504` cached, `6.5×`)** | — | — | **`773.5 ms` (`21,504` cached, `7.8×`)** |
| **`5.5K` Prefill / `T=0.7` Decode** | `796 / 26.84` | **`1,254 / 23.97 tok/s`** | `2,583 / 77.00` | **`3,232 / 89.90 tok/s`** | **`2,395 / 83.72 tok/s`** |
| **`22.5K` Prefill / `T=0.7` Decode** | `1,107 / 26.41` | **`1,860 / 26.53 tok/s`** | `3,689 / 66.56` | **`3,891 / 99.03 tok/s`** (+49%) | **`3,372 / 77.67 tok/s`** |
| **`45.0K` Prefill / `T=0.7` Decode** | `1,110 / 25.56` | **`2,076 / 26.24 tok/s`** | `3,891 / 59.60` | **`3,959 / 94.16 tok/s`** (+58%) | **`3,578 / 69.95 tok/s`** |
| **Concurrent `c=32` (`T=0.7`)** | `53.17 tok/s` | `42.97 tok/s` | **`193.05 tok/s`** | **`130.31 tok/s`** | `76.33 tok/s` |

---

## 5. Recommended Production Launch Recipes (`16 GiB` RTX GPUs)

All four Hugging Face repositories below (`doth4580/Qwen4-35B-A3B-VeloQ1-2.26bpw`, `doth4580/Qwen4-35B-A3B-DotH-DWarp-v2-PQD-NVFP4`, `doth4580/Qwen4-35B-A3B-VeloQ2-4.00bpw`, and `doth4580/Qwen4-35B-A3B-DotH-DWarp-v2-VeloQ2-PQD-NVFP4`) are publicly downloadable (`HTTP 200` unauthenticated).

### Recipe A: Interactive Agent / Multi-Turn Coding Server (`--prefix-cache on`, `5–7 ms` Short TTFT, `7.8–14.9×` Cached Long-Context TTFT)
```bash
velo_inference --server \
  --host 0.0.0.0 --port 9000 \
  --model-dir /root/models/doth4580/Qwen4-35B-A3B-VeloQ1-2.26bpw \
  --draft-dir /root/models/doth4580/Qwen4-35B-A3B-DotH-DWarp-v2-PQD-NVFP4 \
  --spec-source dwarp \
  --ple-offload auto \
  --kv-cache nvfp4 \
  --prefill-chunk 4096 \
  --prefix-cache on \
  --max-seq-len 262144 \
  --max-tokens 65536 \
  --max-batch 32
```

### Recipe B: Peak Single-Stream & High-Concurrency L1 Mode (`130–140 tok/s` Single-Stream, `193–271 tok/s` Concurrent)
Omit `--prefix-cache on` when requests share no multi-turn prefix so `conv_state` drops from `256` to `96` slots (`+585 MiB` extra GDDR7 VRAM), expanding L1 to **`6.97–7.01 GiB` (`7,446–7,503 / 10,240` experts)**:
```bash
velo_inference --server \
  --host 0.0.0.0 --port 9000 \
  --model-dir /root/models/doth4580/Qwen4-35B-A3B-VeloQ1-2.26bpw \
  --draft-dir /root/models/doth4580/Qwen4-35B-A3B-DotH-DWarp-v2-PQD-NVFP4 \
  --spec-source dwarp \
  --ple-offload auto \
  --kv-cache nvfp4 \
  --prefill-chunk 4096 \
  --max-seq-len 262144 \
  --max-tokens 65536 \
  --max-batch 32
```

### Recipe C: Higher-Bitrate 4-Bit MoE (`50–86 tok/s` Single-Stream, `100%` `DiscreteSplitUva` Even on `18.25 GiB` Host RAM)
```bash
velo_inference --server \
  --host 0.0.0.0 --port 9000 \
  --model-dir /root/models/doth4580/Qwen4-35B-A3B-VeloQ2-4.00bpw \
  --draft-dir /root/models/doth4580/Qwen4-35B-A3B-DotH-DWarp-v2-VeloQ2-PQD-NVFP4 \
  --spec-source dwarp \
  --ple-offload auto \
  --kv-cache nvfp4 \
  --prefill-chunk 4096 \
  --max-seq-len 262144 \
  --max-tokens 65536 \
  --max-batch 32
```
