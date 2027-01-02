# Research: Transferable Optimizations from Strata, Basalt, and Strata-rdna3 for `shifter-780m` (Radeon 780M — Glimmer & NemoChonk)

**Date:** 2027-01-02  
**Engine Baseline:** `shifter-780m` (`feat/nemochonk` @ `73ddc25`, pure-Vulkan RADV on AMD Radeon 780M `gfx1103`)  
**Target Models:**
- **Muse-Glimmer 1.5 30B** (`EXL3 2.5bpw`, `11.58 GB` total, 52 layers = 39 SWA-2048 + 13 Global-131K, GQA-16 `32Q/2KV`, `d=128`, `H=6656`, `FF=19968`, `V=202048`)
- **NemoChonk-Nano-95B-A7B** (`EXL3 2.18bpw`, `28.16 GB` total, active `2,566.2 MB` body + `604.5 MB` 6-bit `lm_head`, 8 DSA layers at `3,7,12,17,22,27,32,36`, `V=262144`)

---

## 1. Executive Summary & Priority Matrix

Three open-source MIT-licensed inference engines were audited from primary source code, kernels, and docs:

| Repo | Commit Audited | License | Backend | Primary Value for 780M Vulkan |
|---|---|---|---|---|
| [`niko1221/strata`](https://github.com/niko1221/strata) | `3a78c82` (`v0.2.49`, 2027-01-01) | MIT | CUDA / HIP / SYCL / Metal (no Vulkan) | Exact 2-stage Cauchy-Schwarz bit-plane LM head (`glimmer_bitplane_head.cuh`, `vhead_bitplane_r9700.cuh`, `nemochonk_bitplane_head.hpp`), Glimmer quantized global KV + WMMA FA-2, Compact SAM wide suffix matcher, dynamic draft vocab tail, `gfx1103` MES/UMA guardrails, tail/message-boundary prefix caching. |
| [`jesdga95/basalt`](https://github.com/jesdga95/basalt) | `e15ad30` (2027-01-02) | MIT | CUDA-only (Blackwell `sm_120/121` required) | 2-bit LM head proxy (`240 MiB` for NemoChonk) with exact rescore bounds (`head_proxy.cuh`, `q80_screen.cu`), Glimmer `int8`/`nvfp4` global KV accuracy data, `--late-edit-checkpoint` serving cache. |
| [`nicejunjie/Strata-rdna3`](https://github.com/nicejunjie/Strata-rdna3) | `4d3b7d1` (`v2.1.0`, 2026-12-29) | MIT | HIP / ROCm 7.10 (`gfx1100` 7900 XTX) | RDNA3 long-context indexer optimizations (`QSAQUAD` 4-lane-per-key scoring, `STRATA_QSA_DPF` INT8 key screening, `STRATA_QSA_PREFILTER` WMMA block pruning), DFlash2 confidence cutoff (`--draft-conf`), Linux host compaction/memory tuning (`SYSTEM_SETUP.md`). |

### Ranked Actionable Opportunities

| Priority | Target | Optimization | Source | Expected Impact on 780M | GTT Cost |
|---|---|---|---|---|---|
| **P0** | Glimmer (+ minor NC) | **Immediate kernel fixes in our own code:** `N_WAVES=1` for 5/6-bit `exl3_gemv`, wire `exl3_gemv_w16`, wire `glimmer_exl3_gemv_b16` for `T=2..4` (fixes `T×` head reads on `T=2..3`), drop dead `g_gemvb16` | Engine audit vs Strata/commit `984dba5` | Low-effort free decode/verify speedup; eliminates `2×–3×` `1.009 GB` head reads on `T=2..3` Glimmer verify | `0` |
| **P0** | Glimmer | **Tree-masked WMMA FlashAttention (`glimmer_attn_fa.comp`) + `Q8_0`/`Q4_0` Global KV + 16-wave `T=1` decode split** | Strata `glimmer_hip_flash_attn.cuh` + Basalt `precision/museglimmer.md` | **8×** less KV traffic on `PASTree-16` verify (`211 ms → ~26 ms` @ 32K, `846 ms → ~106 ms` @ 131K); `-47%` to `-72%` global KV traffic & GTT | **Saves `0.76–1.17 GiB`** |
| **P1** | Both (NC & Glimmer) | **Two-Stage LM Head Screening** (Basalt 2-bit proxy for tight-GTT NemoChonk; Strata 4-bit Cauchy-Schwarz or 2-bit proxy for Glimmer + DFlash draft head) | Basalt `head_proxy.cuh` + Strata `glimmer_bitplane_head.cuh`, `nemochonk_bitplane_head.hpp` | **NemoChonk:** `8.47 → ~3.5 ms` (`~5 ms/step`, **+9–10%** 1-slot / **+6%** 2-slot). **Glimmer:** `~15.3 → ~5–6 ms` (and DFlash draft head `~10.5 → ~4–5 ms`) | NC: `+240 MiB` (2-bit); Glimmer: `+392 MiB` (2-bit) or `+3.1 MiB` (reuse `full_head_q4.bin` + `rho_sb`) |
| **P1** | NemoChonk (256K) & Qwen4 | **DSA Indexer Decode: `Q8_0` `dsaIdxKCache` + `QSAQUAD` 4-lane vectorized scoring + Shared-KV MQA decode + batched `run_nc_batch` MTP DSA** | Strata-rdna3 `qsa_select.cu` + Strata `NEMOCHONK.md` | Halves 256K indexer bandwidth (`16.3 → 8.6 ms`/step for 2 slots), reduces warp shuffles `5 → 2`, cuts decode KV fanout, removes serial MTP DSA barriers | **Saves `480 MiB`** across 2 slots (`240 MiB`/slot) |
| **P2** | Both | **Speculative & Serving Refinements:** Compact SAM wide suffix (`W=24..32`), dynamic context-vocab tail on shortlists, DFlash `--draft-conf`, NemoChonk GPU argmax (`4 B` D2H), message-boundary prefix checkpointing | Strata `glimmer_suffix.hpp`, `NEMOCHONK_ENGINE_ARCHITECTURE.md`, `MESSAGE_BOUNDARY_CACHE.md`; Strata-rdna3 `QWEN4.md` | Higher speculative accept lengths on code/agentic edits; eliminates `1–2 MiB`/step D2H logit copies; faster edit-retry TTFT | Negligible (`< 10 MiB`) |
| **P2** | Host (pve) | **Linux 780M Compaction Hygiene:** `vm.compaction_proactiveness=0` (currently `20`), avoid `MemoryHigh` in systemd | Strata `RADEON_780M.md`, `hip_uma_guard.hpp`; Strata-rdna3 `SYSTEM_SETUP.md` | Eliminates background compaction jitter during model reloads / mmap `embed_tokens` reads | `0` |

---

## 2. Target Hardware & Engine Baseline (`73ddc25`)

- **Host:** AMD Radeon 780M (`gfx1103`, RDNA3, 12 CUs, Wave32 WMMA, `dp4a`), 32 GB DDR5-4800 (`~66.1 GB/s` sustained practical bandwidth), Linux `6.17.2-1-pve`, Mesa RADV, `amdgpu.cwsr_enable=0`, `ttm.pages_limit=7340032` (`28.0 GiB` GTT).
- **NemoChonk-Nano-95B-A7B (`EXL3 2.18bpw`, `28.16 GB`):**
  - 1-slot decode: `53.3 ms/tok` (`18.0 tok/s`, ~88% of DDR5 ceiling). `lm_head` (`604.5 MB`, 6-bit EXL3) takes **`8.47 ms`** (`71.3 GB/s`) = **15.9%** of 1-slot step time.
  - 2-slot (`2 × 256K` `Q4_0` DSA KV, `27.14 GiB` GTT, `~1.11 GiB` free GTT): `83.5–83.7 ms/step` (`23.9 agg tok/s` with `glimmer_exl3_gemv_b16`). `lm_head` is **10.2%** of step time.
  - Prefill: `438.4 tok/s` @ 4K (`9.34 s`), live lone `420–459 tok/s`.
  - DSA KV layout (`src/nemochonk.cpp:2503-2504`): 8 DSA layers (`3,7,12,17,22,27,32,36`). `K` & `V` are `Q4_0` (`144 B`/row), **but indexer keys `dsaIdxKCache` are stored in FP16 (`256 B`/row = `512 MiB`/slot = `1,024 MiB` across 2 slots = `47.1%` of the entire `2,176 MiB` DSA KV pool)**.
- **Muse-Glimmer 1.5 30B (`EXL3 2.5bpw`, `11.58 GB`):**
  - Weight breakdown: `2.69 GB` BF16 `embed_tokens` (CPU/mmap) + `7.88 GB` body EXL3 + `1.009 GB` 6-bit EXL3 `lm_head`. EXL3 bitrate histogram: `[2b:98, 2.5b:164, 3b:49, 3.5b:48, 4b:49, 5b:8, 6b:1(lm_head)]`.
  - GPU footprint: `10.08–12.30 GiB` @ `131K` → **`~15.7–17.9 GiB` free GTT**.
  - No-draft decode: `5.60 tok/s` (`~178.6 ms/tok`; `lm_head` `1,009 MB` ≈ `15.3 ms` = **8.6%** of step).
  - Speculative decode (`DFlash-2` + `PASTree-16` + `ENGINE_PROMPT_LOOKUP=6/4`): `20.4–26+ tok/s` greedy, `12.1 tok/s` at `T=1.0`; round `~345 ms` (`draft 55 ms` including `~10.5 ms` for `full_head_q4.bin` `673 MB`, `verify 286 ms`, `commit 4 ms`).
  - Prefill: `157 tok/s` base @ 4K, `450–550 tok/s` with `LazyLLM`.

---

## 3. High-Impact Actionable Optimizations

### 3.1 Two-Stage LM Head Screening (`Bit-Plane` / `2-Bit Proxy`) — **Both Models**

**Primary Sources:**
- **Strata:** `engine/src/glimmer/glimmer_bitplane_head.cuh:1-28,737-837,926-1115,2046-2065`; `engine/src/kernels/cuda/vhead_bitplane_r9700.cuh:1-80`; `engine/include/strata/nemochonk/nemochonk_bitplane_head.hpp:5-20`.
- **Basalt:** `include/basalt/kernels/head_proxy.cuh:19-21,53-240`; `src/kernels/cuda/{mx_screen.cu,q80_screen.cu,head_topk_screen.cu}`; `docs/models/mistral5.md:52-56`; `docs/precision/mistral5.md:32-41`.

**How the Two Approaches Work:**
1. **Strata Exact Bit-Plane + Cauchy-Schwarz Pruning (`glimmer_bitplane_head.cuh`, `nemochonk_bitplane_head.hpp`):**
   - Splits an `>4.5 bpw` `lm_head` into a low-precision Stage-1 plane (`4-bit` `hi_tiled` + per-32 FP16 scale `d_tiled`, or progressive `H4+M2+L2` for NemoChonk) plus an 8-group residual L2 norm `rho_sb` (`FP16`, `16 B`/row) computed offline/at load.
   - Stage 1 scores all `V` rows (on RDNA3 `gfx1103`, `vhead_bitplane_r9700.cuh:1-80` verifies Wave32 INT8 `16×16×16` WMMA works cleanly for batched Stage 1) and computes a sound upper bound using the per-group activation L2 norm and `rho_sb` with a `1.005×` safety factor.
   - Only rows whose upper bound beats the current `top_k` / `argmax` / `min_p` cutoff are rescored in Stage 2 against the full-precision weights — **mathematically exact** (zero missed `argmax` or `min_p` survivors). Also provides a fused `draft_topk16_fast` mode for speculative draft heads.
2. **Basalt 2-Bit Head Proxy (`head_proxy.cuh:53-240`, `docs/precision/mistral5.md:32-41`):**
   - Stores a compact **2-bit symmetric copy + per-32 FP16 scale** (`2.5 bpw` effective = `3/8` the size of 6-bit EXL3).
   - For NemoChonk (`V=262,144`, `K=3072`), the 2-bit proxy is **`240 MiB`** vs `604.5 MiB` for 6-bit EXL3.
   - Stage 1 scans the 2-bit proxy; Stage 2 rescored survivors within `kDelta = 5.0` (`4` logits of the 64th-best score for `top_k <= 64`, or `12` logits for `min_p >= 0.001`) exactly against the full head, falling back to full-head scoring when logprobs or grammar masks are requested.

**Why It Wins on 780M & Exact Math:**
- Both models use a **6-bit EXL3 `lm_head`** — the single heaviest single-matrix read per token:
  - **NemoChonk:** `604.5 MB` → `8.47 ms` (`15.9%` of 1-slot decode, `10.2%` of 2-slot decode). With **`1.11 GiB` free GTT** at `2×256K`, a 4-bit copy (`~436 MiB` + scratch) is tight, whereas Basalt's **2-bit proxy (`240 MiB`)** fits immediately (and fits even more comfortably once `dsaIdxKCache` is compacted to `Q8_0` for `+480 MiB` free GTT).
    - Stage 1 read: `240 MB / 66.1 GB/s ≈ 3.6 ms` (likely `~3.4 ms` given 6-bit already achieves `71.3 GB/s`).
    - Stage 2 exact EXL3 rescore of `~128–512` surviving rows (`8–32` EXL3 16-row tiles): `< 0.15 ms`.
    - **Net saving: `~4.8–5.0 ms/step` → `+9–10%` 1-slot decode (`18.0 → ~19.7 tok/s`), `+6%` 2-slot decode (`23.9 → ~25.4 agg tok/s`).**
  - **Glimmer (`15.7–17.9 GiB` free GTT):** `1,009.4 MB` 6-bit `lm_head` (`~15.3 ms` @ `66 GB/s`, `8.6%` of no-draft decode) + DFlash's existing `full_head_q4.bin` (`673 MB`, `~10.5 ms` per draft round).
    - **Option A (zero extra head copy for DFlash + exact Stage 1 for main head):** Reuse `full_head_q4.bin` (`673 MB`) + add only `rho_sb` (`202,112 × 16 B = 3.1 MiB`!) for exact 4-bit Cauchy-Schwarz screening on main greedy decode (`15.3 → ~10.2 ms`, saving `~5 ms`), OR build a **2-bit proxy (`~392 MiB`)** that accelerates **both** main `lm_head` (`15.3 → ~6.0 ms`, saving `~9.3 ms`) and DFlash draft head (`10.5 → ~4.5 ms`, saving `~6 ms` per draft round).
- **EXL3 Implementation Note:** Because EXL3 packs weights in `16×16` trellis tiles, Stage 2 should rescore at **16-row tile granularity** (matching Strata's `16`-row `tile_hi` layout in `glimmer_bitplane_head.cuh`), dispatching `exl3_gemv` over a compact GPU list of surviving tile indices (`vkCmdDispatchIndirect` or small fixed-cap survivor buffer).

---

### 3.2 Glimmer: Tree-Masked WMMA FlashAttention + Quantized Global KV + 16-Wave Decode Split — **Glimmer**

**Primary Sources:**
- **Strata:** `docs/MUSE_GLIMMER.md:125-140` (`fp16`/`q8_0`/`q4_1`/`q4_0`/`nvfp4` global KV while keeping the 39 SWA rings `fp16`); `engine/src/glimmer/hip/glimmer_hip_flash_attn.cuh:470-650` (Wave32 FP16 WMMA FA-2 GQA-16 with on-the-fly `Q4_0`/`Q8_0` LDS dequant).
- **Basalt:** `docs/models/museglimmer.md:106-124`; `docs/precision/museglimmer.md:70-82` (`int8` KV = `272 B`/pos/layer vs `512 B` FP16 → `mean KLD 0.0098` vs `0.0083`, `top-1 94.5%` vs `94.3%`; `nvfp4` 13 global layers = `144 B`/pos/layer).

**Critical Bottlenecks Found in Our `src/glimmer.cpp`:**
1. **`PASTree-16` verify disables FlashAttention and amplifies KV reads `32×`:**
   - At `src/glimmer.cpp:492`, `useFa` is forced `false` whenever `treeMasks != nullptr`.
   - This routes `T=16` `PASTree` verification through `glimmer_attn_split` (`src/glimmer.cpp:621-622`) with `grid = (nSplits, nkv * gBlocks = 4, T = 16)`.
   - Because `gBlocks=2` splits the 16 Q heads per KV head into two separate 8-head WGs **and** `grid.z = T = 16` launches independent WGs for every token in the tree, each global layer re-reads its KV cache **`2 × 16 = 32` times** per verify step:
     - At **4K ctx** (`52 MiB` global KV across 13 layers): `32 × 52 MiB = 1.625 GiB` → **`~26 ms`**
     - At **32K ctx** (`416 MiB` global KV): `32 × 416 MiB = 13.0 GiB` → **`~211 ms`** (nearly doubling verify latency!)
     - At **131K ctx** (`1.625 GiB` global KV): `32 × 1.625 GiB = 52.0 GiB` → **`~846 ms`** per verify round!
     - Even the 39 SWA-2048 rings (`78 MiB` total) suffer `32×` = `2.50 GiB` (**`~40 ms`**) on every `PASTree-16` verify round once `ctx >= 2048`!
2. **Hardcoded FP16 KV (`src/glimmer.cpp:198-207`, `src/shaders/glimmer_attn_prep.comp:73,79`):**
   - Global KV uses `1.625 GiB` @ 131K (`512 B`/pos/layer), whereas `Q8_0` (`272 B`/pos/layer) cuts it by **`47%`** (`0.86 GiB`) with near-zero quality loss (Basalt measured `+0.2%` top-1, `0.0098` KLD), and `Q4_0` (`144 B`/pos/layer, already implemented in our `common.glsl` `KVQ4_ROW`) cuts it by **`72%`** (`0.46 GiB`). Keep the 39 SWA rings (`78 MiB`) in FP16 for full local-window fidelity.
3. **`T=1` decode `gBlocks=2` doubles KV reads:**
   - Even without trees, `gBlocks=2` reads global KV twice (`104 MiB` @ 4K, `832 MiB` @ 32K, `3.25 GiB` / `52.9 ms` @ 131K). A 16-wave WG (16 Q heads sharing 1 KV head load in LDS/SGPRs) cuts `T=1` attention KV bandwidth in half.

**Concrete 3-Step Fix:**
1. Add optional `treeMasks` bitmask checking to `glimmer_attn_fa.comp` for keys `kp >= pos0` (zero overhead when `hasTreeMask == 0`) and enable `useFa` for `PASTree-16` verify (`T=16`). This immediately cuts KV reads **`8×`** on both the 13 global layers AND the 39 SWA layers (`~40 ms → ~5 ms` SWA at any `ctx >= 2K`; `211 ms → ~26 ms` global @ 32K; `846 ms → ~106 ms` global @ 131K).
2. Add `ENGINE_GLIMMER_KV_Q8=1` (and optional `Q4`) on the 13 global layers only, reusing `common.glsl` `KVQ8_ROW`/`KVQ4_ROW` dequant inside `glimmer_attn_fa.comp` and `glimmer_attn_split.comp` (halving remaining attention traffic and saving `0.76–1.17 GiB` GTT).
3. Switch `T=1` `glimmer_attn_split.comp` to 16 Q-heads per WG (`gBlocks=1`) to eliminate the `2×` decode KV duplication.

---

### 3.3 NemoChonk Long-Context DSA Indexer & Sparse Attention — **NemoChonk (and Qwen4)**

**Primary Sources:**
- **Strata-rdna3:** `docs/rdna3/QWEN4.md:130-149`; `src/kernels/cuda/qsa_select.cu:1176-1238,2965-3010,3910-4014`.
- **Strata:** `docs/NEMOCHONK.md:119`; `docs/nemochonk/NEMOCHONK_ENGINE_ARCHITECTURE.md:33`; `docs/nemochonk/NEMOCHONK_REMAINING_10PCT_CHECKLIST.md:21`.

**Bottlenecks Found in Our `src/nemochonk.cpp` & `src/shaders/nc_dsa_*.comp`:**
1. **FP16 `dsaIdxKCache` dominates KV memory & 256K decode bandwidth (`src/nemochonk.cpp:2503-2504`):**
   - Even with `ENGINE_KV_Q4=1`, `dsaIdxKCache` stays **FP16 (`256 B`/key)** = `512 MiB`/slot = **`1,024 MiB` across 2 slots** (`47.1%` of the `2,176 MiB` DSA KV pool).
   - At 256K context, scoring 8 DSA layers reads `8 × 262,144 × 256 B = 536.9 MB`/token (**`1,073.7 MB`/step for 2 slots = `16.3 ms` @ `66 GB/s`** — nearly 20% of a 2-slot step!).
2. **Scalar 32-lane-per-key scoring in `nc_dsa_score.comp` (`src/nemochonk.cpp:1194,1607,3140,3446`):**
   - Uses 1 full Wave32 per key with 4 uncoalesced scalar `F16` reads inside the 4-head loop and 5 butterfly shuffles.
   - Strata-rdna3's **`QSAQUAD`** (`qsa_select.cu:1176-1238`) assigns **4 lanes per key** (8 keys per Wave32), hoisting vectorized loads outside the head loop and reducing shuffles from `5 → 2` (bit-identical reduction tree; measured `457 → 217 µs`/layer @ 1M, `+9–11%` decode @ 1M, `+2–3%` @ 256K).
3. **2-Stage Exact Screening (`STRATA_QSA_DPF` / `STRATA_QSA_PREFILTER`):**
   - For decode (`qsa_select.cu:2965-3010`), maintaining an INT8 key copy + error bound against the prior step's top-k cutoff cuts 1M-ctx scoring `2.9 → 1.9 ms`/window (`+9.5–10.4%`). For NemoChonk at 256K, storing `dsaIdxKCache` directly as **`Q8_0` (`136 B`/key = `128 × int8 + fp16 scale`)** immediately saves **`480 MiB` GTT across 2 slots** AND cuts 256K indexer reads from `1,074 MB → 570 MB` (**`16.3 ms → 8.6 ms`/step**). (Or 16-token `FP8` bounding envelopes per Strata `NEMOCHONK_ENGINE_ARCHITECTURE.md:33` for `~90%` block pruning at 128K–256K.)
   - For long-prompt prefill (`>= 82K` ctx), `STRATA_QSA_PREFILTER` (`qsa_select.cu:3910-4014`, 1-WMMA FP16 prefilter with error bound `C1=1.1e-3, C2=3.5e-7`) ports directly to our `nc_dsa_score_wmma.comp` and `qwen4_qsa_score.comp` (`+19%` @ 512K, `+33%` @ 1M, bit-identical).
4. **Serial per-token DSA in `run_nc_batch` (`src/nemochonk.cpp:1158-1205`):**
   - Unlike `run_nc_batch_slots` (which stage-batches), `run_nc_batch` (used for MTP verify `T=2..5`) runs indexer + score + top-k + attention in a serial per-token loop with barriers between tokens. Switching `T >= 2` to batched `nc_dsa_score_b` / `nc_dsa_score_wmma` removes redundant indexer key reads (`T× → 1×`) and `3×(T-1)` barriers per DSA layer.
5. **16-head independent KV reads in decode `nc_dsa_attn_q4.comp` (`src/nemochonk.cpp:1632,3148`):**
   - Decode launches `grid=(1, 16, 1)` (1 Wave32 per Q head), so all 16 Q heads independently fetch the same 1 shared MQA KV head (`16×` KV traffic unless L2 caches it). Prefill already has `nc_dsa_attn_q4_mqa_wmma.comp` (1 WG sharing 1 KV load across all 16 Q heads; Strata `docs/NEMOCHONK.md:119` explicitly uses 16-warp Shared-KV MQA for decode for this reason). Worth benchmarking a 4-wave or 16-wave Shared-KV MQA decode kernel on 780M.

---

### 3.4 Immediate Low-Effort Kernel Fixes Found While Auditing Our Repo — **Glimmer & NemoChonk**

Cross-checking our own Vulkan kernels against Strata and our recent NemoChonk wins (`984dba5`, `786b68c`, `73ddc25`) turned up four immediate, zero-risk fixes:

1. **Port `N_WAVES=1` for 5-bit & 6-bit `exl3_gemv` to Glimmer & DFlash:**
   - Commit `984dba5` proved `N_WAVES=1` beats `N_WAVES=2` for 5/6-bit `exl3_gemv` on 780M (NemoChonk `lm_head` reached `71.3 GB/s`).
   - Yet `src/glimmer.cpp:158`, `src/glimmer_dflash.cpp:96`, and `src/qwen4_dflash.cpp:104` still hardcode `nWaves = (b == 5u || b == 6u) ? 2u : 1u`, penalizing Glimmer's `1,009 MB` 6-bit `lm_head` and 8 5-bit attention matrices.
   - Similarly, `src/nemochonk.cpp:2420` still uses `nW=2` on its split-K `T=1` `exl3_gemv` path.
2. **Wire 16-wave `exl3_gemv_w16.comp` (`786b68c`) into Glimmer:**
   - `exl3_gemv_w16.comp` uses the exact same `Exl3GemvPush` layout as `exl3_gemv.comp`, yet Glimmer does not dispatch it at all (especially helpful on narrow `k_proj`/`v_proj` `N=256` where 16 waves improve CU occupancy).
3. **Fix Glimmer `T=2..3` `lm_head` reading `1.009 GB` `T` times + wire `glimmer_exl3_gemv_b16`:**
   - At `src/glimmer.cpp:690,702`, when `allLogits=true` and `T=2..3`, `headRes = (T < 8u)` is `true`. In `glimmer_gem_only` (`src/glimmer.cpp:409`), `g_gemvb8` requires `!useRes` and `g_gemm16` requires `T >= 4`, so `T=2..3` falls back to `g_gemv_r1_6` with `grid.y = T` — reading the entire **`1.009 GB` `lm_head` `T` times** (`~30–46 ms` instead of `~15 ms`)!
   - Wiring `glimmer_exl3_gemv_b16` (16-wave, supporting `RESIDUAL=1` and `MAX_T=2/3/4`) fixes Glimmer `T=2..3` body & head AND upgrades NemoChonk's `pGemvB4`/`pGemvB4Head` (`src/nemochonk.cpp:2442-2443`, currently still 8-wave `glimmer_exl3_gemv_b`).
4. **Remove dead `g_gemvb16_*` pipeline allocations:**
   - `src/glimmer.cpp:163-164` and `src/glimmer_dflash.cpp:100-101` compile and allocate `g_gemvb16_*` pipelines at startup, but `T <= 3` always selects `gemvb8` and `T >= 4` selects `gemm16`, making them unreachable dead code.

---

## 4. Medium-Impact Optimizations (Speculative Decoding, Sampling, Serving & Host)

### 4.1 Compact Suffix Automaton (SAM) + Wide Suffix Proposals (`Strata`)
- **Source:** `strata/engine/src/glimmer/glimmer_suffix.hpp:463-500,909-1255`.
- **Idea:** Replace linear-scan suffix lookup (`src/prompt_lookup.hpp`, `kWindow=32768`) with an `O(1)`-amortized `CompactSam` tracking `(first_end, prev_end, last_end)` plus cursor locking and adaptive wide suffix blocks (`W=24/32/64`).
- **Why it helps:** Avoids CPU scan latency spikes when `ENGINE_PROMPT_LOOKUP_VOTE=1` scans full 32K context, and lets Glimmer submit `W=24..32` contiguous copy proposals directly onto its `TM=32` `g_gemm32` verify path (amortizing `7.88 GB` body reads over 32 tokens instead of 6–16 during code edits/repetitive outputs).

### 4.2 Prompt-Lookup Cooldown, Temperature Gating & Syncing Glimmer's Tree
- **Source:** `strata/docs/MUSE_GLIMMER.md:184` (suffix lookup gated to `temperature=0`; always benchmark both `T=1.0` and `T=0.0`).
- **Finding on our host:** Commit `73ddc25` added `ENGINE_PROMPT_LOOKUP_COOLDOWN=3` and `ENGINE_PROMPT_LOOKUP_VOTE` in `/media-pool/shifter-780m/nemochonk`, but `start-glimmer-exl3.sh` currently runs from the older `/media-pool/shifter-780m/src` tree without cooldown/vote. Merging `73ddc25` into Glimmer's serving path and checking whether `T=1.0` benefits from cooldown or `T=0`-only gating prevents speculative regressions on creative prompts.

### 4.3 Draft Confidence Cutoff & Dynamic Context-Vocab Tail on Shortlists
- **Confidence-gated cutoff (`Strata-rdna3/docs/rdna3/QWEN4.md:120-121,288-305`):** `--draft-conf 0.35` on DFlash2 aborts low-confidence draft tails early so verify doesn't waste compute on dead branches; `STRATA_SPEC_FROZEN` fixes the speculative window-cost shape when deterministic outputs are needed.
- **Dynamic context-vocab tail (`Strata/docs/nemochonk/NEMOCHONK_ENGINE_ARCHITECTURE.md:44`):** `DynamicDraftScreeningHead` augments a static `32K` frequency shortlist with a live `1,024`-row context tail of tokens actually appearing in the current prompt/output (quantized on the fly from `lm_head`). Directly upgrades both NemoChonk's 65K SQ4 MTP shortlist (`decode_exl3_head_shortlist`, `src/nemochonk.cpp:2707`) and Glimmer's 32K `FR-Spec` shortlist (`src/glimmer_dflash.cpp:249`) for rare code identifiers, UUIDs, and non-English tokens.

### 4.4 On-GPU Greedy Argmax Fast Path for NemoChonk
- **Source:** `strata/docs/NEMOCHONK.md:123` (`4 B` D2H vs `1 MiB/tok` logits download).
- **Gap in our engine:** `src/nemochonk.cpp:1787` copies `262,144 × 4 B = 1.05 MiB` per slot per step (`2.1 MiB` for 2 slots) to CPU, and `src/glimmer.cpp:743` copies `808 KiB` on `T=1` decode. Glimmer already has `glimmer_argmax.comp` for tree verify; porting a 1-dispatch GPU argmax (and optional top-k/min-p filter) to NemoChonk `step`/`multi_slot_step` when `temp == 0 && !logprobs` avoids copying `1–2 MiB`/step and scanning `262K` floats on CPU every decode step.

### 4.5 Near-Tail / Message-Boundary Prefix Checkpointing & Short-Prompt Preemption
- **Sources:** `strata/docs/PROMPT_CACHE_TAIL.md`; `strata/docs/MESSAGE_BOUNDARY_CACHE.md` (`-33.1%` first-edit TTFT); `basalt/docs/models/museglimmer.md:126-128` (`--late-edit-checkpoint`); `strata/docs/NEMOCHONK.md:16-30`.
- **Application:** Our engine already has `nemochonk_snapshot` / Glimmer KV snapshots and adaptive concurrent prefill chunking (`plan_feed_len`: `512` concurrent / `2048` solo in `shifter_serve/multislot.py:44`). Adding:
  1. Automatic checkpointing at the last user/tool message boundary (not just end-of-turn) speeds up agentic retries/edits where the final tool result or user prompt is modified.
  2. Short-prompt preemption at prefill chunk boundaries (let a waiting short prompt jump ahead when its tokens are `<= 0.5×` the active prompt's remaining prefill) improves interactive TTFT during concurrent 2-slot serving.

### 4.6 Linux 780M (`gfx1103`) Host & Reset Hygiene
- **Sources:** `strata/docs/RADEON_780M.md:59-64,100-104`; `strata/docs/AMD_HIP.md:542-546`; `strata/engine/include/strata/hip_uma_guard.hpp:172-218`; `strata/engine/include/strata/core/{kfd_quiet.hpp,kfd_settle.hpp}`; `Strata-rdna3/docs/SYSTEM_SETUP.md:12-76`.
- **Already aligned on our pve host:**
  - `amdgpu.cwsr_enable=0` and `ttm.pages_limit=7340032` (`28.0 GiB` GTT) are set.
  - Pure-Vulkan GTT BOs are **not** subject to ROCm KFD userptr/HMM compaction faults (`SYSTEM_SETUP.md:27` explicitly notes kernel compaction does not relocate driver GTT BOs).
  - Our per-layer / 13-layer prefill `submit_wait` (`src/glimmer.cpp:543`, `src/nemochonk.cpp:2331`) already satisfies Strata's `<= 1.0 s` `gfx1103` MES submission ceiling (`hip_uma_guard.hpp:214-216`).
- **Actionable host tweaks:**
  - Set `sysctl -w vm.compaction_proactiveness=0` (currently `20` on pve) to stop background compaction churn during model reloads and mmap'd `embed_tokens` reads.
  - Never set systemd `MemoryHigh` on GPU inference units (use `MemoryMax` only, per `SYSTEM_SETUP.md`); keep `MADV_NOHUGEPAGE` in mind for any future large host-pinned arenas.
  - Strata's `kfd_quiet.hpp` independently corroborates that `gfx1103` (`gc 11.0.1`) MES resets are triggered by memory eviction/compaction pressure during active GPU submissions — consistent with our decision to skip SQ4 online weight conversion on tight-GTT NemoChonk.

---

## 5. Techniques Already Implemented in `shifter-780m` (No Duplicate Work Needed)

- **Native RDNA3 `dp4a` (`v_dot4_i32_iu8`):** `common.glsl:6` (`GL_EXT_integer_dot_product`), confirmed `int8 dot accelerated 1` at startup (Strata `RADEON_780M.md:12` gained `+55%` fixing a missing `gfx1103` macro that we never lacked).
- **RDNA3 Wave32 WMMA (`VK_KHR_cooperative_matrix`, `RADV_PERFTEST=cswave32`):** Used across EXL3 prefill (`glimmer_exl3_gemm256`, `nc_moe_wmma128/64/32`), FlashAttention (`glimmer_attn_fa`, `nc_dsa_attn_q4_mqa_wmma`), DSA indexer prefill (`nc_dsa_score_wmma`), and WY-factorized GDP (`nc_gdp_rec_wy`).
- **Fused Activation/Quant & Zero-Sync MoE Routing:** `g_nq4`, `g_nq2`, `nc_gdp_quant4`, `nc_exl3_quant_relu2`, `nc_wr_read_dual`, GPU MoE bucketing (`nc_moe_bucket`), stage-aliased prefill arena.
- **Serving & Speculation Foundations:** Adaptive solo/concurrent prefill chunking (`plan_feed_len`), 65K SQ4 MTP shortlist, Glimmer full-vocab Q4 DFlash head (`full_head_q4.bin`), and per-slot prompt-lookup cooldown/vote (`73ddc25`).

---

## 6. Explicitly Rejected / Non-Applicable for 780M Pure-Vulkan

- **Basalt Blackwell/CUDA kernels (`sm_120`/`sm_121` TMA, `mxf8f6f4`, `cp.async.cg`, PDL, CUDA Graphs):** Hardware/API incompatible (`basalt/CMakeLists.txt:5,84-88`).
- **Basalt STQ-Trellis (`PAIR1`) / dual-FP16 `exl3_act` / dual-stream `DQ=8` FP16 weight dequant:** Our checkpoints are ExLlamaV3 `mul1` (not `PAIR1`). Materializing FP16 weights to DDR5 DRAM (`66 GB/s`) loses to our fused on-the-fly INT8 WMMA (`ENGINE_GLIMMER_DEQ_PREFILL` was already measured slower and left opt-in at `src/glimmer.cpp:428-436`).
- **ROCm/HIP-specific machinery:** `hipBLASLt` tuning tables (`gfx1103-hipblaslt-100401.txt`), AQL packet dispatch (`kfdq.cpp`), `GPU_MAX_HW_QUEUES=8` idle-power parking, `KFD` settle/quiet — our engine is pure Vulkan RADV on a single async-compute queue (`src/vk.cpp:191-273`).
- **CPU+GPU hybrid MoE splitting / PCIe expert streaming / `STRATA_ARENA_SHM` / `STRATA_EXCHANGE_ROTATE` / `KV_PREFETCH` / `BATCHED_DMA`:** Built for discrete GPUs overflowing VRAM over PCIe. On 780M UMA, CPU and GPU share the exact same DDR5-4800 channels (`docs/radeon-780m.md:45`), and both Glimmer (`12.3 GiB`) and NemoChonk (`27.14 GiB`) are 100% GTT-resident; offloading experts to CPU only burns DDR5 bandwidth slower.
- **Lossy expert skipping (`--route-tail-skip` / `basalt/include/basalt/kernels/route_lossy.hpp`):** Explicitly removed by `Strata-rdna3` (`docs/DETAILS.md:1974`: *"It changed the answers for speed, so this engine has no such option any more"*) and unnecessary when 100% of experts fit in GTT.
- **SQ4 weight conversion on NemoChonk:** Out of scope — previously triggered `amdgpu` kernel oops/GPU wedge on this host under tight GTT.

---

## 7. Suggested Implementation Sequence

1. **Quick Win PR (Glimmer + NemoChonk, ~1 day):**
   - Switch `nWaves=1` for 5/6-bit `exl3_gemv` in `src/glimmer.cpp:158`, `src/glimmer_dflash.cpp:96`, `src/qwen4_dflash.cpp:104`, and `src/nemochonk.cpp:2420`.
   - Wire `exl3_gemv_w16` into Glimmer; wire `glimmer_exl3_gemv_b16` for Glimmer `T=2..3` (with `RESIDUAL=1`) and NemoChonk `T=3..4`; drop dead `g_gemvb16_*`.
   - Add `treeMask` support to `glimmer_attn_fa.comp` and enable `useFa` for `PASTree-16` verify + 16-wave `gBlocks=1` in `glimmer_attn_split.comp`.
   - Apply `sysctl vm.compaction_proactiveness=0` on pve.
2. **NemoChonk DSA + GTT Relief PR (~2 days):**
   - Quantize `dsaIdxKCache` to `Q8_0` (`-480 MiB` GTT across 2 slots, halving 256K indexer bandwidth) + `QSAQUAD` 4-lane vectorized `nc_dsa_score.comp` + batched `run_nc_batch` DSA + benchmark Shared-KV MQA decode + GPU greedy argmax (`4 B` D2H).
3. **Two-Stage LM Head Screening PR (~2–3 days):**
   - Implement Basalt-style 2-bit LM head proxy (`240 MiB` NemoChonk — fits cleanly in the expanded `~1.58 GiB` free GTT after Step 2; `392 MiB` Glimmer) with tile-granular (16-row) exact EXL3 Stage-2 rescore and `temp==0` / `top_k<=64` / `min_p>=0.001` gating.
4. **Glimmer Long-Context & Speculation PR (~2 days):**
   - Add `Q8_0`/`Q4_0` global KV for Glimmer's 13 global layers (keeping 39 SWA rings FP16).
   - Port `CompactSam` + wide suffix proposals (`W=24..32`), dynamic context-vocab tail on shortlists, and message-boundary prefix checkpointing.

---

## 8. Primary Sources Index

- **niko1221/strata (`3a78c82f1db91b6caccec3d5a8b0a4a284372aa0`, MIT):**
  - `docs/RADEON_780M.md`, `docs/AMD_HIP.md`, `docs/MUSE_GLIMMER.md`, `docs/NEMOCHONK.md`
  - `docs/nemochonk/NEMOCHONK_ENGINE_ARCHITECTURE.md`, `docs/nemochonk/NEMOCHONK_REMAINING_10PCT_CHECKLIST.md`
  - `docs/PROMPT_CACHE_TAIL.md`, `docs/MESSAGE_BOUNDARY_CACHE.md`
  - `engine/src/glimmer/glimmer_bitplane_head.cuh`, `engine/src/glimmer/glimmer_suffix.hpp`
  - `engine/src/glimmer/hip/{glimmer_hip_wmma.cuh,glimmer_hip_flash_attn.cuh,glimmer_hip_compat.hpp}`
  - `engine/src/kernels/cuda/vhead_bitplane_r9700.cuh`
  - `engine/include/strata/nemochonk/nemochonk_bitplane_head.hpp`
  - `engine/include/strata/hip_uma_guard.hpp`, `engine/include/strata/core/{arch_defaults.hpp,kfd_quiet.hpp,kfd_settle.hpp}`
- **jesdga95/basalt (`e15ad300de3821743d220db912f383685dda963e`, MIT):**
  - `CMakeLists.txt`
  - `docs/models/{mistral5.md,museglimmer.md}`, `docs/precision/{mistral5.md,museglimmer.md,exl3.md}`
  - `include/basalt/kernels/{head_proxy.cuh,route_lossy.hpp}`
  - `src/kernels/cuda/{q80_screen.cu,mx_screen.cu,head_topk_screen.cu,exl3_*.cu}`
- **nicejunjie/Strata-rdna3 (`4d3b7d1a2e71ebc30d6ac26bdbaf5fced4d6183b`, MIT):**
  - `docs/rdna3/{QWEN4.md,FLASH_NEXT.md,SUPPORTED.md}`, `docs/SYSTEM_SETUP.md`, `docs/RDNA3_SETTINGS.md`, `docs/DETAILS.md`
  - `src/kernels/cuda/qsa_select.cu`
- **Local `shifter-780m` baseline (`73ddc25`):**
  - `src/glimmer.cpp`, `src/glimmer_dflash.cpp`, `src/qwen4_dflash.cpp`, `src/nemochonk.cpp`, `src/prompt_lookup.hpp`, `src/vk.cpp`, `shifter_serve/multislot.py`
  - `src/shaders/{common.glsl,glimmer_attn_prep.comp,glimmer_attn_fa.comp,glimmer_attn_split.comp,glimmer_exl3_gemv_b16.comp,exl3_gemv_w16.comp,nc_dsa_score.comp,nc_dsa_attn_q4.comp,nc_dsa_attn_q4_mqa_wmma.comp,qwen4_qsa_score.comp}`
