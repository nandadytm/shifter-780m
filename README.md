# shifter-780m (nandadytm fork)

Pure-Vulkan LLM engine and OpenAI-compatible server for **Linux on AMD Radeon 780M (`gfx1103`, Mesa RADV)** — zero ROCm, HIP, or CUDA dependencies.

Forked from [`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m) (`bb0a4c4`), focused on **EXL3 support**, **Muse-Glimmer 1.5 30B**, **true 2-slot continuous batching with a dynamic `512K` paged KV pool**, and a **NemoChonk-Nano-95B-A7B EXL3 port** (2-slot `2 × 256K` serving, Round 7 perf, `[THINK]` chat parsing).

---

## Benchmarks (Radeon 780M, DDR5-4800)

*Measured on an **AMD Radeon 780M (`gfx1103`, 12 CUs, `28 GiB` GTT, Mesa RADV)** with **32 GB DDR5-4800** (`~30.5 GiB` usable OS RAM):*

| Model / Configuration | Context & KV | Prefill | Decode (1-slot) | Decode (2-slot / Spec) | GTT Used | Notes |
|---|---|---:|---:|---:|---:|---|
| **Qwen4-35B-A3B (`EXL3 3.65bpw` ablit, 2-slot)** | `512K` dynamic paged `Q4`, `SQ5`, `MTP K=2` | — | **41.4 tok/s** *(+56% vs `K=0` `26.5`)* | **43.2 agg tok/s** *(`26.9 + 23.9`)* | `23.17 GiB` | Live tool call `40.4 tok/s` (`82.6%` accept); 4K needle `39.6 tok/s` (`ok`); LCB v6 `31/50 (62.0%)` |
| **Qwen4-35B-A3B (`EXL3 3.65bpw` ablit, 1-slot)** | `128K` `Q8`, `SQ5`, `MTP K=3` | — | — | **41.6–51.5 tok/s** | `19.73 GiB` | Single-slot baseline (`K=3` MTP) |
| **Qwen4-35B-A3B (`SHI4`, 1-slot)** | `128K` `Q8`, `MTP K=3` | **852–868 tok/s** *(4K chunk)* / **780–793** *(7K–9K)* | — | **36.3–39.5 tok/s** *(1K)* / **29.6–31.9** *(7K–9K)* | `24.3–24.6 GiB` | `~62.9%` avg MTP accept |
| **Muse-Glimmer 1.5 30B (`EXL3 2.5bpw`)** | `DFlash-2` EXL3 + `LazyLLM` + `Q8_0`/`Q4_0` global KV | **469.6 tok/s** *(`LazyLLM=1` 4K, `8.72 s`)* / **178.0–178.2** *(4K dense, `22.98 s`)* / **181.2** *(2K dense, `11.30 s`)* | **6.2 tok/s** *(`161.4 ms/tok`, `+10.9%`)* | **29.4 tok/s** *(`PASTree-16` 4K, `71.1%` acc)* · **62.0 tok/s** *(`CompactSam` copy bursts)* · **12.1+ tok/s** *(`T=1.0` `treeN=12`)* | `9.43 GiB` *(`11.44` w/ DFlash)* | Fused `post_add+norm_quant`, `Qs`+`KV0/KV1` ping-pong FA (`-23.9%`), `40 KiB` single-pass `swig_q` (`-42.4%`), running-ptr branchless `gemm256`, `321.5 MiB` DFlash 2-bit head proxy (`12w`), `400.9 MiB` target head proxy, fused GU `T=1` |
| **NemoChonk-Nano-95B-A7B (`EXL3 2.18bpw`)** | `64K` `Q4_0` DSA KV, `s125` MTP | **420.4–426.2 tok/s** *(4K)* / **421.3–421.9** *(16K)* | **18.0 tok/s** *(`~55 ms/tok`, `58+ GB/s` = 88% of 66.1 GB/s read ceiling)* | **15.6–15.7 tok/s** *(4K ctx)* · MTP `K=1` **18.6 tok/s** *(`5.4 ms` 65K SQ4 draft, `81.2 ms` verify, `1.0 ms` replay-free commit; 63% accept)* | `24.95 GiB` *(`25.86` w/ MTP, `25.96` 65K SQ4 dl)* | `CHUNK=4096` WMMA prefill (`TM=128` grouped MoE `T>=4096`, zero-sync GPU MoE bucketing, reg-only `5b/6b` unpack), `MAX_T=2` verify, wide router, WY GDP, zero `BO_VA` |
| **NemoChonk-Nano-95B-A7B 2-slot (`EXL3 2.18bpw`, Round 8)** | `2 × 256K` `Q4_0` DSA KV + `Q8_0` indexer, `--spec-k 0` | **491.6 tok/s** *(4K, `+12.1%`)* · **479.0 tok/s** *(2K `W128`)* | **20.5 tok/s** *(`48.9 ms/tok`, `+10.8%`, `32/32` exact)* | **26.7 agg tok/s** *(`74.8 ms/step` live 2-slot w/ 4B GPU argmax, `+15.2%` vs Round 7; `24/24` exact on both slots)* | **26.52 GiB** *live GTT (`-371 MiB`, `1.48 GiB` free)* | `Q8_0` `dsaIdxKCache` (`-480 MiB` 2-slot) + `QSAQUAD` 4-lane scoring, `240 MiB` 2-bit LM head proxy (`-4.8 ms/tok`, exact), `MQA_DECODE=1`, 16-wave `b16` + `V4` `global_load_b128`, `W128_T=2048`, `pDsaLn` barrier overlap |

*(Qwen4 `3.65bpw` 2-slot tuning: `K=1` hit `33.4` single / `44.0` agg tok/s; `K=3` hit `34.6` single / `43.6` agg tok/s; `K=2` gave the best balance. Qwen4 `DFlash-2` EXL3 was also ported and profiled — `T=8` MoE expert-union blowup made it slower than native `MTP`, so it stays opt-in via `ENGINE_QWEN4_DFLASH=1`.)*

---

## What We Built

### 1. Qwen4-35B-A3B EXL3 True 2-Slot Batching & Fractional BPW
- **True 2-slot continuous batching (`--num-slots 2`)** with a dynamic shared **`512K` (`524,288`-pos) paged `Q4` KV pool** (`1,024 × 512`-token blocks) across all 13 Qwen4 KV/QSA GLSL shaders.
- **Per-slot MTP speculative decoding (`slot_step_spec`)** verifying both slots in one `T <= 8` pass with zero-copy full-accept swaps and GDN/PLE rollback on partial accept (`~1 MiB` extra per slot).
- **Fractional `2.5 / 3.5 bpw` EXL3 expert support** (`exl3_gemv_b` + `qwen4_exl3_bytes`) and opt-in **`Qwen4DFlash`** (`ENGINE_QWEN4_DFLASH=1`, `MaxVerify=8`).
- **Scheduler hardening:** interleaved `512`-token chunked prefill, mid-prefill KV exhaustion guard, and TDD coverage (`tests/test_multislot.py`).

### 2. Muse-Glimmer 1.5 30B EXL3 + DFlash-2 + LazyLLM
- **EXL3 checkpoint loader & forward pass** (`src/glimmer.cpp`) including fractional `2.5 / 3.5 bpw` trellis support, KV snapshot/restore/`trim_kv` prefix caching (including disk snapshots), and `shifter_serve` `GlimmerParser` / ATEM tool calling.
- **Pure-Vulkan `DFlash-2` EXL3 drafter** (`src/glimmer_dflash.cpp`) with `TM=16` FP16 WMMA conv, `CandidateSelector`, full-vocab `Q4` drafter `lm_head`, zero-copy logits + GPU argmax, `PASTree-16` tree verification, and fused `kv_compact+append_taps`.
- **Prefill & EXL3 kernel optimizations:** `24+8`-bit `v_mul_u32_u24` split for `mul1` LCG, `16`-wave `TM=256` ping-pong LDS `glimmer_exl3_gemm256`, `sh32` + `mul1_hash16` + register-only `5/6b` GEMM, fused RMSNorm+EXL3 quant, and **3-stage progressive `LazyLLM` token-pruning prefill** (`L7 → L19 → L31`, pinned system/tool prefix, radius-8 span smoothing).

### 3. NemoChonk-Nano-95B-A7B (`EXL3 2.18bpw`) Port — Phases 1–6
- **Loader (`load_exl3_nemochonk`):** file-backed BF16 `embed_tokens` via `::pread()` + `POSIX_FADV_DONTNEED` (`0` GTT), mixed-bpw `{2, 2.5, 3}` routed expert descriptor table (`NcExpertDesc`), fused `mixer.conv1d.weight`, `I16` trellis dtype, skips vision tower.
- **Pure-Vulkan engine (`src/nemochonk.cpp`):** 3-stream Wide Residual (`nc_wr_read_norm` / `nc_wr_write`), 32× Householder `P=3` GDP linear attention (`nc_gdp_conv`, `nc_gdp_rec`, `nc_gdp_gate_norm`), 8× NoPE DSA sparse MQA (`nc_dsa_layernorm`, `nc_dsa_score`, `nc_dsa_topk`, `nc_dsa_attn`), Latent Shortcut MoE (`nc_moe_router`, `nc_moe_accum`).
- **Performance pass (Phase 3):** zero-sync single-command-buffer decode, parallel indirect mixed-bpw MoE (`nc_moe_ind_quant` / `nc_moe_ind_gemv` with fused `ClampedReLU2`), `Q4_0` DSA KV (`144 B`/row, `~7×` smaller than FP32) + FP16 indexer keys (`ENGINE_KV_Q4=1`), fused `ClampedReLU2`+EXL3 quant (`nc_exl3_quant_relu2`), `ENGINE_EXL3_RES=0|1` body toggle.
- **`s125` MTP & rollback (Phase 4):** loads `mtp-s125-bf16-overlay.safetensors` + 7 DSA indexer tensors + 512 2-bit experts, adds `nc_bf16_matvec.comp`, exact GDP conv+rec snapshot rollback (`~24.5 MiB`, `0.0` diff parity), and `Model::nemochonk_mtp_draft()` (public API).
- **Verified on Radeon `780M` (`gfx1103`):** all 6 suites green (`nemochonk_exl3_loader_test`, `nemochonk_shaders_test`, `nemochonk_p3_test`, `nemochonk_e2e_test` in `Q4=0/1` × `RES=0/1`, `nemochonk_p4_test`).
- **Performance pass (real `EXL3 2.18bpw` weights on Radeon `780M`):**
  - **Decode `18.0 tok/s` (`54.5 ms/tok`, `58.2 GB/s` = 88% of measured `66.1 GB/s` DDR5 read ceiling):** 16-bit `mul1_hash16` (`w*0xDCD12D + ((w*0x83)<<24)`), `N_WAVES=1` across all `exl3_gemv` bit-widths incl. `6b` `lm_head` (`71.3 GB/s`, `8.47 ms`), Wave32 `subgroupAdd` GDP recurrence (`nc_gdp_rec`) & gate-norm, 4-slot parallel Q/K/V/OGate quant, vectorized `V2U` BF16/FP16 matvec (`67.0 GB/s`), subgroup router top-K (`0.40 ms`), `RESIDUAL=0` batched quant + indirect mixed-bpw MoE (`nc_moe_ind_gemv` `43–44 GB/s`).
  - **WMMA Prefill `420.4–426.2 tok/s` @ `4K` and `421.3–421.9 tok/s` @ `16K` (`CHUNK=4096`):** `glimmer_exl3_gemm256` with 16-wave parallel unpack; grouped MoE `nc_moe_wmma128`/`64`/`32` (`TM=128` at `T>=3072` = 1 tile/expert = `1.0x` weight reads, bit-exact `0.0` vs TM=64, `1.13-1.22x` faster at cnt>=96, physical trellis-address ordering, FP16 `moeSlotOut` scatter+accum, `nc_moe_ind_quant_g` residual-free; zero-sync GPU MoE bucketing `nc_moe_bucket` — one dispatch replaces host `moeIdx` download + CPU sort + upload (`-124 ms`/chunk host time, batch-slot prefills recorded in one submit)); `MAX_T=2` specialized verify gemv + 256-thread wide router logits; **batched verify schedule** (4-way quant/gemv overlap in GDP, batched dense DSA indexer/KV/attention, batched `T*topK` MoE slots, `nc_wr_read_dual` for MoE) + **replay-free `keep=1` rollback** (GDP conv/rec mid-state snapshot writes `snapMid` after token 0 → `verify` `101.9 → 81.2 ms`, `commit` `21.3 → 1.0 ms`); **chunkwise parallel WY GDP** (`nc_gdp_rec_wy`, `~20×` faster than Wave32, `2.5 ms`/1K layer; vec4 forward-sub + lane-shuffle L broadcast + full `S0^T` staging + overlapped `K_d^T` = `1.95×` faster than prior WY) + parallel `F4` T-tiled `nc_gdp_conv`; FP16 `nc_f16_gemm` for decay/beta/router/indexer; **wave32 zero-barrier sparse DSA** (`nc_dsa_attn_q4`, 8-bit MSB radix `nc_dsa_topk`, `nc_dsa_score_wmma` `5.8×`, `nc_dsa_attn_q4_mqa_wmma` FlashAttention-2 Q4_0 MQA-16, **`nc_dsa_sort_idx` ascending top-K sort** for sequential sparse KV reads); fused `nc_wr_read_dual` + removed `strPre` copy (`-75 MiB` GTT); **register-only `BITS=5/6` unpack** in `glimmer_exl3_gemm256` (drops `s_g6` LDS + `subgroupMemoryBarrierShared`, bit-exact across all 7 bitrates).
  - **Spurious DSA cliff (>2K) removed:** decode `@ 4K` improved from `12.2 → 15.6 tok/s` (`81.1 → 61.5 ms/tok`); `64-tok` prefill final logits match AR decode token-for-token.
  - **`NcArena` slab packing** cut cold load `85.2 s → 36 s` and BO count `~90K → ~330` (`0` `BO_VA` errors).
  - **65K `SQ4` MTP draft shortlist** (`--mtp-vocab 65536`, `decoded` via `decode_exl3_head_shortlist`): cuts draft `lm_head` `604 MB → 102 MiB` (`5.1 ms` draft; `12.3 → 5.1 ms`), `80%` accept on arith prompts.

### 4. NemoChonk 2-Slot Continuous Batching + Round 7 Performance + Chat Thinking Fix
- **2-slot continuous batching (`--num-slots 2`, `2 × 256K`, `--spec-k 0`):** shared weights with per-slot DSA `Q4_0` KV + GDP state, batched cross-slot `T=2` decode (`glimmer_exl3_gemv_b`), and stage-batched DSA across slots in `run_nc_batch_slots` (halves barriers; bit-identical `--check-2slot` KL/argmax). Live service at `2 × 256K` uses `27.14 GiB` GTT (≈24.7 GiB weights, 2.39 GiB KV, ~0.55 GiB aliased prefill arena).
- **Round 7 decode + prefill (`tests/nemochonk_perf_bench.cpp` harness):**
  - **Decode:** merged bit-exact 4-weight quantizer `nc_gdp_quant4`; **16-wave GEMV** `exl3_gemv_w16` and `nc_moe_ind_gemv_w16` (wins on all 2/2.5/3/3.5/4-bit projections and narrow 5/6-bit N≤1536 shapes; e.g. MoE down `37→23 µs` at 2-bit, GDP OGate `57→45 µs` at 5-bit); opt-in split-K (`ENGINE_NC_GDP_SK`, `ENGINE_NC_MOE_SK`, default `1` = off) with `nc_gemv_reduce_h128` / `nc_moe_ind_reduce_h128`; `nc_wr_read_dual` in the MoE decode step.
  - **Prefill:** adaptive lone-prefill chunking in `shifter_serve/multislot.py` (`plan_feed_len`, `--max-prefill-chunk 2048`) lets a lone long prompt feed up to 2048 tokens in one shot instead of `512`-token chunks (`~286 → 420–459 tok/s` live); stage-aliased prefill `arena` (GDP/DSA/FFN share one buffer); single-copy embedding upload + `nc_emb_replicate`; parallel online softmax across all 128 lanes in `nc_dsa_attn_q4_mqa_wmma` with exact-order reduction (bit-identical prefill, 4K `9.47 → 9.34 s` / `438.4 tok/s`).
  - **Results:** single decode `53.3 ms` (`18.0 tok/s`, `moe_lin 5.96→5.25 ms`, `moe_ind 15.68→14.90 ms`), 2-slot `86.2–89.3 ms/step` (`22.4–23.2 agg tok/s`), 4K `438.4 tok/s`, live lone 3901-token prompt `459 tok/s` warm / `420 tok/s` cold.
- **Thinking-off + `[THINK]` parsing fix:** `shifter_serve` maps `reasoning_effort` aliases (`off`/`disabled`/`false`/`0` → `none`; `enable_thinking: false` → `none`) because NemoChonk's template only treats `"none"` as thinking-off, decodes NemoChonk with special tokens preserved, and splits `[THINK]...[/THINK]` into `reasoning_content` vs `content` for both streaming and non-streaming chat. Monitor quick-prompt (`:8082`) sends `reasoning_effort: "none"` for `think: off`.

---

### 5. Round 8 — 780M Hardware-Limit Optimizations (Glimmer & NemoChonk)
- **Two-Stage 2-Bit LM Head Screening (`src/head_proxy.hpp`, `exl3_head_screen_*.comp`):** Chunked load-time 2-bit symmetric proxy + per-32 FP16 scale with exact 128-row EXL3 Stage-2 rescore (`240 MiB` NemoChonk, `400.9 MiB` Glimmer). Cuts `lm_head` traffic `~2.5×` with exact greedy token equivalence (`32/32` NC, `24/24` Glimmer): NemoChonk 1-slot `18.5 → 20.4 tok/s` (`+10.3%`), 2-slot `23.97 → 26.73 agg tok/s` (`74.8 ms/step` w/ fused 4 B host-mapped GPU argmax, `+11.5%`), Glimmer `T=1` `-8.9 ms/tok`.
- **NemoChonk `Q8_0` DSA Indexer + `QSAQUAD` + MQA Decode + `W128_T=2048`:** Quantizing `dsaIdxKCache` FP16 → `Q8_0` saves `480 MiB` GTT across 2 slots (net `-371 MiB` live GTT even with the `240 MiB` head proxy!) and halves 256K indexer bandwidth; `QSAQUAD` 4-lane-per-key scoring cuts warp shuffles `5 → 2`; `ENGINE_NC_MQA_DECODE=1` shares KV loads across 16 Q heads; `W128_T=2048` + `pDsaLn` barrier overlap push prefill to **`491.6 tok/s`** @ 4K and **`479.0 tok/s`** @ 2K (with fused W2 FP16 scatter deleting `moeExpOut` + `nc_moe_scatter_f16`, and 128-bit `V4` loads in `nc_moe_ind_gemv_w16`).
- **Glimmer P0 + RDNA3 `V4` Loads + `DFlash pp16`:** Tree-masked `glimmer_attn_fa.comp` (`T >= 8`) eliminates `32×` `PASTree` KV amplification (`-36.1 ms/rnd` @ 4K, `~185 ms/rnd` @ 32K); `ENGINE_GLIMMER_KV_Q8` / `Q4` quantize the 13 global KV layers (`-0.76 to -1.17 GiB` @ 131K, `64/96` exact prefix) while keeping 39 SWA rings FP16; `exl3_gemv_w16` 128-bit `V4` (`global_load_b128`) for `2–4 bpw` pushes Glimmer `T=1` to **`6.2 tok/s`** (`161.4 ms/tok`); enabling `DFlash pp16` by default saves **`-35.6 ms/rnd`** (`+9.5%`); adaptive `DDTree` (`12` @ `T>0`, `16` @ greedy) + `glimmer_exl3_gemm32_pp` + `MADV_HUGEPAGE` on `embed_tokens`.
- **Prompt-Lookup Cooldown & Vote (`src/prompt_lookup.hpp`):** Per-slot cooldown (`ENGINE_PROMPT_LOOKUP_COOLDOWN=3`) and optional multi-match voting (`ENGINE_PROMPT_LOOKUP_VOTE=1`) wired into both single-slot and 2-slot serving.

### 6. Round 9 — Glimmer DFlash 2-Bit Head Proxy, Fused GU & `CompactSam` Wide Suffix
- **DFlash-2 2-Bit Head Proxy + Stage-2 Exact `Q4` Rescore (`glimmer_dflash_q4_to_q2`, `q2gemm`, `q2_select`, `q4_rescore`):** Halves the drafter `full_head_q4.bin` scan (`643 → 321.5 MiB`, built in `~33 ms`). `glimmer_dflash_q2gemm` (`TN=64, KS=128`, `sOut` aliased onto `sW`) hits `80 VGPRs`, `11,264 B` LDS, **`12 waves/SIMD`**, `0` spills. With Stage-2 exact `Q4` rescore (`delta=10.0, maxBlks=384` default): **4K real code `24.85 tok/s` (`351.3 ms/rnd`) vs `Q4` `24.67 / 24.59 tok/s` (`353.8 / 354.9 ms/rnd`)** and **2K real code `17.30 tok/s` (`346.8 ms/rnd`) vs `Q4` `16.51 tok/s` (`363.3 ms/rnd`)**, both **`96/96` exact match**.
- **Fused `mlp_gate + mlp_up + SwiGLU` (`exl3_gemv_w16_gu`, `glimmer_exl3_gemm16_pp_gu`):** `T=1` fused GU (`64 VGPRs`, `16 waves/SIMD`, default on) keeps `24/24` exact (`5.9 tok/s` @ 4K ctx, `6.2 tok/s` short); `T≤16` `gemm16_pp_gu` (`80 VGPRs`, `12 waves/SIMD`, `96/96` exact on 4K real code) stays opt-in (`ENGINE_GLIMMER_FUSED_GU16=1`) as it was neutral vs unfused (`354.1/353.9` vs `353.8/357.2 ms/rnd`). Target `ENGINE_GLIMMER_PP16` returned to default `0` (`DFlash pp16` stays default on).
- **`CompactSam` Wide Suffix Matcher (`src/prompt_lookup.hpp`) + `max_verify=32` (`gemm32_pp`):** `O(1)`-amortized suffix automaton (`32K` append in `27.6 ms`) supporting `W=24..31` copy bursts while DFlash tree stays capped at `12/16`. On a 1K-code + 18-token copy-burst prompt (`96/96` exact): **`33.52` (DFlash-only) → `47.41` (`max=15`) → `62.02 tok/s` (`max=31`, `100%` acc, `1.85×`)**.

### 7. Glimmer Prefill Optimizations (`66146a7` + `5057da9`)
- **`Qs` LDS + `KV0`/`KV1` Ping-Pong FlashAttention (`glimmer_attn_fa.comp`):** `60,416 B` total LDS cuts `VMEM 165 → 47`, `VGPRs 256 → 144` (`4 → 5 waves/SIMD`, `0` spills). 4K `fa` total: **`1,430.2 → 1,087.7 ms` (`-23.9%`)**.
- **Single-Pass `40 KiB` SwiGLU Quantizer (`glimmer_exl3_quant.comp`):** Caches post-H128 FP16 values in `5120 × uvec2` LDS when `SWIGLU != 0` (`K ≤ 20480`). `swig_q`: **`138.6 → 79.8 ms/1K` (`-42.4%`)**.
- **Fused `postnorm_add + next norm_quant` (`glimmer_post_add_nq.comp`):** Fuses both `pa1+nq2` and `pa2+next_nq4` (`29,184 B` LDS, `128 VGPRs`, `8 waves/SIMD`, `0` spills), removing the intermediate global `x` round-trip and barrier. Interleaved A/B vs `66146a7`: **2K `-150 ms`**, **4K `-328 ms` (`-82 ms/1K`)**.
- **Branchless `gemm256` + Running Pointers (`glimmer_exl3_gemm256.comp`):** Branchless `mtActive == 4u` fast path plus running `xBase`/`wPtr` pointers across K-steps (`-18` insts, `-11` SALU, `Pre-Sched VGPRs 118 → 117`). Interleaved 4K A/B: **`23.113 → 23.009 s` / `23.096 → 22.980 s` (`-110 ms`)**.
- **End-to-End Results (exact greedy `779` 2K, `4202` 4K, `2997` 4K `LazyLLM=1`):**
  - 2K dense: `11.789 s (173.7 tok/s)` → `11.461 s (178.7)` → **`11.303 s (181.2 tok/s)`**
  - 4K dense: `24.076–24.609 s (166.4–170.1 tok/s)` → `23.340 s (175.5)` → **`22.980–23.013 s (178.0–178.2 tok/s)`**
  - 4K `LazyLLM=1`: `9.245 s (443.0 tok/s)` → `8.866 s (462.0)` → **`8.722 s (469.6 tok/s)`**
- **Measured Ceiling & Dropped Experiments:** Raw `gfx1103` `v_wmma_i32_16x16x16_iu8` peak measured **`14.47 TOPS`** regs-only / **`14.15 TOPS`** LDS 1-barrier (vs `9.92 TOPS` in `gemm256`, capped by `8 waves/SIMD` at `57.3 KiB` LDS / `128 VGPRs` and `ds_load_2addr_b64` `lgkmcnt(0)` waits). Tested and dropped: `mul1_hash16` fold (already folded to `0x83dcd12d` by ACO), `KP_U32=16` (`-15.6%` bank conflicts) / `20` (neutral), `GROUP_N=1/2/6/8` (`4` is optimal), `kGlimmerChunkT=2048` (`-25 ms`, neutral), `KS=32` ping-pong (`-2.2%`, 2× barriers), `post_add_nq` FP16 `shH` (neutral), `deq_i8`+`i8gemm256` (`116.5 tok/s`).

---

## Build & Run

Prerequisites: Linux with Mesa RADV (`libvulkan`), `g++` (C++20), `glslc` (`shaderc`), Python 3.10+, and [`uv`](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/nandadytm/shifter-780m.git
cd shifter-780m

make -j$(nproc)    # builds build/engine + SPIR-V shaders
uv sync
```

### Qwen4-35B-A3B EXL3 — 2-Slot `512K` Continuous Batching
```sh
ENGINE_DENSE_SQ=5 ENGINE_KV_Q4=1 RADV_PERFTEST=cswave32 \
  .venv/bin/python serve.py \
  --model /path/to/qwen4-35b-a3b-exl3 \
  --engram /path/to/engram-shard.gguf \
  --engine build/engine \
  --mmproj none \
  --host 0.0.0.0 --port 8081 \
  --capacity 524288 --num-slots 2 \
  --prefill-chunk 512 --spec-k 2 --mtp-vocab 65536
```

### NemoChonk-Nano-95B-A7B EXL3 — 2-Slot `2 × 256K` Continuous Batching
```sh
ENGINE_KV_Q4=1 ENGINE_EXL3_RES=0 ENGINE_HEAD_PROXY=1 ENGINE_NC_MQA_DECODE=1 RADV_PERFTEST=cswave32 \
  .venv/bin/python serve.py \
  --model /opt/models/nemochonk-exl3-2.18bpw \
  --engine build-nc/engine \
  --name nemochonk-nano-95b-a7b \
  --mmproj none --no-tool-grammar \
  --host 0.0.0.0 --port 8084 \
  --capacity 524288 --num-slots 2 \
  --prefill-chunk 512 --max-prefill-chunk 2048 --spec-k 0
```

### Muse-Glimmer 1.5 30B EXL3 — `DFlash-2` + `LazyLLM` + `CompactSam`
```sh
ENGINE_PROMPT_LOOKUP=6 ENGINE_PROMPT_LOOKUP_MIN=4 ENGINE_PROMPT_LOOKUP_COOLDOWN=3 \
ENGINE_GLIMMER_LAZY_PREFILL=1 RADV_PERFTEST=cswave32 \
  .venv/bin/python serve.py \
  --model /path/to/muse-glimmer-1.5-exl3-2.5bpw \
  --draft /path/to/muse-glimmer-1.5-assistant-exl3-3.0bpw \
  --engine build-nc/engine \
  --name muse-glimmer \
  --host 0.0.0.0 --port 8083 \
  --capacity 131072 --spec-k 15
```

### Key Environment Toggles
- `ENGINE_DENSE_SQ=5` — SQ5 quantization for dense trunk projections (faster unified-memory decode)
- `ENGINE_KV_Q4=1` — Q4_0 KV cache (Qwen4 paged pool & NemoChonk DSA KV; default on for NemoChonk)
- `ENGINE_EXL3_RES=0|1` — toggle EXL3 residual activation precision on NemoChonk body (`lm_head` always uses `1`)
- `ENGINE_NC_GDP_SK=1|2|4` / `ENGINE_NC_MOE_SK=1|2|4` — NemoChonk opt-in split-K for GDP / MoE indirect GEMVs (default `1` = off; neutral end-to-end)
- `ENGINE_NC_PF_CHUNK=2048` — engine-internal prefill chunk cap for `--prefill` (default 4096)
- `ENGINE_QWEN4_DFLASH=1` — enable opt-in Qwen4 `DFlash-2` EXL3 drafter
- `ENGINE_DFLASH_FRSPEC=1` / `ENGINE_DFLASH_TREE_N=16` — Glimmer `DFlash-2` shortlist & `PASTree` budget
- `ENGINE_HEAD_PROXY=1` / `ENGINE_GLIMMER_HEAD_PROXY=1` — two-stage 2-bit LM head proxy with exact EXL3 Stage-2 rescore (default on for Glimmer)
- `ENGINE_NC_IDX_Q8=1` / `ENGINE_NC_MQA_DECODE=1` / `ENGINE_NC_W128_T=2048` — NemoChonk `Q8_0` DSA indexer (default on with `KV_Q4`), Shared-KV MQA decode, and `TM=128` MoE prefill threshold
- `ENGINE_GLIMMER_KV_Q8=1` / `ENGINE_GLIMMER_KV_Q4=1` — quantize Glimmer's 13 global KV layers (keeping 39 SWA rings FP16)
- `ENGINE_GLIMMER_TREE_FA=1` / `ENGINE_GLIMMER_PP16=0` — Glimmer tree-masked WMMA FlashAttention (default on) and opt-in target ping-pong `gemm16_pp` (`DFlash pp16` stays default on)
- `ENGINE_DFLASH_Q2HEAD=1` / `ENGINE_DFLASH_Q2_RESCORE=1` / `ENGINE_DFLASH_Q2_MAXBLKS=384` / `ENGINE_DFLASH_Q2_DELTA=10.0` — DFlash-2 `321.5 MiB` 2-bit head proxy with exact Stage-2 `Q4` rescore (default on)
- `ENGINE_GLIMMER_FUSED_GU=1` / `ENGINE_GLIMMER_FUSED_GU16=0` — fused `gate+up+SwiGLU` for `T=1` (default on) and opt-in `T≤16` (`gemm16_pp_gu`)
- `ENGINE_PROMPT_LOOKUP_COOLDOWN=3` / `ENGINE_PROMPT_LOOKUP_VOTE=1` — `CompactSam` prompt-lookup miss cooldown and multi-match voting

---

## Credits & License

Built on [`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m) (pure-Vulkan RDNA3/RDNA2 engine, `SHI4`/`SQ6`/`EXL3` kernels, `serve.py`), Shifter quantization (`yufenghuang`/`hif1000`), and EXL3 trellis quantization (`turboderp-org/exllamav3`).

Apache License 2.0 — see [`LICENSE`](LICENSE). Third-party `third_party/nlohmann/json.hpp` is MIT-licensed.