# NInfer Volta (`sm_70`)

Native C++/CUDA LLM inference for **NVIDIA Tesla V100 32 GB (`sm_70`)**, ported from upstream [NInfer](https://github.com/Neroued/ninfer) (synced through `10fed7e8`, Volta inference commit `b35ad378`, tag `v100-qwen4-20261216-tierb`).

Built to push both **DFlash2 / DSpark speculative decoding (`K=7`) with CUDA graphs** and **long-context prefill** close to the V100's compute and HBM2 ceilings—supporting **Qwen4-35B-A3B (NVFP4 MoE + 1M QSA sparse attention + GDN + Hyper-Connections + NF4 PLE + Vision + 5-layer SWA DFlash2 `K=7`)** at **262K context (~884.7K FP8 KV tokens)**, **Inkling-2-Mini (48-layer looped Block-AttnRes MoE + PE-Lang ViT Vision + DSpark `K=7`)** at **320K (`327,680`) context**, and **Qwen3.5/3.8 27B (GDN + NVFP4)** at **232K context** inside a single 32 GB card with no Python inference runtime.

## Highlights

All headline figures are measured on a single **Tesla V100 PCIe 32 GB** (170 W, **stock 877.5 MHz HBM2**) running **Swift 1.5 Qwen3.8 27B OrcaRouter NVFP4** at **232K max context** (`int8` KV, `bf16` linear state, `8.59 GiB` pinned host cache, `prefill-chunk 2048`, vision + prefix reuse enabled, 2 lanes):

- **1.71× faster `0 → 230K` prefill (up to 1.86× at 200K–230K)**: full `0 → 230K` prefill drops from **11m 42s (`702.4 s`)** to **6m 52s (`411.6 s`)** — **1,023 tok/s** (`0→32K`), **815 tok/s** (`32K→64K`), **501 tok/s** (`125K→150K`), and **379 tok/s** (`200K→230K`).
- **104.8 tok/s single-stream decode at 1K** (**153.4 tok/s** peak request, **34.71 ms/round**, **1.04 s** TTFT; **+19.1%** faster 24K TTFT at `23.34 s` / `1,032 tok/s`).
- **156.7 tok/s aggregate 2-stream decode** (`78.0 + 78.8 tok/s` across 2 concurrent 256-token requests, peak VRAM **31,982 MiB**).
- **232K context fit & cache stability**: ~269.5K device KV tokens + 8.59 GiB pinned host prefix cache; verified across a 61-request 150K eviction stress + 230K warm-resumption run with **0 cache losses**, **11.18 GiB** peak RSS, and **0 KiB** server swap.
- **Lossless accuracy**: `wikipedia_en.txt` (`8K/4K`, `int8` KV, `bf16` linear state) **PPL 5.8397** vs prior `68f0d17c` **5.8393** (`+0.000075` NLL, `1,067.5 tok/s`); `ninfer-ppl-1m-v1 / quick` (`261,167` scored tokens) **PPL 4.2388** (`588.1 tok/s`).
- **No DFlash2 artifact repacking**: standard `pack_volta` v3 `.ninfer` artifacts prepack all DFlash2 Q8/Q4 weights in place on GPU at load time.

## Architecture & Volta Optimization Findings

Upstream NInfer targets Blackwell / Hopper (`sm_100`/`sm_120`) and drops `sm_70`. This port implements native Volta (`mma.sync.aligned.m8n8k4`) tensor-core kernels and runtime scheduling without assuming hardware FP4, FP8, BF16 tensor cores, or TMA. Every active Volta decode and prefill kernel is audited with `cuobjdump` for **`STACK:0 LOCAL:0`**.

### Prefill path (`5ed940b0`)

- **Volta HMMA prefill attention (`volta_prefill::prefill_kernel`, `REG:255 STACK:0`)**:
  - Uses **8 warps** (`128` grouped query rows/CTA, `2×2` warp HMMA tiles), **`Bc=64` overlayed K/V** in `96 KB` shared memory, **register-shuffled `P`** (zero shared-memory `P`), bank-conflict-free XOR swizzles for `Q`/`K`/`V`, `STS.128` `V` staging, double-buffered register prefetch, constant-stride `QK^T` addressing, and an unmasked interior causal fast path.
  - Microbenchmark throughput (stock 877.5 MHz): **147.6 → 59.19 ms/layer** (**55.7 TFLOPS**, **2.50×**) at 64K and **~445 → 181.59 ms/layer** (**54.5 TFLOPS**, **2.45×**) at 192K (`max_abs_diff = 3.05e-5`, ~1 BF16 ULP).
  - *Key Volta findings*: `128 rows/CTA` (`384` CTAs) decisively beats `64 rows/CTA` Q-in-registers (`768` CTAs, `82–99 ms/layer`) because halving CTA count cuts L2 K/V read traffic in half; staging FP16 K/V once via `gather` beats inline paged-INT8 dequantization inside every CTA (`59.9` vs `62.2 ms` at 64K; `181.6` vs `189.2 ms` at 192K).
- **Volta HMMA chunked GDN recurrence & prepare (`recurrence.cu`, `prepare.cu`, `v100/plan.cpp`)**:
  - Replaces software-emulated FP32 contractions with a dedicated **`DV=32` 4-warp `HMMA.884` recurrence kernel** (`30.7 KB` smem, **3 CTAs/SM**, `REG:136–145 STACK:0`, `194 → ~44 ms/chunk`, **~4.5×**) and a **4-warp `HMMA.884` `prepare_kernel`** (`20.5 KB` smem, `REG:70–78 STACK:0`, `47 → 4.8 ms/chunk`, **~9.8×**).
  - *Key precision finding*: quantizing the tiny `16×16` `solve @ R` and `mqk @ Delta` steps to FP16 with a lazy scale skip introduced `+0.000906` NLL drift on `wikipedia_en.txt` (`5.8446` vs `5.8393`). Executing `solve @ R` and `mqk @ Delta` in **exact FP32** (matching Blackwell TF32/FP32) alongside always-on power-of-2 dynamic scaling (`pow2_norm` targeting `[256, 512)`) eliminated **12×** of that drift (`+0.000075` NLL, `5.8397`) while removing barriers and staying at 3 CTAs/SM.
- **Hybrid CUTLASS Volta prefill GEMM & vectorized epilogue (`prepared_cutlass.cuh`)**:
  - Upgrades `VoltaGemm` to `GemmIdentityThreadblockSwizzle<8>` with hybrid **`128×128×32`** (`N >= 12288` or `M < 1024`) / **`128×256×32`** dispatch (`1,160 → 1,118 ms/chunk`, **85.4 TFLOPS** across all 256 prefill GEMMs at `M=2048`, up to `+20–30%` at `M=256–512`).
  - Adds a vectorized `float4`/`bf16x4` **`volta_finish_gemm_vec4`** fast path for SwiGLU and residual-add (`REG:38–55 STACK:0`).

### Decode & runtime path

- **Host-mapped DFlash2 gather weights**: keeps the 1.42 GiB token embedding and DFlash2 selector tables in pinned CUDA host memory so full 232K context + vision + 2 lanes fits inside 32 GB VRAM (`~31.2 GiB` peak).
- **Single-graph CUDA graphs + async GDN fold**: runs DFlash2 proposal and target verification in a single fused CUDA graph (`--cuda-graph`) while overlapping GDN `replay_fold` asynchronously on a side stream via `cudaEventWaitExternal` (`commit` overhead `0.04–0.05 ms/round`).
- **Load-time `VoltaQpn` prepacking & GroupMajor FP16 kernels**: prepacks all DFlash2 Q8/Q4 proposal weights (including `feature_projection` and 32-row-aligned shared `qkv`/`context_kv` slices) into coalesced quadpair-split-N layouts at load time (`draft` `4.42 ms/round` including context-KV append).
- **Fused GroupMajor FP16 target verification**: fuses RMSNorm, sigmoid-mul, SiLU-gated RMSNorm, and GDN norm+control into GroupMajor FP16 activations feeding tuned `volta_gm_qpn` NVFP4/FP8 GEMMs (`720–813 GB/s` sustained, per-shape warp scheduling, `__ldcs` streaming loads, branchless NVFP4 scale rebias).
- **8-lane subwarp GDN decode & BF16 linear state**: parallel `smem` Q/K normalization overlapped behind `__ldcs` state reads (`3` warp shuffles), single-wave `80×128` projected conv, `Tile=4` norm/control, native `sm_70` paged INT8 attention, and `--linear-state-dtype bf16` (FP32 internal recurrence with BF16 state storage, adding ~10.5K GPU KV tokens and halving host-cache state checkpoints).

## Benchmarks

All runs on a single **Tesla V100 PCIe 32 GB** (170 W, **stock 877.5 MHz HBM2**), **Swift 1.5 Qwen3.8 27B OrcaRouter NVFP4**, greedy (`temperature=0`), thinking off, 256 output tokens (decode sweeps), 232K context limit, `int8` KV, `8.59 GiB` host cache, vision, and 2 lanes.

### Long-context prefill scaling & cache stability (`0 → 230K`)

Incremental prefill across a single growing conversation (`prefill-chunk 2048`, DFlash2 `K=7` CUDA graphs, `bf16` linear state), comparing prior `68f0d17c` vs `5ed940b0` at stock 877.5 MHz:

| Context band | Prompt tokens | New tokens | `68f0d17c` | **`5ed940b0`** | Speedup | Marginal prefill | Cumulative `0→N` | Tool-call decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0 → 32K` | 32,326 | 32,234 | 39.4 s | **31.5 s** | **1.25×** | **1,023.0 tok/s** | 0m 32s | 133.7 tok/s |
| `32K → 64K` | 64,378 | 32,028 | 58.9 s | **39.3 s** | **1.50×** | **815.3 tok/s** | 1m 11s | 123.6 tok/s |
| `64K → 100K` | 100,430 | 36,028 | 88.8 s | **53.8 s** | **1.65×** | **670.3 tok/s** | 2m 05s | 114.1 tok/s |
| `100K → 125K` | 125,482 | 25,028 | 76.1 s | **44.5 s** | **1.71×** | **562.0 tok/s** | 2m 49s | 108.2 tok/s |
| `125K → 150K` | 150,534 | 25,028 | 87.7 s | **50.0 s** | **1.75×** | **500.7 tok/s** | 3m 39s | 103.1 tok/s |
| `150K → 175K` | 176,084 | 24,029 | 96.9 s | **54.0 s** | **1.80×** | **445.4 tok/s** | 4m 33s | 98.2 tok/s |
| `175K → 200K` | 201,137 | 25,029 | 112.7 s | **62.3 s** | **1.81×** | **401.8 tok/s** | 5m 35s | 94.3 tok/s |
| `200K → 230K` | 230,053 | 28,892 | 141.8 s | **76.3 s** | **1.86×** | **378.8 tok/s** | **6m 52s** *(was 11m 42s)* | 89.2 tok/s |

- **150K warm-cache & eviction stress (61 requests total)**: 21 warm continuations at ~150K–152K interleaved with 2 forced prefix edits, 2 approval interruptions, and 12 rounds × 2 competing 4.4K requests (~105K competing tokens) completed with **0 cache losses**, **0.99 s** median TTFT (`0.61–0.63 s` clean warm continuation, **1.12 s** worst, **0.23 s** exact repeat), and max **76** recomputed tokens.
- **230K warm resumption & memory**: after two competing 4.4K requests at 230,122 tokens, warm continuation retained `230,046 / 230,122` cached tokens (**1.37 s** TTFT); peak VRAM stayed at **31,982 MiB**, peak server RSS **11.18 GiB**, and **0 KiB** swap.

### Speculative modes at 1K context (18 cold natural-text requests: 6 prompts × 3 repeats)

| Mode | Mean tok/s | Peak req | TTFT (ms) | tok/rnd | ms/rnd | target / draft / commit (ms) | Device KV |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| MTP4 (`--spec mtp -k 4 --cuda-graph`, fp32 state) | **72.47** | — | 1,151.8 | 3.018 | 42.68 | 36.05 / 5.79 / 0.64 | ~259K |
| DFlash2 K=7 (`--cuda-graph`, `--linear-state-dtype fp32`, `68f0d17c`) | **103.96** | 155.99 | 1,098.2 | 3.626 | 34.86 | 30.08 / 4.55 / 0.05 | ~259K |
| DFlash2 K=7 (`--cuda-graph`, `--linear-state-dtype bf16`, `68f0d17c`) | **105.65** | **156.81** | 1,103.1 | 3.666 | 34.70 | 30.09 / 4.42 / 0.04 | ~269.5K |
| **DFlash2 K=7 (`--cuda-graph`, `--linear-state-dtype bf16`, `5ed940b0`)** | **104.84** | **153.37** | **1,042.7** | **3.640** | **34.71** | **30.09 / 4.42 / 0.05** | **~269.5K** |

`K=7` (`width <= 8`) stays within single-tile (`Tiles=1`) Volta HMMA verification and outperforms `K=11` (`100.8 tok/s`, `42.3 ms/rnd`) and `K=15` (`96.0 tok/s`, `38.4 ms/rnd`).

### Context sweep (DFlash2 K=7, `--cuda-graph`, `bf16` linear state, 232K capacity)

| Context | Mean prompt | Mean decode tok/s | TTFT (`68f0d17c` → `5ed940b0`) | Prefill tok/s | ms/rnd | target / draft / commit (ms) |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| Short (6 reqs) | 40 tok | **98.83** | `132.2 →` **127.9 ms** | 313.2 | 33.7 | 29.4 / 4.1 / 0.05 |
| 1K (18 reqs) | 1,044 tok | **104.84** | `1,103.1 →` **1,042.7 ms** | 1,001.2 | 34.71 | 30.09 / 4.42 / 0.05 |
| 6K (6 reqs) | 5,915 tok | **91.01** | `5,805.2 →` **5,316.8 ms** | **1,112.5** | 35.1 | 30.5 / 4.4 / 0.05 |
| 24K (6 reqs) | 24,088 tok | **81.88** | `27,788.9 →` **23,339.9 ms** *(+19.1%)* | **1,032.2** | 37.0 | 32.3 / 4.5 / 0.05 |

- **2-stream concurrency** (`--max-concurrency 2`, 2×256 tokens): **156.67 tok/s** aggregate (`78.03 + 78.82 tok/s`, peak VRAM `31,982 MiB`).

### Qwen4-35B-A3B (NVFP4 MoE + 1M QSA + GDN + HC-Mix + NF4 PLE + Vision + DFlash2 K=7)

Native Volta (`sm_70`) port and `HMMA.884` tensor-core optimization of **Qwen4-35B-A3B** (`Qwen4MoeForCausalLM`: 40 layers, 256 routed NVFP4 experts top-8 + FP8 shared expert, 4-stream Hyper-Connections `hc::mix`, 10 QSA 1M-context sparse-GQA layers `q16/kv2` + 30 GDN `8192`-channel linear-attention layers, 10M-row 10.9 GiB NF4 Per-Layer Embedding table, Vision encoder, MTP, and 5-layer SWA DFlash2 `K=7` with both `full` FP8 and `optimized` Q4 proposal heads). Works directly with the standard upstream `qwen4_35b_a3b.ninfer` artifact (**31.86 GiB**, zero repacking).

**Volta `sm_70` optimizations (`90ecc8db` → `d7c6822c` → `87768df3` → `f48126e0` → `b5b28e71`, all audited `STACK:0 LOCAL:0`):**
- **Load-time in-place `VoltaQpn` FP8/Q8/Q4 prepacking, `volta_direct_qpn` Split-K / 4-warp (`qwen4/load.cpp`, `prepared_qpn.cuh`, `prepared.cu`, `fused.cu`)**: prepacks all eligible FP8 dense linears, `output_head`, and DFlash2 Q8/Q4 weights in place on GPU at load time (bounded 128 MiB scratch, zero artifact repacking) and converts BF16 activations inline in registers (`REG:63–76 STACK:0`) with exact per-token FP32 overflow/underflow fallback — plus **`SplitK=4, Warps=4`** (`256` CTAs across all 80 SMs) on `N <= 2048, K >= 4096` out projections and **`Warps=4`** single-wave scheduling on `N >= 4096` QSA QKV (`54.1 → 47.6 µs`).
- **Native Volta QPN `HMMA.884` FP8 proposal head (`linear/topk/fp8/v100/small.cu`)**: processes 128 rows/CTA (4×32 QPN tiles, `kBlk=4` prefetch, bitonic Top-16 merge, `REG:64 STACK:0`), streaming the prepacked 509 MB FP8 head at **~900 GB/s** (`6.85 ms → 1.65 ms → 567 µs/call`, **12.1×** total speedup over baseline).
- **Native Volta `HMMA.884` QSA `sparse_gqa` + `BlockUnion` (`v100/volta_hmma_q16.cu`, `v100/plan.cpp`)**: replaces scalar-emulated FP16 MMA with hardware `HMMA.884` (`REG:144–147 STACK:0`), branchless 6-instruction FP8 E4M3 + UE8M0 dequantization, transposed `V_t[256][N+8]` (`LDS.128`, zero bank conflicts), and 8-query KV-sharing `BlockUnion` — cutting 8K prefill QSA **17.5×** (`3,525 → 201 ms`) and cutting decode QSA **~2.8×** (`149 → 43 µs/call`).
- **Native Volta `HMMA.884` causal drafter SWA (`softmax_attention/sliding_window/volta.cuh`)**: replaces the scalar FP32 drafter sliding-window attention (`q16/kv2`, window `2048`) with hardware `HMMA.884` context tiles (`REG:122 STACK:0`, 96 KiB SMEM carveout = 2 CTAs/SM) and an exact FP32 causal query tile — **`16.1 µs/call`** at short context and **`25.3 µs/call`** at full 2K window (**~10×** faster, saving ~`1.05 ms/round` on 3K+ prompts).
- **Fused GDN `input_proj + conv1d/SiLU/split + control` (`gdn/input_conv/v100/qpn_conv_control.cu`, `gdn/control/bf16/n64_k2048.cu`)**: single 4-warp launch (`400` CTAs = exact `5.0` CTAs/SM, `REG:62–90 STACK:0`) fusing `VoltaQpn` FP8 projection, conv1d/SiLU/split, `z`, and 64-row BF16 `gdn_control` at **`42.6 µs/call`** (`591 GB/s`, eliminating 60 launches/pass), plus coalesced `tiled_gemv_kernel` for standalone `1 <= T <= 32` control projections.
- **Fused Hyper-Connections `hc::mix` FP8 (`gated_residual/mix/fp8/v100/h2048.cu`)**: 2-kernel fused GEMV for `m <= 2` (`combine_norm + down + inject` → `reduce + up`) and 3-kernel fused `HMMA.884` pipeline for `3 <= m <= 16` (`hc_combine_norm_inject_fp16` in-place + atomic `down_sum` → pure FP16 `hc_down_hmma_small` `7.8 µs` → zero-barrier half-warp `hc_up_hmma_fused` `13.8 µs` hidden under HBM2 prefetch, eliminating all 80 `hc_down_reduce` launches/pass), plus `SplitK=4` `hc_down_prefill`.
- **Fused Non-Persistent 8-CTA/SM NVFP4 `h2048_i512_e256_k8` MoE (`nvfp4/v100/h2048_i512_e256_k8.cu`, `routing/route.cu`, `87768df3`)**: fuses router + shared `gate_up` + `prepare_bf16_to_fp16` (`16.2 µs`) and shared `down` + zero `routed_sum`/`prod_max` + register-bitonic `select_experts<FixedIndices=true>` + `group_small` (`12.9 µs`, **0 `cudaMemsetAsync`** in decode); runs non-persistent 1-tile-per-CTA `grouped_gate_up_decode_v100` (`8,808 B` SMEM) and 64-row `grouped_down_decode_v100` (`9,320 B` SMEM) at **`REG:64 STACK:0 LOCAL:0`** and `__launch_bounds__(128, 8)` (**8 CTAs/SM**, default L1/SMEM carveout with `__noinline__` fallback helpers and overlapped `load_w(0)`), cutting cold-cache `complete ind M=8` by **-11.7%** (`314.4 → 277.5 µs`, `385.0 GB/s`), `complete corr M=8` by **-7.0%** (`248.8 → 231.4 µs`), `routed ind M=8..64` by **-4.3% to -7.4%** (up to **`512.6 GB/s`** at `M=32`), and Qwen4 DFlash2 decode by **`-0.28 ms/round`** (`16.39 → 16.11 ms/rnd`); plus 96 KiB SMEM dual-tile prefill (`BN=32` / `BN=64`).
- **Context-lookup n-gram drafting (`--lookup-ngram` / `--lookup-draft-tokens`, `f48126e0`)**: zero-overhead trailing n-gram continuation matcher across prompt + output (`context_lookup.h`) supporting both **standalone** (`--spec none --lookup-ngram N`, zero drafter weights, `+600 MiB` extra KV VRAM) and **hybrid** (`--spec dflash2/mtp --lookup-ngram N`) modes, with full CUDA-graph replay, immediate Host/Disk PLE handoff (`PleDriver::require_lookup`), and exact lossless target verification (`Vocabulary::accept`).
- **ZFS ARC-aware & cgroup-aware Host RAM PLE (`core/device_memory.cpp`)**: includes reclaimable Linux OpenZFS ARC (`size - c_min`) alongside `/proc/meminfo` `MemAvailable` and caps host availability against finite cgroup v1/v2 memory limits (`memory.max` / `memory.limit_in_bytes`), letting `ple_placement = "auto"` keep the 10.7 GiB NF4 PLE table in Host RAM on 32 GiB ZFS hosts (eliminating `~875 ms` of Disk PLE stalls in 8K prefill: **`2.82k → 4.31k tok/s`** wall).
- **Optional external host-resident BF16 Engram table (`--ngram-table` / `model.ngram_table`)**: loads standalone NInfer v3 full-precision BF16 PLE tables (such as [WaveCut's `Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer`](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3), `38.15 GiB` in host RAM vs `10.73 GiB` embedded NF4; `0 B` extra VRAM, zero main-artifact repacking, zero CUDA kernel changes) via bit-exact BF16 host row copies and NUMA/cgroup-aware host budget checks. Embedded NF4 remains the default when `--ngram-table` is omitted. *(Adapted from [WaveCut/ninfer-all](https://github.com/iamwavecut/ninfer-all) and PR #1 by `@mylordmonkeyman`.)*
- **Lossless Volta SMEM swizzles, PLE 3-chain conv, & Qwen4 async GDN fold (`b5b28e71`, GPT-6.3 Astra 0 P0 / 0 P1 verified)**:
  - *NVFP4 MoE & HC-Mix FP8*: bijective `w_s`/`u_s`/`partial` SMEM bank-conflict swizzles preserving decode `REG:64/63 STACK:0 LOCAL:0` (`-191 µs/rnd` MoE, `-64 µs/rnd` HC-Mix), `!s_fb` and retained-`u_bf` fallback correctness fixes, 1-CTA/token `prepare_bf16_to_fp16`, unioned `SmallM` SMEM (`11,912 → 8,560 B`), early `w_inj` prefetch before RMS barrier, batched fused HC HMMA through `M=32`, and `T=1` vs `T=2` GEMV specialization.
  - *QPN / Q8 / TopK / QSA / PLE*: single-CTA `tok_max` tracking in `volta_direct_qpn_splitk` (`-105 µs/rnd`, **-10.9%**), warp-local split-K reduce, exact `__byte_perm` Q8 unpack (`-31 µs/rnd`, **-6.7%**), 5-stage bitonic Top-16 merge, odd-partition QSA indexer & ragged-prefix grid fixes, `Warp1`/`Warp2` QSA merge scaling, and 3-chain dilation-3 PLE `gate_conv_record_v100_kernel` (`32,916 → 8,340 B` SMEM, avoiding the >32 KiB carveout switch; `63.4 → 28.3 µs`, **-55.4%**).
  - *Qwen4 async GDN fold (`qwen4/program/`)*: forks `linear_fold_kernel` (`~145 µs`) onto a dedicated non-blocking `gdn_fold_stream_` *after* commit work completes, using dedicated host/device metadata and `cudaEventWaitExternal` target graph joins so `linear_fold_kernel` fills the idle host gap + overlaps DFlash2 proposal (completing `1.55 ms` before next Layer 0).

- **Tier B Prefill, Short-Prompt Polish, RHT+INT4 KV Cache & GPT-6.3 Astra Hardening (`89a67856` → `45d86e1b` → `b1b6dfae` → `772b3b9d` → `0b32eae2` → `6d36589f` → `a3ce51ab` → `e04816af` → `17e7db34` → `0a076b18` → `b35ad378`, tag `v100-qwen4-20261216-tierb`)**:
  - *B1 NVFP4 MoE Prefill (`45d86e1b`, `0a076b18`, `b35ad378`)*: fuses prefill FP16 product emission directly into `grouped_gate_up_prefill_bn{32,64}_v100` (dropping the intermediate `product_fp32` buffer), overlaps the shared expert via a dedicated side stream, adds 4-bit exact FP64 range guards (`grouped_down_fallback_v100`), and compacts `vector_down_t1` to **`REG:64 STACK:0`** (4 CTAs/SM).
  - *B2 QSA Indexer (`b1b6dfae`)*: `Q64` 512-thread scorer with lazy Hölder stats and quad-coalesced SMEM epilogue (`STACK:0 LOCAL:0`).
  - *B3 GDN `BT=64` Role-Split Recurrence (`772b3b9d`, `0a076b18`, `b35ad378`)*: lossless 8-warp (4+4 role-split) `BT=64` `HMMA.884` recurrence + deduplicated Q/K `prepare64_kernel` (all 12 instantiations **`STACK:0 LOCAL:0`**, `443/443` unit tests, zero fast-path writes to `ControlFallback64`, `1,452 µs` at `T=4096` H=16/32) with exact FP64 cold/sequential fallbacks.
  - *B4 `prefill_chunk = 8192` & Workspace Slimming (`0b32eae2`)*: raises MoE `kSliceTokens = 8192` and slims transient workspaces (`950.4 MiB` total device workspace) so `--prefill-chunk 8192` fits with **zero KV capacity regression** (`786,432` FP8 KV tokens on Unbound, `858,521` on DFlash2, `>= 534 MiB` free VRAM).
  - *P3.1 Short-Prompt Polish (`6d36589f`)*: eliminates short-prompt HC fallback stalls and raises the router cuBLAS crossover threshold (`p45` 105-tok TTFT `83.0 → 76.8 ms`, **-7.5%**; `p512` `3,279 → 3,565 tok/s`, **+8.7%**).
  - *P3.2 INT8 Attention & Opt-In RHT+INT4 G32 KV Cache (`a3ce51ab`, `e04816af`)*: zero-conflict SMEM swizzle + `8*sms` `W=1` split-K for INT8 dense attention, plus hardened register-only Randomized Hadamard Transform (RHT) + symmetric group-32 INT4 KV cache (`--kv-dtype int4`, opt-in) across both dense and QSA attention — expanding Qwen4 Unbound KV capacity by **+68.9%** (`786,432 → 1,328,196` tokens) with lossless Wikipedia PPL (**`6.4813`** vs **`6.4835`** FP8).
  - *P3.3 GPT-6.3 Astra 8-Round Code Review (`17e7db34`, `0a076b18`, `b35ad378`)*: both Part A (MoE / GDN / QSA / HC / workspace) and Part B (INT8 / RHT+INT4 KV) independently signed off, with `cuobjdump` **`STACK:0 LOCAL:0`** verified across all custom `sm_70` kernels.

*End-to-end Tier B + P3 gain on Qwen4-35B-A3B-Unbound (`1053 MHz`, Host RAM PLE, `ninfer-serve` warmed A/B `89a67856` `chunk=4096` → `b35ad378` `chunk=8192`, MTP `K=3` `optimized`): `p4k` **`5,130 → 5,465 tok/s` (+6.5%)**, `p16k` **`5,065 → 5,346 tok/s` (`5,394` plain, +5.5–6.5%)**, `p32k` **`4,969 → 5,241 tok/s` (+5.5%)**, `p60k` **`4,790 → 5,098 tok/s` (+6.4%)**, `p45` **`83.0 → 76.8 ms` (-7.5%)**, `code_256` **`230.6 → 239.6 tok/s` (`14.84 ms/rd`)**, `prose_256` **`149.9 → 167.5 tok/s` (`14.69 ms/rd`, +11.7%)**, `ctx16k_128` **`129.6 → 138.1 tok/s` (`16.22 ms/rd`)**, and opt-in `--kv-dtype int4` **`1,328,196` KV tokens (+68.9%)** at `229.7 tok/s` code / `5,494 tok/s` `p4k`.*

*Key Volta `sm_70` microarchitecture findings (`nsys`-verified):*
- *Unified 128 KiB L1/SMEM trade-off & default carveout in NVFP4 MoE*: double-buffering `smem.w_s[2]` (`18.4 KiB` SMEM, requiring `96 KiB` SMEM / `32 KiB` L1 carveout) regressed `grouped_gate_up` + `grouped_down` by `+121 µs/round` compared to single-buffered `8.8–9.3 KiB` SMEM. Switching both decode kernels to non-persistent 1-tile-per-CTA at `REG:64`, `__launch_bounds__(128, 8)` (**8 CTAs/SM**) with **default L1/SMEM carveout** (avoiding `cudaSharedmemCarveoutMaxShared` carveout transitions between MoE and surrounding 32 KiB layers) cut cold-cache `complete ind M=8` by a further **-11.7%** (`314.4 → 277.5 µs`, `385.0 GB/s`) and end-to-end Qwen4 decode by `-0.28 ms/round` (`16.39 → 16.11 ms/rnd`).
- *SIMT vs `HMMA.884` crossover in Hyper-Connections*: fused 2-kernel SIMT GEMV is optimal for `m <= 2` (`+27.5%` at `T=1`), while at `3 <= m <= 16` redundant SIMT `combine_norm` regressed HC to `51.0 µs/call` vs `28.9 µs/call` with in-place `hc_combine_norm_inject_fp16` + pure FP16 `HMMA.884` `down` (`7.8 µs`) + zero-barrier half-warp `hc_up_hmma_fused` (`13.8 µs`, hidden under HBM2 prefetch).
- *Single-wave CTA geometry on 80 SMs*: switching 8-warp 2-wave kernels to 4-warp single-wave grids (`400 = 80×5` CTAs on GDN `qpn_conv_control`, `308` CTAs in 1 wave on QSA QKV, and `64×4 = 256` Split-K CTAs on `N=2048, K=4096` dense out projections) eliminated tail waves and boosted both `T=1` (`+3.8%`) and non-graph `m=8` decode throughput (`+11.9%`).

**Measured live serving performance on Tesla V100 PCIe 32 GB** (`ninfer-serve`, `qwen4_35b_a3b.ninfer`, Vision + adaptive DFlash2 `K=7` `full`, `fp8` KV, `fp32` linear state, `max_context = 262,144`, `C=4`, `9.36 GiB` device KV ≈ **`884.7K` KV tokens / `~3.4 × 262K`**, greedy `temperature=0`; stock `877.5 MHz` measured on `90ecc8db` Disk PLE, `1053 MHz` updated on **`0fcf6714` Host RAM PLE + `host_capacity = 0B`**):

| Workload / Context (`ninfer-serve`, DFlash2 `K=7` `full`) | Stock **877.5 MHz** (`90ecc8db`, Disk PLE) | Overclocked **1053 MHz** (**`0fcf6714`**, Host PLE) | Notes |
| --- | ---: | ---: | --- |
| Short Prose (`58` tok, 256 gen) | **92.7 tok/s** (`84 ms` TTFT) | **125.1 tok/s** (`83 ms` TTFT) | `+27.5%` vs `90ecc8db` @ 1053 MHz |
| Reasoning / Thinking (`116` tok, 512 gen) | **177.3 tok/s** (`134 ms` TTFT) | **216.9 tok/s** (`108 ms` TTFT) | `2.46 s` total for 512 tok |
| Code Copy-Edit (`180` tok, 180 gen) | **236.2 tok/s** (`152 ms` TTFT) | **299.7 tok/s** (`135 ms` TTFT) | `0.73 s` total (**~300 tok/s** live HTTP) |
| Cold `1.9K × 3` Prefill / Decode (`1,870–1,945` tok) | **3,981** / **147.0 tok/s** | **4,305** / **201.7 tok/s** | `452 ms` mean TTFT (`+30.1%` decode) |
| Cold `15K` Prefill / Decode (`14.5K–15.1K` tok) | **3,897** / **185.3 tok/s** | **4,110** / **210.0 tok/s** | `3.66 s` TTFT |
| Cold `30K` Prefill / Decode (`29.2K–30.3K` tok) | **3,697** / **134.2 tok/s** | **3,892** / **147.1 tok/s** | `7.78 s` TTFT |
| Cold `60K` Prefill / Decode (`58.5K–60.5K` tok) | **3,455** / **121.8 tok/s** | **3,624** / **135.8 tok/s** | `16.68 s` TTFT |
| **Cold `121K` Prefill / Decode (`117K–120.8K` tok)** | **3,164** / **103.8 tok/s** | **3,303** / **152.8 tok/s** | **`152.8 tok/s` decode at 121K**, `36.6 s` TTFT |
| Vision 256×256 PNG + DFlash2 `K=7` | **120.9 tok/s** (`425 ms` TTFT) | **153.5 tok/s** (`372 ms` TTFT) | 4/4 quadrants exact |
| 2-Stream Concurrent (`C=2`) | **142.6 tok/s** wall (`107 + 74`) | **200.5 tok/s** wall (`127 + 106`) | `+18.2%` vs `90ecc8db` @ 1053 MHz |
| **4-Stream Concurrent (`C=4`)** | **155.0 tok/s** wall (`39–45` × 4) | **227.0 tok/s** wall (`61–65` × 4) | **`+36.7%` vs `90ecc8db` @ 1053 MHz** |

**CLI Mode Comparison (`apps/ninfer`, FP8 KV, FP32 linear state, Host RAM PLE, CUDA graphs, greedy `temperature=0`, 256 max tokens, `1053 MHz` HBM2 — A/B `0fcf6714` vs `d7c6822c`):**

| Mode | Prompt | `0fcf6714` | **`d7c6822c`** | Step Latency (`ms/step`) | Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| Ordinary `T=1` (`--spec none`) | Prose (`70` tok) | `92.0 tok/s` | **`117.3 tok/s`** | `10.87 →` **`8.53 ms`** | **+27.5%** |
| Ordinary `T=1` (after 8K prefill) | 8K (`8,407` tok) | `85.9 tok/s` | **`105.4 tok/s`** | `11.64 →` **`9.49 ms`** | **+22.7%** |
| DFlash2 `K=7` `full` (FP8 head) | Prose (`70` tok) | `163.8 tok/s` | **`222.9 tok/s`** | `19.54 →` **`15.73 ms`** | **+24.2% step** (`AL 3.49`) |
| DFlash2 `K=7` `full` (FP8 head) | Reasoning (`67` tok) | `212.5 tok/s` | **`293.1 tok/s`** *(333.7 in `56f7ba5c`)* | `19.12 →` **`15.60 ms`** | **+22.6% step** (`AL 4.55`) |
| DFlash2 `K=7` `full` (FP8 head) | Code Edit (`194` tok) | `346.8 tok/s` | **`421.7–436.1 tok/s`** | `19.95 →` **`16.31 ms`** | **+22.3% step** (`AL 7.08`) |
| DFlash2 `K=7` `optimized` (Q4 head) | Code Edit (`194` tok) | `350.2 tok/s` | **`429.9 tok/s`** | `19.76 →` **`16.09 ms`** | **+22.8%** (exact `AL 6.89`) |
| DFlash2 `K=7` `full` (Full 2K SWA) | 3K (`3,137` tok) | `171.0 tok/s` | **`222.5 tok/s`** | `21.70 →` **`17.43 ms`** | **+24.5% step** (`AL 3.86`) |
| 8K Prefill (`prefill-chunk 4096`) | 8K (`8,407` tok) | `4.30k tok/s` | **`4.31k tok/s`** | — | **+0.2%** |
| Decode-path PPL (`context=8`, `m=8`) | 593 scored tok | `5.177 NLL` (`302.6 tok/s`) | **`5.188 NLL` (`386.3 tok/s`)** | lossless | **+27.7% score rate** |

**Context-Lookup N-Gram Drafting (`f48126e0`, `ninfer-serve`, Qwen4-35B-A3B, Host RAM PLE `10.7 GiB`, CUDA graphs, FP8 KV, FP32 linear state, greedy `temperature=0`, 256 gen tokens, `1053 MHz` HBM2 — 100% exact-match output across all 5 modes):**

| Serving Mode | Verbatim JSON | C++ Code Refactor | Open Prose | GPU Weights | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| `--spec none` (`T=1` baseline) | `116.7 tok/s` (`8.57 ms/st`) | `116.8 tok/s` (`8.56 ms/st`) | `117.8 tok/s` (`8.49 ms/st`) | `19.6 GiB` | Ordinary single-token decode |
| `--spec none --lookup-ngram 5` (`K=7`) | **`437.8 tok/s`** (**3.75×**, `AL 7.26`) | **`325.6 tok/s`** (**2.79×**, `AL 6.73`) | **`117.7 tok/s`** (`0.0%` reg) | `19.6 GiB` | Zero drafter weights (`+600 MiB` KV); `397.9 tok/s` at `T=0.7` |
| `--spec none --lookup-ngram 5 --lookup-draft-tokens 15` | **`497.7 tok/s`** (**4.26×**, `AL 13.00`) | **`330.8 tok/s`** (**2.83×**, `AL 10.62`) | **`117.4 tok/s`** (`-0.3%`) | `19.6 GiB` | **~500 tok/s** with zero neural drafter |
| `--spec dflash2 -k 7 --proposal-head full` | **`466.4 tok/s`** (`16.57 ms/rnd`, `AL 7.73`) | **`454.8 tok/s`** (`16.49 ms/rnd`, `AL 7.70`) | **`210.0 tok/s`** (`15.18 ms/rnd`, `AL 3.19`) | `20.2 GiB` | Best general-purpose default |
| `--spec dflash2 -k 7 --proposal-head full --lookup-ngram 5` | **`491.8 tok/s`** (**+5.4%**, `15.25 ms/rnd`) | `416.0 tok/s` (`15.32 ms/rnd`, `AL 6.51`) | `203.8 tok/s` (`14.89 ms/rnd`, `AL 3.06`) | `20.2 GiB` | Skips neural drafter on hits (`-1.3 ms/rnd`); `474.7 tok/s` at `T=0.7` |

*Empirical trade-off*: standalone `--spec none --lookup-ngram 5 [--lookup-draft-tokens 15]` delivers a **2.8–4.3×** speedup on copy/edit/tool-echo workloads with **zero prose regression** and **zero neural drafter VRAM**. When DFlash2 is already enabled, pure DFlash2 remains the best general-purpose default because its neural context awareness predicts semantic edits (`buf → ring_buffer`, `AL 7.70`) better than blind n-gram copying (`AL 6.51`), while hybrid `--spec dflash2 --lookup-ngram 5` shines on pure verbatim copy/JSON echo (**491.8 tok/s**, `-1.3 ms/rnd`).

**Astra 6.3 Lossless Kernel & Async GDN Fold A/B (`f48126e0` → `b5b28e71`, `swift_qwen4_35b_a3b.ninfer`, Host RAM PLE, CUDA graphs, FP8 KV, FP32 linear state, greedy `temperature=0`, `1053 MHz` HBM2):**

| Benchmark / Metric | Baseline (`f48126e0`) | **Optimized (`b5b28e71`)** | Delta |
| --- | ---: | ---: | ---: |
| Clean DFlash2 `K=7` `full` (`ms/rnd`, interleaved) | `15.46–15.56 ms/rnd` | **`14.99–15.15 ms/rnd`** | **`-405 to -477 µs/rnd` (+2.7–3.2%)** |
| Identical-round DFlash2 `K=7` (`81 rds`, `AL 3.15`) | `204.4 tok/s` | **`210.9 tok/s`** | **+3.18%** |
| `nsys` steady-state median wall / kernel sum | `16,733 / 15,673 µs` | **`15,407 / 14,918 µs`** | **`-1,326 / -755 µs/rnd`** |
| Ordinary `T=1` (`--spec none`, CUDA graph) | `117.4–118.5 tok/s` | **`119.4 tok/s`** | **+0.8–1.7%** |
| 3.6K Prefill (`3,598` tok, `prefill-chunk 4096`) | `886 ms` (`4.06k tok/s`) | **`857 ms` (`4.20k tok/s`)** | **+3.4%** |
| `wikipedia_en.txt` `8K/4K` PPL (2-run avg) | `1.83534 NLL` (`6.2672 PPL`) | **`1.83549 NLL` (`6.2682 PPL`)** | Lossless (`+0.00015 NLL`); **+2.2–5.3% score rate** (`3,120 → 3,188 tok/s` warm) |
| Live `ninfer-serve` (`C=4`, `262K` / `~891.3K` KV, adaptive `K=7`) | — | **`185.1 tok/s`** (`53.1 ms` TTFT) | **`13.72 ms/rnd`** across 63 rounds |

**Tier B + P3 Warmed A/B (`89a67856` `chunk=4096` → `b35ad378` `chunk=8192`, `ninfer-serve`, Host RAM PLE, CUDA graphs, `1053 MHz` HBM2, greedy `temperature=0`, `C=4`, `262K` max context, Vision `1 GiB`):**

| Configuration (`b35ad378`, `chunk=8192` vs `89a67856`, `chunk=4096`) | KV Tokens | Free VRAM | `p45` (105t) | `p512` | `p4k` | `p16k` | `p32k` | `p60k` | Code Decode (`ms/rd`) | Prose Decode (`ms/rd`) | 16K Decode (`ms/rd`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline `89a67856` Unbound MTP `K=3` (`fp8`, `chunk=4096`) | `786,432` | `554 MiB` | `83.0 ms` | `3,279` | `5,130` | `5,065` | `4,969` | `4,790` | `230.6` (`15.00`) | `149.9` (`14.98`) | `129.6` (`16.47`) |
| **`b35ad378` Unbound MTP `K=3` (`fp8`, `chunk=8192`)** | **`786,432`** | **`534 MiB`** | **`76.8 ms`** | **`3,565`** | **`5,465`** | **`5,346`** | **`5,241`** | **`5,098`** | **`239.6` (`14.84`)** | **`167.5` (`14.69`)** | **`138.1` (`16.22`)** |
| **`b35ad378` Qwen4 DFlash2 `K=7` (`fp8`, `chunk=8192`)** | **`858,521`** | **`548 MiB`** | **`77.1 ms`** | **`3,511`** | **`5,444`** | **`5,332`** | **`5,241`** | **`5,078`** | **`223.2` (`16.38`)** | **`135.0` (`16.35`)** | **`103.9` (`18.18`)** |
| **`b35ad378` Unbound Plain `T=1` (`fp8`, `chunk=8192`)** | **`951,696`** | **`544 MiB`** | **`77.3 ms`** | **`3,567`** | **`5,456`** | **`5,394`** | **`5,266`** | — | **`115.1` (`8.72`)** | **`115.7` (`8.68`)** | **`107.5` (`9.46`)** |
| **`b35ad378` Unbound MTP `K=3` (`int4` KV, `chunk=8192`)** | **`1,328,196`** | **`534 MiB`** | **`77.3 ms`** | **`3,508`** | **`5,494`** | **`5,223`** | **`4,949`** | — | **`229.7` (`15.06`)** | **`158.9` (`14.92`)** | **`131.0` (`16.30`)** |

- **Perplexity (`ninfer-perplexity`, `wikipedia_en.txt` `2,835` scored tokens, `prefill-chunk 8192`, `linear-state-dtype fp32`, Host RAM PLE)**:
  - `qwen4_35b_a3b_unbound.ninfer` (`b35ad378`): FP8 KV **PPL `6.4835`** (`KV ~430,080`, lossless vs `89a67856` `6.48`); opt-in RHT+INT4 KV **PPL `6.4813`** (`KV ~520,192`, **`4,004 tok/s`**).
  - `qwen4_35b_a3b.ninfer` (`b35ad378`): FP8 KV **PPL `6.3308`** (`KV ~430,080`, **`3,155 tok/s`**, lossless vs `6.35`); prior `ninfer-ppl-1m-v1 / quick` (`261,161` scored tokens): **PPL `4.6149`**.
  - `swift_qwen4_35b_a3b.ninfer` (`b5b28e71`): FP8 KV **PPL `6.2682`** (`1.83549` NLL).

See [examples/configs/v100-qwen4-35b-a3b.toml](examples/configs/v100-qwen4-35b-a3b.toml) for the full 4-lane serving config. Setting `host_capacity = "0B"` avoids pinning an unused ~8.6 GiB host spillover cache when the `9.36 GiB` GPU KV pool already holds **~884.7K FP8 tokens (`~3.4 × 262K`)**, leaving maximum RAM headroom for the 10.7 GiB Host RAM PLE table.

### Inkling-2-Mini (48-layer looped MoE + PE-Lang Vision + DSpark K=7)

Native Volta (`sm_70`) port and `HMMA.884` tensor-core optimization of **Inkling-2-Mini** (`Inkling2ForCausalLM`, `NVFP4_MUL` layers 0–19 + `MXFP8` layers 20–23, 128 routed experts top-8, BF16 dense/Vision/DSpark projections, relative-position SWA + FP8 global attention, 23-layer PE-Lang ViT Vision, and 3-layer DSpark `K=7` + Markov RNN speculative decoder). Works directly with the upstream `inkling2_mini.ninfer` artifact (**18.89 GiB**, no repacking).

**Volta `sm_70` optimizations (`fc1e7eb6`):**
- **Softcap MoE (`NVFP4_MUL` + `MXFP8`, `h=2304, i=1152, e=128, k=8`)**:
  - Decode (`T <= 128`, `columns=8`): 100%-coalesced 128B `__ldcs` 8-thread/pair `gate_up` and 64B 4-thread/row `down` fast paths (`count <= 2`) plus warp-interleaved `K=128` L2-aligned Volta `HMMA.884` (`count >= 3`) — cutting NVFP4 `gate_up` `247 → 230 µs`, NVFP4 `down` `152.5 → 123.5 µs` (`-19%`), and MXFP8 `gate_up` `401 → 310 µs` (`-23%`).
  - Prefill (`T > 128`, `columns=64`, `kV100SliceTokens=2048`): 2D SMEM-staged `BM=128, BN=64` Volta `HMMA.884` (`BK=64` NVFP4 / `BK=32` MXFP8) with `__ldg` L2 weight reuse and exact FP32 dynamic-range fallback — cutting 13K NVFP4 MoE prefill **2.14×** (`4,384 → 2,051 ms`) and MXFP8 prefill **1.70×** (`490 → 288 ms`).
- **Native Volta `HMMA.884` `loop_message` (`loop_message/v100/normalize.cu`)**: fuses `inv_rms`, `down_hmma` (`decode`/`prefill`), deterministic split reduction (`v100_reduce_latent_kernel<36|18>`, eliminating 72×/36× redundant reductions), and `up_blend` (`REG:19–116 STACK:0`) — **2.87×** faster prefill (`863 → 301 ms`) and **~3×** faster decode (`down` `23.7 → 6.2 µs`, `up_blend` `20.0 → 8.1 µs`).
- **Native Volta `markov::logits` (`logits_add_softcap.cu`)**: coalesced 128B `__ldcs` GEMV (`batch=1`, `REG:48–56 STACK:0`, **804 GB/s** sustained HBM2) and Volta `HMMA.884` (`batch>=2`, `REG:86–99 STACK:0`) — **-40.2%** (`213 → 127 µs`, cutting DSpark `K=7` draft latency `3.71 → 3.18 ms/rnd`).
- **Zero-workspace BF16 Volta `HMMA.884` (`bf16_a16_volta_hmma.cuh`)**: covers all 18 Inkling-2-Mini / DSpark / Vision BF16 shapes across `linear`, `linear_split`, `linear_pair`, `linear_bias`, `linear_swiglu`, and `topk_sigmoid_route`, with `Warps=16` (`N<=2560`), `Warps=8` (`N<=5120`), and `Warps=4` (`N>5120`, `lm_head` **796 GB/s** HBM2) split-K `__ldcs` QPN decode, fused `grid.z=2` `bf16_volta_qpn_pair_kernel` (**2.18×** on K/V pairs), and single-buffered 15 KB `__ldg` 2D `HMMA.884` prefill GEMM.
- **12-warp `96×64` Volta Relative Attention (`v100/hmma_tiled.cuh`) + DSpark `group3` (`group3_volta.cuh`)**: doubles SM occupancy (`12 warps/SM`, `REG:165–168 STACK:0 LOCAL:0`) with register-prefetched XOR-swizzled K/V, register-shuffled `P` (zero `p_s` SMEM), and dedicated `bias_s` in 73 KB dynamic SMEM (**1.48×** faster on both FP8 Full and BF16 SWA prefill, `1,091 → 736 ms` at 13K), plus empty-split fast-exit on idle decode splits.

**Measured serving performance on Tesla V100 PCIe 32 GB** (`inkling2_mini.ninfer`, `fp8` global KV, `bf16` SWA KV, CUDA graphs, adaptive DSpark `K=7`, 4 lanes, greedy `temperature=0`, **stock 877.5 MHz HBM2**, `31,842 MiB` peak VRAM):

| Workload / Mode | Prior (`9d12ed6f`) | **Optimized (`fc1e7eb6`)** | Gain / Notes |
| --- | ---: | ---: | --- |
| Short Prose (`53` tok, ~235 gen) | 64.72 tok/s | **73.36 tok/s** | **+13.4%**, `TTFT 132.7 → 120.1 ms` |
| Code Copy-Edit (`217` tok, ~200 gen) | 142.92 tok/s | **151.03 tok/s** | **+5.7%**, `37.8 → 32.9 ms/rnd` (`29.5` tgt / `2.9` drf) |
| 1.6K × 3 Cold Decode (`1,589` tok) | 98.45 tok/s | **106.29 tok/s** | **+8.0%**, `38.5 → 35.8 ms/rnd` (`32.2` tgt / `3.2` drf) |
| 1.6K × 3 Cold Prefill (`1,589` tok) | 1,522.6 tok/s | **2,437.9 tok/s** | **1.60×** (`TTFT 1,043.6 → 651.8 ms`) |
| Medium Prefill (`9.1K` tok) | 1,598.1 tok/s | **2,689.9 tok/s** | **1.68×** (`TTFT 5.69 → 3.38 s`), decode **106.17 tok/s** |
| Long Prefill (`16.6K` tok) | 1,545.4 tok/s | **2,609.6 tok/s** | **1.69×** (`TTFT 10.75 → 6.37 s`), decode **96.00 tok/s** (`+14.8%`) |
| 33.3K Cold Prefill (`33,293` tok) | — | **2,439.4 tok/s** | `TTFT 13.65 s`, decode **99.73 tok/s** (`40.7 ms/rnd`) |
| Vision 256×256 PNG + DSpark `K=7` | 140.40 tok/s | **159.17 tok/s** | **+13.4%**, `TTFT 175.5 → 168.8 ms` (4/4 quadrants) |
| 2-Stream Concurrent (`C=2`) | 89.58 tok/s wall | **107.43 tok/s wall** | **+19.9%**, `61.4 + 61.0 tok/s` (`122.4` active sum) |
| 4-Stream Concurrent (`C=4`) | 138.73 tok/s wall | **157.16 tok/s wall** | **+13.3%**, `42.5–46.3` × 4 (**180.4 tok/s** active sum) |

*`nsys` kernel-time progression (stock 877.5 MHz HBM2): eager DSpark `K=7` decode **`41.87 → 35.31 ms/rnd`** (**+18.6%**); 13K prefill GPU time **`8,058 ms (1,617 tok/s) → 4,667 ms (2,792 tok/s)`** (**1.73×**, and **~48×** over the initial Phase 1 scalar port).*

**Long-context scaling (`0 → 310K` at `max_context = 327,680`, `C=4`, ~511.5K device KV tokens, stock 877.5 MHz HBM2):**

| Context band | Prompt tokens | New tokens | TTFT | Marginal prefill | Cumulative `0 → N` | Decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0 → 49K` | 49,137 | 49,137 | **21.61 s** | **2,274.0 tok/s** | `0m 22s` | 80.7 tok/s |
| `49K → 99K` | 98,786 | 49,616 | **31.55 s** | **1,572.7 tok/s** | `0m 53s` | 90.0 tok/s |
| `99K → 155K` | 154,646 | 55,826 | **47.07 s** | **1,186.0 tok/s** | `1m 40s` | 68.7 tok/s |
| `155K → 193K` | 193,496 | 38,816 | **40.17 s** | **966.2 tok/s** | `2m 20s` | 78.8 tok/s |
| **`193K → 232K`** | **232,380** | 38,850 | **46.10 s** | **842.7 tok/s** | **`3m 06s`** *(2.21× vs Qwen3.8)* | **69.1–80.6 tok/s** |
| `232K → 271K` | 271,230 | 38,816 | **51.12 s** | **759.2 tok/s** | `3m 58s` | 69.8–79.1 tok/s |
| **`271K → 310K`** | **310,080** | 38,816 | **57.08 s** | **680.1 tok/s** | **`4m 55s`** *(294.7 s)* | **45.6–65.1 tok/s** |

- **310K warm resumption & competing-request retention**: 100% prefix reuse across all 7 turns; after two concurrent 24.5K competing requests (`2,123–2,144 tok/s` prefill each), resuming the 310K session at `310,212` tokens retained **310,168 / 310,212** cached tokens (`3.01 s` TTFT, 0 cache losses, `31,842 MiB` peak VRAM).
- **Perplexity (`ninfer-perplexity`, `8K/4K` windows, `prefill-chunk 4096`)**:
  - `wikipedia_en.txt` (`2,892` scored tokens): `fc1e7eb6` BF16 KV **PPL `5.4509`** (`1.695786` NLL, `2,304.8 tok/s`) vs `9d12ed6f` BF16 KV **PPL `5.4528`** (`1.696121` NLL, `1,485.1 tok/s`, **`-0.000335` NLL**); `fc1e7eb6` FP8 KV **PPL `5.4466`** (`2,306.2 tok/s`).
  - `ninfer-ppl-1m-v1 / quick` (`291,842` scored tokens across 4 domains, FP8 KV): **PPL `3.9146`** (`1.364719` NLL, **`1,336.6 tok/s`** — `chinese_reference 5.054`, `english_long_form 6.097`, `english_reference 5.829`, `ninfer_code 1.452`).

See [examples/configs/v100-inkling2-mini.toml](examples/configs/v100-inkling2-mini.toml) for the full 4-lane serving config (`18.9 GiB` Text + Vision + DSpark weights, `10.61 GiB` FP8 KV pool ≈ **511,500 tokens at `max_context = 327,680`**, `0 B` host cache).

## Requirements

- **GPU**: NVIDIA Tesla V100 32 GB (`sm_70`)
- **NVIDIA Driver**: **CUDA 12.8+ Linux driver (`>= 570.xx`, e.g. R570–R580; tested on `580.178.04`)** — required at runtime because `Core` uses `cudaMemcpyBatchAsync` (introduced in CUDA 12.8; older CUDA 12.x drivers `<= 565.xx` will fail, and R580 is the final driver series with Volta `sm_70` support)
- **Host RAM**: ~24–32 GiB recommended (Qwen4 Host RAM PLE uses ~10.7 GiB; Qwen3.8 232K with 8.59 GiB host prefix cache peaks at ~11.18 GiB RSS)
- **Toolchain**: Linux x86_64, CMake 3.28+, Ninja, C++20 compiler (GCC 13 tested), **CUDA Toolkit 12.8 or 12.9** (enforced by `cmake/NinferPlatform.cmake`: `Core` requires CUDA 12.8 APIs and CUDA 13.0+ drops `sm_70` compilation)
- **System libraries**: `libcurl >= 7.85`, `liburing >= 2.5`, `hwloc >= 2.5`, `libjpeg`, FFmpeg (see [build-system guide](docs/maintainer/build-system.md))
- **Linux kernel / container notes**: **Linux kernel 5.1+ (`5.x` / `6.x`, tested on `6.12`)** required for `io_uring` (`io_uring_register_files`, `io_uring_register_buffers`, `IORING_OP_READ_FIXED`; `4.x` kernels are unsupported), with `kernel.io_uring_disabled=0`, unlimited `memlock`, and `io_uring` allowed in your container seccomp profile under Podman/Docker

## Build

```bash
git clone https://github.com/drcain1/ninfer-volta.git
cd ninfer-volta
cmake --preset v100-release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
  -DNINFER_ENABLE_DISTRIBUTED=OFF
cmake --build --preset v100-release --parallel 2
```

Binaries (`ninfer`, `ninfer-serve`, `ninfer-perplexity`) are built in `build/v100-release/apps/` alongside shared libraries in `build/v100-release/lib/`. On 32 GiB hosts, `--parallel 2` avoids memory pressure during large CUDA template compilations. Use `v100-dev` to build unit and model tests (see [tests/README.md](tests/README.md)).

## Model Conversion & Packing

NInfer uses v3 `.ninfer` model artifacts packed for Volta's weight layout (see [weight conversion](docs/weight-conversion.md) and [v2 upgrade tool](tools/upgrade_ninfer_v2_to_v3.py)). Existing `pack_volta` v3 artifacts containing DFlash2 weights work directly without repacking:

```bash
python3 -m tools.artifact.pack_volta model-v3.ninfer model-volta-v3.ninfer
```

## Serving

OpenAI- and Anthropic-compatible server configured for **DFlash2 K=7 + CUDA graphs** at **232K context** on a 32 GB V100:

```bash
./build/v100-release/apps/ninfer-serve /path/to/model-volta-v3.ninfer \
  --host 127.0.0.1 --port 8080 --model-id qwen3.8-27b \
  --max-context 232000 --context-capacity auto --kv-dtype int8 \
  --linear-state-dtype bf16 --prefill-chunk 2048 --max-concurrency 2 \
  --host-cache-capacity 9221505024B --prefix-reuse \
  --cuda-graph --spec dflash2 --draft-tokens 7 --spec-length-policy fixed \
  --proposal-head optimized --preserve-thinking --vision \
  --pending-timeout 600s --gpu-timing
```

Options you may want to adjust:
- Replace `--linear-state-dtype bf16` with `fp32` to store GDN recurrent states in FP32 (`~104 tok/s`, ~259K KV tokens).
- Replace `--spec dflash2 --draft-tokens 7 --spec-length-policy fixed` with `--spec mtp --draft-tokens 4` for models with MTP heads instead of DFlash2.
- Adjust `--max-context` and `--host-cache-capacity` to fit smaller host RAM budgets.

For **Qwen4-35B-A3B** (4-lane adaptive **DFlash2 `K=7` + Vision + CUDA graphs** at **262K context**, ~884.7K FP8 KV tokens, direct upstream `.ninfer` artifact with **no repacking**):

```bash
./build/v100-release/apps/ninfer-serve \
  --config examples/configs/v100-qwen4-35b-a3b.toml \
  /path/to/qwen4_35b_a3b.ninfer
```

Or with explicit CLI flags:

```bash
./build/v100-release/apps/ninfer-serve /path/to/qwen4_35b_a3b.ninfer \
  --host 127.0.0.1 --port 8080 --model-id qwen4-35b-a3b \
  --max-context 262144 --context-capacity auto \
  --kv-dtype fp8 --linear-state-dtype fp32 --ple-placement auto \
  --memory-headroom 512MiB --prefill-chunk 8192 --max-concurrency 4 \
  --prefix-reuse --cuda-graph --spec dflash2 --draft-tokens 7 \
  --proposal-head optimized --preserve-thinking --vision \
  --vision-memory-budget 1GiB --pending-timeout 600s --gpu-timing
```

Add `--kv-dtype int4` for opt-in register-only RHT+INT4 G32 KV cache (**+68.9%** KV capacity, ~1.33M tokens on Qwen4-35B-A3B-Unbound), or use `--spec mtp --draft-tokens 3` for MTP-only artifacts (`qwen4_35b_a3b_unbound.ninfer`).

For **Inkling-2-Mini** (4-lane adaptive **DSpark K=7 + Vision + CUDA graphs** at **320K context**, ~511.5K FP8 KV tokens, direct upstream `.ninfer` artifact with **no repacking**):

```bash
./build/v100-release/apps/ninfer-serve \
  --config examples/configs/v100-inkling2-mini.toml \
  /path/to/inkling2_mini.ninfer
```

Or with explicit CLI flags:

```bash
./build/v100-release/apps/ninfer-serve /path/to/inkling2_mini.ninfer \
  --host 127.0.0.1 --port 8080 --model-id inkling2-mini \
  --max-context 327680 --context-capacity auto \
  --kv-dtype fp8 --swa-kv-dtype bf16 --memory-headroom 512MiB \
  --prefill-chunk 4096 --max-concurrency 4 \
  --host-cache-capacity 0B --prefix-reuse \
  --cuda-graph --spec dspark --draft-tokens 7 --proposal-head full \
  --preserve-thinking --vision --vision-memory-budget 1GiB \
  --pending-timeout 600s --gpu-timing
```

See [CLI](docs/cli.md), [serving](docs/serving.md), and [startup configuration](docs/startup-configuration.md) for the full option set.

## Verification & Scope

**Verified on V100 32 GB (`5ed940b0`, stock 877.5 MHz):**
- **Zero register spills (`STACK:0 LOCAL:0`)** audited via `cuobjdump` across all active Volta decode and prefill kernels (`volta_prefill::prefill_kernel`, `volta_chunk_recurrence_kernel`, GDN `prepare_kernel`, `volta_finish_gemm_vec4`, `volta_gm_qpn`, and Q8/Q4 proposal kernels).
- **FP64-reference op & real-model test suites**: `ninfer_softmax_attention_test` (**1,326/1,326**), `ninfer_gated_delta_net_test` (**400/400**), `ninfer_linear_projection_test` (**465/465 FP8 + 513/513 NVFP4**), `ninfer_linear_add_test` (**132/132 FP8 + 63/63 NVFP4**), `ninfer_linear_swiglu_test` (**74/74 FP8 + 79/79 NVFP4**), `ninfer_qwen3_5_dflash2_real_test` (20/20 accepted, `state_d2h=0 state_h2d=0`), and `ninfer_qwen3_5_dynamic_speculation_real_test` (W1/W4/W8 graph).
- **Perplexity (`ninfer-perplexity`, `8K/4K` windows, INT8 KV, BF16 linear state)**:
  - `wikipedia_en.txt` (`2,835` scored tokens): **PPL 5.8397** (`1,067.5 tok/s`) vs `68f0d17c` **5.8393** (`965.2 tok/s`, `+0.000075` NLL).
  - `ninfer-ppl-1m-v1 / quick` (`261,167` scored tokens across 4 domains): **PPL 4.2388** (`588.1 tok/s`).
- **End-to-end API qualification**: vision PNG smoke test (**161.5 tok/s**), embedded Qwen3.8 reasoning template (`xhigh`/`medium`/`low` accepted; `high` and `none`+thinking rejected with HTTP 400), 2-concurrent `xhigh` requests, and mid-stream SSE cancellation + slot reuse.
- **Inkling-2-Mini Volta (`fc1e7eb6`, unified branch)**: `ninfer_moe_softcap_test` (**441/441**), `ninfer_relative_softmax_attention_test` (**110/110**, BF16 + FP8), `ninfer_relative_attention_prepare_test` (**186/186**), `ninfer_relative_attention_chain_test` (**4/4**), `ninfer_loop_message_test` (**72/72**), `ninfer_sigmoid_route_test` (**52/52**), `ninfer_sliding_window_attention_test` (**556/556**, incl. `group3_volta`), `ninfer_softmax_attention_test` (**1,326/1,326**), `ninfer_markov_head_test` (**39/39**), `ninfer_linear_{projection,split,pair,bias,swiglu}_test --format bf16` (**6,549/6,549**), `ninfer_linear_projection_test --format fp8/nvfp4` (**978/978**), `ninfer_gated_delta_net_test` (**400/400**), `ninfer_inkling2_execution_test --gpu`, `ninfer_inkling2_loading_test --gpu`, `ninfer-perplexity` (`wikipedia_en.txt` BF16 KV `-0.000335` NLL vs `9d12ed6f`, `ninfer-ppl-1m-v1 / quick` **PPL `3.9146`** at `1,337 tok/s`), `0 → 310K` prefill & warm-resumption qualification (`310,168 / 310,212` reused, 0 cache losses), plus Qwen3.8 27B unified-binary regression verification (`wikipedia_en.txt` **PPL `5.839717`** exact match + DFlash2 `K=7` CUDA-graph generation).

- **Qwen4-35B-A3B Volta (`90ecc8db` → `b5b28e71` → `89a67856` → `b35ad378`, synced through upstream `10fed7e8`, tag `v100-qwen4-20261216-tierb`)**: **Zero register spills (`STACK:0 LOCAL:0`)** audited via `cuobjdump` across all QSA `HMMA.884` / `BlockUnion` / `Q64` indexer / RHT+INT4 KV, `hc::mix` FP8, non-persistent 8-CTA/SM `nvfp4_h2048` MoE (`vector_down_t1` `REG:64`, prefill `BN=32/64` fused FP16), GDN `BT=64` role-split recurrence (all 12 kernels `STACK:0 LOCAL:0`), PLE `gate_conv_record_v100_kernel` (`8,340 B` SMEM), INT8 dense attention, and FP8/Q4 `topk` Volta kernels; **GPT-6.3 Astra 8-round Part A & Part B review approved**; **all FP64-reference op suites green**: `ninfer_gated_delta_net_test` (**443/443**), `ninfer_moe_block_scaled_test` (**424/424**), `ninfer_gated_residual_test` (**933/933**), `ninfer_ple_test` (**247/247**), `ninfer_linear_topk_test` (**628/628**), `ninfer_linear_add_test` (**653/653**), `ninfer_linear_swiglu_test` (**515/515**), `ninfer_linear_split_test` (**1,496/1,496**), `ninfer_linear_projection_test` (`bf16`/`fp8`/`nvfp4`/`q4`/`q5`/`q6`/`q8`), `ninfer_qsa_prepare_test`, `ninfer_qsa_indexer_test`, `ninfer_qsa_sparse_gqa_test` (incl. `BlockUnion`, ragged, split-K, FP8 & RHT+INT4 KV), `ninfer_softmax_attention_test` (INT8 & RHT+INT4 KV), `ninfer_gdn_input_proj_conv_{snapshot,record}_test`, `ninfer_embedding_test`, `ninfer_context_kv_materialize_test`, `ninfer_sliding_window_attention_test`; lossless `ninfer-perplexity` at `prefill-chunk 8192` (`qwen4_35b_a3b_unbound` FP8 **PPL `6.4835`** / INT4 **PPL `6.4813`** at `4,004 tok/s`; `qwen4_35b_a3b` FP8 **PPL `6.3308`** at `3,155 tok/s`; prior `ninfer-ppl-1m-v1 / quick` **PPL `4.6149`**); plus warmed 4-mode `ninfer-serve` qualification (`MTP K=3`, `DFlash2 K=7`, `plain T=1`, `INT4 KV MTP K=3`, `p45..p60k`) and unified-binary regression verification for **Qwen3.8 27B** and **Inkling-2-Mini**.

**Known limitations / out of scope:**
- Qualified on **Tesla V100 PCIe 32 GB** with **Qwen4-35B-A3B** (up to 262K max context, ~884.7K KV tokens), **Inkling-2-Mini** (up to 320K / `327,680`), and **Qwen3.5/3.8 27B** (up to 232K). V100 16 GB and other Volta GPUs are not qualified.
- Multi-GPU / expert-parallel MoE (`GLM-5.3-Flash`, `Qwen3.6-35B-A3B`) kernels remain out of scope for single-GPU V100.

## Credits & License

Built on [Neroued/NInfer](https://github.com/Neroued/ninfer), with Volta porting work building on [geoffwatts/ninfer-v100](https://github.com/geoffwatts/ninfer-v100), [liujun-7788/ninfer-v3-v100](https://github.com/liujun-7788/ninfer-v3-v100), `ninfer-v100-fast`, and Infernix. Exact provenance and retained third-party notices are in [third_party/volta/NOTICE](third_party/volta/NOTICE).

Licensed under [Apache 2.0](LICENSE).
