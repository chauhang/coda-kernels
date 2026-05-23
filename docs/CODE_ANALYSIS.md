# CODA Kernels — Code Analysis

## Repository Overview

~25,000 lines of Python/CuTeDSL implementing the full CODA stack: low-level GPU primitives, epilogue visitor trees, GEMM integration, 10 LLM-authored kernels, high-level Transformer APIs, and benchmarks. All targeting Hopper (SM 90) exclusively.

---

## Directory Structure

```
coda-kernels/
├── rapier/                            # Core CODA infrastructure ("Rapier" = slim CUTLASS layer)
│   ├── gemm/                          #   GEMM mainloop (QuACK persistent kernel)
│   │   ├── gemm_interface.py          #     PyTorch-facing API, autotuning dispatch (445 lines)
│   │   └── gemm_quack.py             #     HopperWgmmaGemmKernelQuack implementation (1329 lines)
│   ├── epilogue/                      #   Epilogue visitor tree primitives
│   │   ├── base.py                    #     EpilogueVisitorTree abstract base (225 lines)
│   │   ├── activation.py             #     Elementwise/pairwise/contraction/expansion (501 lines)
│   │   ├── reduction.py              #     Row/column block reductions (1215 lines)
│   │   ├── matrix.py                 #     TMA-pipelined matrix load + residual add (659 lines)
│   │   ├── bias.py                   #     Row/column bias broadcast (375 lines)
│   │   ├── composite.py              #     EVTList composition layer (425 lines)
│   │   └── cross_entropy.py          #     Online softmax + cross-entropy fusion (710 lines)
│   ├── ops/                           #   Low-level utilities
│   │   ├── memory_utils.py           #     TMA, cp.async, G2S/S2R/S2G (511 lines)
│   │   ├── reduction_utils.py        #     Block/warp/thread reductions, online softmax (534 lines)
│   │   ├── gemm_utils.py            #     WGMMA tile sizing, atom layouts (635 lines)
│   │   ├── dtype_utils.py           #     Type conversion FP32↔BF16/FP16/FP8 (402 lines)
│   │   ├── epilogue_utils.py        #     TMA descriptor prep, copy atoms (200+ lines)
│   │   ├── layout_utils.py          #     CuTe layout composition, stride inference
│   │   ├── creation_utils.py        #     Tensor/register allocation
│   │   ├── pipeline_utils.py        #     Pipeline state management
│   │   └── (misc, struct, math, profiling, benchmark, debug utils)
│   ├── examples/                      #   Standalone examples (gemm, reduction, elementwise, cast)
│   └── docs/                          #   LLM codegen prompts + lessons learned
│       ├── codegen_prompt.md
│       ├── CuTeDSL_lessons_learned.md
│       └── epilogue_lessons_learned.md
├── kernels/                           # CODA kernel implementations
│   ├── gens/                          #   LLM-authored kernels (Claude Code)
│   │   ├── gpt.py                    #     Kernel dispatch layer (670 lines)
│   │   └── epilogue/                 #     10 epilogue kernel files (kernel_0 through kernel_9)
│   ├── refs/                          #   PyTorch reference implementations
│   │   ├── gpt.py                    #     Forward references (390 lines)
│   │   └── gpt2.py                   #     Alternative references (400 lines)
│   ├── tests/                         #   Correctness tests
│   │   └── gpt.py                    #     Test wrappers (1077 lines)
│   └── benchmarks/                    #   Performance benchmarking
│       ├── gemm.py                   #     Kernel-level benchmarks (1341 lines)
│       ├── block.py                  #     Block/layer benchmarks (1673 lines)
│       └── torchtitan_extension/     #     TorchTitan integration
├── models/                            # High-level Transformer API
│   ├── ops.py                        #     Main entry point: layer() function (1678 lines)
│   ├── ops2.py                       #     Pure PyTorch fallback (985 lines)
│   ├── gpt.py                       #     GPT model definition
│   ├── gpt_ref.py                   #     Reference model
│   └── tests.py                     #     Model-level tests (849 lines)
├── figs/                              # Paper figures
├── docs/                              # Analysis documents
└── requirements.txt                   # Dependencies (cuda-python==12.9.5, etc.)
```

---

## Architecture Layers

### Layer 1: Rapier — Core Infrastructure

**Rapier** is the CuTeDSL/CUTLASS integration layer. The name suggests "slimmer than CUTLASS" — it wraps CUTLASS's Epilogue Visitor Tree (EVT) pattern with Transformer-specific primitives.

#### GEMM Mainloop (`rapier/gemm/`)

**`gemm_quack.py`** — `HopperWgmmaGemmKernelQuack` (1329 lines)

The GEMM mainloop is a black box from CODA's perspective. Key properties:
- Hopper WGMMA-based persistent kernel with Ping-Pong schedule
- Batched dense GEMM: (M×K×L) @ (N×K×L) → (M×N×L)
- Multi-stage pipeline overlapping compute and memory
- TMA for all global memory operations
- Warp specialization: producer warps load, consumer warps compute + epilogue
- Cluster-aware tile scheduling
- Hardcoded `arch = 90`, `smem_capacity = get_smem_capacity_in_bytes("sm_90")`

**`gemm_interface.py`** — PyTorch-facing API (445 lines)

Entry point for all CODA kernel calls:
- `to_cute_tensor()`: PyTorch → CuTe via DLPack
- `preprocess_vector()/preprocess_tensor()`: batch-last → batch-first layout permutation
- `gemm_epilogue()`: main dispatcher with autotuning on first invocation
- Caches compiled kernels via QuACK's `AutotuneConfig`

#### Epilogue Visitor Tree (`rapier/epilogue/`)

**`base.py`** — `EpilogueVisitorTree` abstract base class

Defines the callback interface that all epilogue primitives implement:

```
consumer_begin()           # Per-CTA-tile: load inputs G2S
  consumer_begin_loop()    # Per-sub-tile: load S2R
    consumer_visit(tRS_rD) # >>> CORE: mutate accumulator in registers <<<
  consumer_smem_store()    # Side-channel writes (partials, etc.)
  consumer_tma_store()     # Post-TMA callback
consumer_end()             # Cleanup
```

Inner dataclasses track state at each level:
- `EpilogueArguments` — host-side kernel args
- `EpilogueParams` — device-side params (with alignment)
- `EpilogueTensorsSMem` — shared memory views
- `EpilogueTensors` — per-CTA state
- `EpilogueTensorsLoop` — per-sub-tile state
- `EpiloguePipelines` — producer/consumer pipeline state

#### Epilogue Primitives — Mapping to Paper

| Paper Primitive | Implementation Class | What It Does |
|----------------|---------------------|-------------|
| Elementwise/pairwise maps | `EVTActivation` (activation.py) | SiLU, RoPE, SwiGLU on register fragments. Modes: `elementwise` (1→1), `pairwise` (2→2), `contraction` (2→1, e.g. SwiGLU), `expansion` (1→2) |
| Vector loads/stores | `EVTRowOrColBias` (bias.py), `EVTRMSNormScale` (in kernel_1) | Load per-row/col vector via cp.async→SMEM, broadcast via zero-stride layout |
| Tile loads/stores | `EVTMatrixLoad` / `EVTResidual` (matrix.py) | Multi-stage TMA pipeline loads full matrix tiles, fuses with accumulator (e.g. residual add) |
| Tile reductions | `EVTRowOrColBlockReductionLoad` (reduction.py) | Tile-local partial reductions via warp shuffle; partials stored for auxiliary kernel |
| Stateful transforms | `EVTOnlineSoftmaxAndLogits` (cross_entropy.py) | Running max + sum-exp for online softmax during cross-entropy fusion |

**`EVTList` (composite.py)** — Composition layer. Chains multiple epilogue visitors sequentially, passing state via dataclass fields. E.g., `EVTList([EVTResidual, EVTRMSNormScale, EVTActivation])`.

---

### Layer 2: Kernels — The 10 CODA Kernels

All in `kernels/gens/epilogue/`. These are the LLM-authored (Claude Code) kernel implementations.

#### Forward Kernels

| Kernel | Pattern | Epilogue Composition | Lines |
|--------|---------|---------------------|-------|
| **K0** | GEMM + residual + partial RMSNorm + norm weight scale | EVTResidual → EVTColBlockReductionStore → EVTRowVecMulPostAct | 577 |
| **K1** | GEMM + row-wise RMSNorm scale | EVTRMSNormScale (vector load + multiply) | 324 |
| **K2** | GEMM + RMSNorm + SwiGLU | EVTRMSNormScale → EVTActivation("contraction") | — |
| **K3** | GEMM + RoPE | EVTActivation("pairwise") with cos/sin tables | 666 |
| **K4** | GEMM + RMSNorm + RoPE | EVTRMSNormScale → EVTActivation("pairwise") | — |
| **K5** | LM head GEMM + online softmax + cross-entropy | EVTOnlineSoftmaxAndLogits | — |
| **K8** | GEMM + SwiGLU (no RMSNorm) | EVTActivation("contraction") | — |

#### Backward Kernels

| Kernel | Pattern | Lines |
|--------|---------|-------|
| **K6** | Activation grad + residual grad + RMSNorm grad | 986 |
| **K7** | RMSNorm grad store (partial weight gradients) | 719 |
| **K9** | LM head + cross-entropy backward | — |

#### Dispatch (`kernels/gens/gpt.py`)

Registered as PyTorch custom ops via `@torch.library.custom_op()`:
- `gemm_residual_partial_rmsnorm()` → K0
- `gemm_rmsnorm()` → K1
- `gemm_swiglu()` → K8
- `gemm_rmsnorm_swiglu()` → K2
- `gemm_rope()` → K3
- `gemm_rmsnorm_rope()` → K4
- `lm_head_cross_entropy()` → K5

Each dispatch function: allocates output tensors → preprocesses layouts → calls `gemm_epilogue()` with the kernel's EVT.

---

### Layer 3: Models — Transformer API

**`models/ops.py`** (1678 lines) — The `layer()` function orchestrates a full Transformer layer:

```
layer(x0, y0, w0, w1, w2, w3, wn0, wn1, cos_sin, ...)
  1. K0: attn out-proj + residual + partial RMSNorm
  2. Auxiliary: compute_rstd(partials) → R
  3. K2: MLP gate/up + RMSNorm scale + SwiGLU
  4. K0: MLP down + residual + partial RMSNorm
  5. Auxiliary: compute_rstd(partials) → R
  6. K4: QKV proj + RMSNorm scale + RoPE
```

Supports backend switching: `"rapier"` (CODA) vs `"torch"` (PyTorch reference).

**`models/ops2.py`** (985 lines) — Pure PyTorch fallback (no fusion, for correctness baseline).

---

## Data Flow: End to End

```
User: layer(x, y, weights, ..., backend="rapier")
  │
  ├─ models/ops.py
  │    Calls gemm_residual_partial_rmsnorm(A, B, C, W, block_size=128)
  │
  ├─ kernels/gens/gpt.py
  │    _k0_dispatch(): allocate outputs, permute, call gemm_epilogue()
  │
  ├─ rapier/gemm/gemm_interface.py
  │    gemm_epilogue(): autotune on first call, cache compiled kernel
  │
  ├─ rapier/gemm/gemm_quack.py
  │    HopperWgmmaGemmKernelQuack: persistent kernel, WGMMA mainloop
  │    → Produces accumulator tiles in registers
  │    → Invokes K0 epilogue callbacks
  │
  └─ kernels/gens/epilogue/kernel_0.py
       consumer_begin():  Load RMSNorm weight W via cp.async→SMEM
       consumer_visit():  D = acc + C (residual); S = D² (partial RMS); O = D * W
       consumer_smem_store(): Write partial S to SMEM
       TMA store:         D, S, O → global memory
```

---

## Hardware Dependencies (Why Hopper-Only)

| Feature | Where Used | Ampere Alternative |
|---------|-----------|-------------------|
| WGMMA | gemm_quack.py — entire mainloop | MMASync (fundamentally different) |
| TMA | memory_utils.py, matrix.py, all kernel loads/stores | cp.async + manual addressing |
| Clusters | gemm_quack.py — tile scheduling, pipeline init | None (single-block only) |
| Ping-Pong | gemm_quack.py — persistent kernel pattern | Not available |
| 228KB SMEM | gemm_quack.py — `get_smem_capacity_in_bytes("sm_90")` | 96KB on RTX 3060 |
| 8×4 warp layout | All epilogue reductions (kernel_0, kernel_6, reduction.py) | Different fragment layout |

Hardcoded: `self.arch = 90` in gemm_quack.py. No version checks or fallback paths anywhere.

---

## Key Design Decisions

**Fixed mainloop, programmable epilogue.** CODA deliberately does not touch the GEMM mainloop. QuACK/CUTLASS handles all compute scheduling, warp specialization, and pipelining. CODA only programs what happens *after* each output tile is computed, while it's still in registers.

**Tile-locality constraint.** Epilogues can only see the local output tile, accumulators, and consistently-indexed auxiliary tensors. No cross-tile communication within the GEMM kernel. Global reductions (e.g., RMSNorm's row-wise `r`) are split into tile-local partials + a separate lightweight auxiliary kernel.

**Dual output pattern.** Several kernels produce two outputs: a "main" output (the GEMM result, possibly with residual) and a "side" output via a separate TMA store (e.g., the weight-scaled value in K0, the post-activation value in K2/K3). This avoids materializing intermediates.

**Composition via EVTList.** Complex epilogues are built by chaining simple primitives, not by writing monolithic fused code. This is what makes LLM authoring viable — the LLM composes from a known set of building blocks.

**Autotuning absorbs performance variance.** Block sizes, tile shapes, and cluster configurations are tuned at runtime via QuACK. Neither human nor LLM authors need to hand-optimize these.

---

## LLM Authoring Infrastructure

The `rapier/docs/` directory contains prompts and lessons learned for LLM kernel generation:
- `codegen_prompt.md` — system prompt for Claude Code kernel authoring
- `CuTeDSL_lessons_learned.md` — common CuTeDSL pitfalls and patterns
- `epilogue_lessons_learned.md` — epilogue-specific guidance

The 10 kernels in `kernels/gens/epilogue/` follow consistent patterns (consumer_begin/visit/smem_store), use `@cute.jit` decorators with `cutlass.const_expr()` for compile-time checks, and compose from the epilogue primitive library. This uniformity is what makes the "Claude Code writes the kernel" claim practical.

---

## External Dependencies

- **QuACK** — GEMM autotuner (tile scheduling, config search)
- **CuTeDSL** — Python DSL for CUTLASS kernel authoring
- **CUTLASS** — NVIDIA's CUDA kernel library (Epilogue Visitor Tree pattern)
- **cuda-python==12.9.5** — CUDA runtime bindings
- **torch** — PyTorch (custom op registration, tensor management)
- Complements (not replaces) FlashAttention / FlashInfer for attention kernels

---

## Complexity Summary

| Component | Lines | Role |
|-----------|-------|------|
| rapier/gemm | ~1,800 | GEMM mainloop + PyTorch interface |
| rapier/epilogue | ~4,000 | 6 epilogue visitor implementations + composition |
| rapier/ops | ~3,000 | Memory, reduction, layout, dtype utilities |
| kernels/gens | ~5,500 | 10 LLM-authored kernels + dispatch |
| kernels/refs+tests | ~1,900 | Reference implementations + correctness tests |
| kernels/benchmarks | ~3,000 | Kernel + block benchmarking |
| models | ~3,500 | High-level Transformer API + PyTorch fallback |
| **Total** | **~25,000** | |
