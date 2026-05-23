# CODA: Rewriting Transformer Blocks as GEMM-Epilogue Programs — Paper Review

**Paper:** arXiv:2605.19269 (May 2026)
**Authors:** Han Guo, Jack Zhang, Arjun Menon, Driss Guessous, Vijay Thakkar, Yoon Kim, Tri Dao
**Affiliations:** MIT, Princeton, Together AI, Meta
**Code:** https://github.com/HanGuo97/coda-kernels

---

## Summary

CODA fuses memory-bound Transformer operations (RMSNorm, residuals, activations, reductions) into GEMM epilogues — executing them on output tiles while still on-chip, avoiding global memory round trips. The abstraction exposes five composable epilogue primitives (elementwise/pairwise maps, vector loads, tile loads/stores, tile reductions, stateful transforms) on top of a fixed, expert-tuned GEMM mainloop. Covers both forward and backward passes. Implemented on CuTeDSL/CUTLASS, evaluated with both human-written and LLM-authored (Claude Code) kernels.

---

## Key Technical Ideas

### GEMM-Residual-RMSNorm-GEMM Reparameterization (Section 3.2.1)

The central algebraic trick: the RMSNorm scale factor `r` commutes through the second GEMM:

```
y = (r(xW₀ + z) ⊙ γ) W₁ = r ((xW₀ + z) ⊙ γ) W₁
```

This lets the row-wise scale be delayed to the epilogue of the *second* GEMM, eliminating the standalone RMSNorm kernel. The reduction splits into tile-local partials + a lightweight auxiliary kernel. Appears across three sublayer boundaries (attn→MLP, MLP→attn, final MLP→LM head).

### Pairwise Activations (Section 3.2.2)

RoPE, SwiGLU, and SwiGLU backward are expressed as pairwise maps on adjacent features in the GEMM output. The pairing matches Hopper Tensor Core accumulator layout (each thread holds adjacent values in registers), so the epilogue applies the activation at register level with no materialization of the expanded intermediate.

### Cross-Entropy Fusion (Section 3.2.3)

The LM head GEMM + cross-entropy loss is fused by accumulating tile-local max and sum-exp statistics in the epilogue (stateful transform primitive), combined by a small auxiliary reduction — avoiding a standalone softmax over the full vocabulary.

### Backward Pass (Theorem 1, Appendix A)

Tile-local forward epilogues induce tile-local backward epilogues. The direction of fusion reverses: backward epilogues attach to the GEMM producing the output gradient (Figure 9). For RMSNorm backward, the row-wise statistic `s = (1/d) sumcols(∇_y L ⊙ y)` can be computed at a boundary where both `y` and `∇_y L` are already available, removing the standalone RMSNorm backward kernel.

---

## Strengths

1. **Clean abstraction at the right level.** Fixes the GEMM mainloop (where expert tuning matters most) and exposes only tile-local epilogue primitives. Constrained enough to preserve GEMM performance, expressive enough to cover nearly all non-attention Transformer computation.

2. **Algebraic reparameterization is elegant.** The RMSNorm scale commutation is simple but has large implications — it eliminates kernel launches and activation-sized memory traffic.

3. **Full backward pass coverage.** Most fusion papers stop at forward. CODA proves the structure is preserved in backward and handles the non-trivial RMSNorm backward case (two reductions become tile-partial reductions over small buffers).

4. **Numerical accuracy is preserved or improved.** Figure 6 shows CODA reduces relative error vs. PyTorch (likely because the reparameterized path avoids materializing intermediate BF16 values).

5. **LLM-authored kernels achieve comparable performance.** The constrained primitive set makes automated kernel generation viable — Claude Code can compose epilogue programs from examples without synthesizing arbitrary CUDA.

6. **Multi-granularity benchmarks** with raw GEMM ceilings shown, making it clear how much headroom remains.

---

## Weaknesses and Open Questions

### Scope Limitations

- **Single GPU, single architecture (H100/Hopper).** Epilogue structure depends on Hopper-specific features (Ping-Pong GEMM, TMEM pipelines). Portability to Blackwell or AMD is unaddressed.
- **Attention excluded.** The boundary between CODA-managed ops and FlashAttention's own epilogue needs is not discussed. How do they compose?
- **No distributed execution.** Tensor-parallel / pipeline-parallel interactions not considered.

### Missing Evaluation

- **No end-to-end training numbers.** All results are kernel-level or block-level microbenchmarks. No tokens/sec or MFU on a full LLaMA training run, despite motivating with TorchTitan training breakdowns (Figure 1).
- **Forward-pass speedups are modest.** GEMM-Residual-RMS-GEMM at d=8192: ~1.05x. Larger gains in backward (1.4-1.6x) partly reflect less-optimized baselines — may shrink as baselines improve.
- **Limited Triton comparison.** No comparison against hand-tuned Triton kernels for the same fused patterns. The claim that Triton can't match CUTLASS GEMM throughput isn't verified for fused kernels where Triton's flexibility might compensate.

### Technical Gaps

- **FP8 numerics not analyzed.** The reparameterization delays the RMSNorm scale, which could affect value ranges in FP8 training. Paper emphasizes FP8 relevance but doesn't address this.
- **No ablation on reduction tile size** (fixed at 128). Sensitivity and tuning cost unknown.
- **CuTeDSL maturity.** The epilogue template (Appendix B.1) is ~500 lines of low-level boilerplate. Practical adoption cost for teams not already in the CUTLASS ecosystem is unclear.
- **Memory overhead** from storing partial reduction results across tiles is not discussed.

---

## Benchmark Summary

| Pattern | d=2048 | d=4096 | d=8192 | Notes |
|---------|--------|--------|--------|-------|
| GEMM-Res-RMS-GEMM (fwd) | ~1.15x | ~1.08x | ~1.05x | vs cuBLAS+PyTorch |
| GEMM+SwiGLU (fwd) | ~1.05x | ~1.05x | ~1.05x | vs cuBLAS+PyTorch |
| GEMM+RoPE (fwd) | ~1.10x | ~1.05x | ~1.00x | vs cuBLAS+PyTorch |
| GEMM-Res-RMS-GEMM (bwd) | — | ~1.60x | ~1.40x | vs cuBLAS+PyTorch |
| GEMM+SwiGLU (bwd) | — | ~1.40x | ~1.30x | vs cuBLAS+PyTorch |
| Layer fwd+bwd | ~1.05x | ~1.05x | ~1.00x | block-level, includes aux reductions |

All on H100, BF16, batch of 16K tokens, LLaMA-style configs.

---

## Relevance to This Repo

This repo contains the CODA kernel implementations. Key directories to investigate:
- `kernels/` — CODA epilogue kernels (likely both human and LLM-authored)
- `rapier/` — possibly the CuTeDSL integration layer
- `models/` — Transformer model definitions for benchmarking
- `figs/` — paper figures

---

## Comparison with ThunderKittens

**Ref:** [ThunderKittens dissection](https://hamzaelshafie.bearblog.dev/dissecting-thunderkittens-anatomy-of-a-compact-dsl-for-high-performance-ai-kernels/) / [Paper [14] in CODA references]

ThunderKittens (TK) is an embedded CUDA DSL from Stanford's Hazy Research Lab. Both CODA and TK aim to make high-performance GPU kernel development more accessible, but they make fundamentally different design choices about *where to draw the abstraction boundary*.

### What They Share

- **Tile-centric programming.** Both organize computation around tiles that map to GPU hardware (register fragments, shared memory, tensor cores). Both exploit the fact that modern tensor core instructions expose data as small tile fragments distributed across warp lanes.
- **Target the same workloads.** Transformer training/inference on NVIDIA Hopper/Blackwell GPUs. Both handle RMSNorm, SwiGLU, RoPE, and similar memory-bound ops.
- **Same motivation.** Reducing the gap between peak GEMM throughput and end-to-end Transformer performance by eliminating unnecessary global memory traffic for surrounding ops.

### Where They Diverge

| Dimension | CODA | ThunderKittens |
|-----------|------|----------------|
| **Abstraction level** | Epilogue-only: fixes the GEMM mainloop, exposes only post-GEMM tile transformations | Full kernel DSL: exposes tiles, memory movement, compute, and pipeline scaffolding for writing entire kernels |
| **GEMM ownership** | Delegates to CUTLASS/CuTeDSL — treats the mainloop as a black box | Author writes the full kernel including matmul orchestration via `wgmma`/`tcgen05` wrappers |
| **Scope of fusion** | Strictly tile-local epilogue ops + lightweight auxiliary reductions | Arbitrary kernel logic — attention, linear layers, normalization, anything expressible in tiles |
| **Attention** | Explicitly excluded | Core use case — TK's FlashAttention-2 implementation is a flagship example |
| **Programming model** | Compose 5 epilogue primitive classes; algebraic reparameterization determines what's fusible | Write tile-level CUDA with TK's register/shared/global abstractions; pipeline templates (LCF/LCSF) for common patterns |
| **Backward pass** | Proved structurally (Theorem 1) — forward epilogues induce backward epilogues automatically | Manual — author writes the backward kernel using the same DSL |
| **LLM authoring** | Explicit design goal — constrained primitives enable Claude Code to compose kernels | Not a stated goal — DSL is for human kernel engineers |
| **Implementation substrate** | CuTeDSL / CUTLASS Epilogue Visitor Trees | Embedded C++ DSL in CUDA (header-only library) |
| **Hardware portability** | Hopper only (inherits from CUTLASS) | Hopper + Blackwell (explicit `tcgen05` / TMEM support) |

### Complementary, Not Competing

The key insight is that these two projects occupy different layers of the kernel development stack:

**TK is a general-purpose kernel DSL.** You use it when you need to write an entire GPU kernel from scratch — attention, custom linear algebra, novel architectures. You control the mainloop, the memory movement, the pipeline staging. The cost is that you're writing a full kernel, even if the only novel part is a small post-GEMM transformation.

**CODA is an epilogue programming model.** You use it when the mainloop is a standard GEMM and you want to fuse surrounding memory-bound ops into it. You don't touch the mainloop at all — you compose epilogue primitives. The cost is that you can't express anything that isn't tile-local to a GEMM output (no attention, no custom mainloops).

In practice, a Transformer training stack could use both:
- **CODA** for the ~8 GEMM-plus-epilogue kernels per Transformer layer (QKV projection + RoPE, output projection + residual + RMSNorm, gate/up projection + SwiGLU, down projection + residual + RMSNorm, and their backward counterparts)
- **TK** for attention (FlashAttention-style) and any non-GEMM custom kernels

### Deeper Technical Comparison

**Memory hierarchy mapping.** TK exposes three explicit tile types (`rt` registers, `st` shared, `gl` global) and requires the programmer to manage data movement between them via TMA. CODA hides this — the epilogue template handles TMA stores, shared memory staging, and register-to-shared transfers internally. The programmer only specifies the tile-local transformation function.

**Tensor Memory (TMEM).** TK has explicit Blackwell TMEM support (`tt` tensor tiles, `tensor_allocator`). CODA inherits TMEM handling from CUTLASS's mainloop but doesn't expose it as a programmable surface — the epilogue sees accumulator values after the mainloop has already managed TMEM.

**Pipelining.** TK provides pipeline templates (LCF, LCSF) with explicit producer/consumer hooks, barrier management, and persistent kernel patterns. CODA's pipelining is implicit — epilogue work is hidden in the shadow of the next tile's mainloop computation via Hopper's Ping-Pong GEMM schedule.

**Reduction handling.** Both must deal with reductions that span beyond a single tile. TK uses warp-level shuffle reductions (`warp::sum()`) and cross-warp shared memory reductions. CODA splits reductions into tile-local partials (emitted as epilogue side-outputs) + a separate lightweight auxiliary kernel. CODA's approach is more constrained but avoids cross-tile synchronization within the GEMM kernel.

### What CODA Could Learn from TK

- **Blackwell support.** TK already has `tcgen05` and TMEM abstractions. CODA's CuTeDSL/CUTLASS dependency should eventually provide this, but TK is ahead.
- **Attention integration.** TK's pipeline templates could inform how CODA-managed GEMM epilogues hand off to/from attention kernels.
- **Persistent kernel patterns.** TK's `common_setup` task-pulling pattern could extend CODA to process multiple GEMM tiles without kernel relaunch.

### What TK Could Learn from CODA

- **Algebraic reparameterization.** CODA's insight that RMSNorm scale commutes through GEMM is kernel-DSL-agnostic. TK kernels that implement GEMM-RMSNorm-GEMM sequences could apply the same trick.
- **Automatic backward pass structure.** CODA's proof that tile-local forward epilogues induce tile-local backward epilogues (Theorem 1) could motivate an automatic backward-pass generator for TK pipeline templates.
- **LLM authoring.** CODA's constrained primitive set is deliberately LLM-friendly. TK's richer DSL is harder for LLMs to use correctly — the fragment distribution, shuffle patterns, and pipeline synchronization are subtle.

---

## Bottom Line

CODA establishes GEMM-plus-epilogue as a practical programming model for Transformer kernel fusion. The algebraic reparameterizations are sound, the backward pass treatment is thorough, and the LLM-authoring angle is forward-looking. Main gaps are end-to-end validation and single-architecture scope. As a research prototype, the contribution is primarily the abstraction and the demonstration that it's expressive enough — not peak speedup numbers on any single benchmark.

ThunderKittens and CODA are complementary: TK gives you a full kernel DSL for writing anything (including attention), while CODA gives you a narrow but highly productive interface for the specific pattern of fusing memory-bound ops into GEMM epilogues. A production Transformer stack would likely benefit from both.
