# CODA on Ampere — Demo Plan (RTX 3060)

## Goal

Demonstrate CODA's core ideas on RTX 3060 (Ampere, SM 86) using Triton instead of CuTeDSL/CUTLASS. Show measurable speedups from the algebraic reparameterizations, not just the Hopper-specific kernel engineering.

---

## What We Can Build

### Tier 1: Direct Demonstrations of Paper Ideas (Triton)

These reimplement the paper's key contributions in Triton, portable to Ampere.

#### Demo 1: Fused GEMM + Residual + RMSNorm Scaling

**What:** The GEMM-Residual-RMSNorm-GEMM pattern from Section 3.2.1 — the paper's central contribution.

**Math (unfused, 4 kernels):**
```
h = x @ W₀              # GEMM 1
h = h + z                # residual add
h = RMSNorm(h, γ)        # normalize (reads h, writes h)
y = h @ W₁              # GEMM 2
```

**Math (CODA reparameterized, 2 GEMMs + 1 tiny auxiliary):**
```
GEMM 1:  h₀ = x @ W₀
Epilogue 1:  h₁ = h₀ + z                    # residual (tile-local)
             h₂ = h₁ ⊙ γ                    # norm weight (tile-local)
             r̂  = partialRMS(h₁)             # tile-local partial reduction
Auxiliary:   r = 1/√(reduce(r̂) + ε)         # small kernel over partials
GEMM 2:  h₃ = h₂ @ W₁
Epilogue 2:  y = r · h₃                     # row-wise scale (tile-local)
```

**Key insight to demonstrate:** The row-wise scale `r` commutes through GEMM 2, so it can be delayed. This eliminates the standalone RMSNorm kernel and its activation-sized memory round trip.

**Triton implementation:**
- `fused_gemm_residual_partial_rms`: Triton matmul kernel where each output tile also (a) adds the residual, (b) multiplies by γ, (c) accumulates partial sum-of-squares
- `reduce_partials`: Tiny Triton kernel that reduces tile partials → per-row `r`
- `fused_gemm_rms_scale`: Second Triton matmul that applies `r` per-row in the epilogue

**Baseline:** PyTorch `torch.mm` + separate residual/RMSNorm ops (from `kernels/refs/gpt.py`)

**Expected speedup:** 10-20% for the full pattern (most gain from eliminating the standalone RMSNorm read/write of the full activation tensor).

---

#### Demo 2: Fused GEMM + SwiGLU

**What:** Pairwise activation fusion from Section 3.2.2.

**Math (unfused, 3 ops):**
```
h = x @ W                # GEMM
g, u = split(h)          # split into gate/value (materializes h)
y = silu(g) * u          # SwiGLU
```

**Math (fused, 1 kernel):**
```
h = x @ W                # GEMM
y[i] = silu(h[2i]) * h[2i+1]   # pairwise in epilogue (register-level)
```

**Key insight:** Adjacent features in the GEMM output are in the same thread's registers. The pairwise activation can be applied before writing to global memory, avoiding materializing the 2x-wide intermediate `h`.

**Triton implementation:**
- Single `fused_gemm_swiglu` kernel: standard Triton matmul, but the store loop applies SiLU to even elements, multiplies with odd elements, writes half-width output

**Expected speedup:** 5-15% (saves one full read+write of the expanded intermediate).

---

#### Demo 3: Fused GEMM + RoPE

**What:** Another pairwise activation — rotary position embeddings.

**Math (unfused):**
```
h = x @ W                # GEMM (QKV projection)
# For each pair (h[2i], h[2i+1]):
h'[2i]   =  h[2i]*cos - h[2i+1]*sin
h'[2i+1] =  h[2i]*sin + h[2i+1]*cos
```

**Math (fused):**
Same, but rotation applied in epilogue before global memory store.

**Triton implementation:**
- `fused_gemm_rope`: Triton matmul with cos/sin table loads, pairwise rotation in epilogue
- cos/sin tables precomputed and loaded as auxiliary inputs

---

#### Demo 4: Fused GEMM + Cross-Entropy (Online Softmax)

**What:** Stateful epilogue transform from Section 3.2.3.

**Math (unfused):**
```
logits = x @ W_lm        # LM head GEMM
loss = cross_entropy(logits, targets)   # reads all logits again
```

**Math (fused):**
```
# In epilogue of GEMM, per output tile:
#   - extract target logit
#   - accumulate tile-local max and sum-exp
# Auxiliary: combine tile statistics → final loss
```

**Triton implementation:**
- `fused_lm_head_cross_entropy`: Triton matmul where each tile accumulates max, sum-exp, and extracts the target logit. Stores partial statistics.
- `reduce_cross_entropy`: Combines partial log-sum-exp across tiles

**Expected speedup:** Significant for large vocabularies (32K+) — avoids materializing the full logits tensor.

---

### Tier 2: Additional Demos Beyond the Paper

#### Demo 5: Backward Pass — Fused dGEMM + Residual Grad + RMSNorm Grad

**What:** Show Theorem 1 in action — backward epilogues mirror forward.

The backward of Demo 1. The key insight: the row-wise statistic `s = (1/d) sumcols(∇_y L ⊙ y)` can be computed at the GEMM boundary where both `y` and `∇_y L` are available, rather than requiring a standalone RMSNorm backward kernel.

**Triton implementation:**
- `fused_gemm_bwd_residual_rmsnorm`: Backward GEMM where epilogue computes ∇h₁ = r̄ ⊙ (∇h₂ ⊙ γ̄ - h₁ ⊙ s̄) and accumulates partial weight gradient

This is harder but demonstrates the paper's most technically deep result.

---

#### Demo 6: Composition Benchmark — Full Layer Forward

**What:** Chain Demos 1-3 into a full Transformer layer forward pass (excluding attention).

```
# Attention sublayer output
D, S, O = fused_gemm_residual_partial_rms(y_attn, W_out, x_residual, γ₀)
R = reduce_partials(S)

# MLP sublayer
D, O_swiglu = fused_gemm_rms_scale_swiglu(O, W_gate_up, R)   # or two-step
D, S, O = fused_gemm_residual_partial_rms(O_swiglu, W_down, x_residual, γ₁)
R = reduce_partials(S)

# Next layer's QKV
Q, K, V = fused_gemm_rms_rope(O, W_qkv, R, cos, sin)
```

Compare wall-clock time against the unfused PyTorch baseline from `kernels/refs/gpt.py`.

---

#### Demo 7: Numerical Accuracy Comparison

**What:** Reproduce Figure 6 from the paper on Ampere.

Run the fused vs unfused paths in BF16, compare against FP32 reference. Show that the reparameterized path (fewer BF16 materializations) actually reduces numerical error, matching the paper's finding.

---

### Tier 3: Educational / Visualization

#### Demo 8: Memory Traffic Analyzer

**What:** Instrument each demo to measure actual bytes read/written (via `torch.cuda.memory_stats()` or nsight). Show the memory traffic reduction from fusion in a table/chart.

| Pattern | Unfused Bytes | Fused Bytes | Reduction |
|---------|--------------|------------|-----------|
| GEMM+Residual+RMSNorm+GEMM | X | Y | Z% |
| GEMM+SwiGLU | X | Y | Z% |
| ... | | | |

---

## Implementation Plan

### Phase 1: Infrastructure (Day 1)

```
demos/
├── __init__.py
├── utils.py                  # Shared: tensor creation, benchmarking, accuracy checking
├── reference.py              # Copy of unfused PyTorch baselines from kernels/refs/gpt.py
├── demo1_gemm_residual_rms.py
├── demo2_gemm_swiglu.py
├── demo3_gemm_rope.py
├── demo4_gemm_cross_entropy.py
├── demo5_backward.py
├── demo6_full_layer.py
├── demo7_numerics.py
├── demo8_memory.py
├── run_all.py                # Run all demos, print summary table
└── README.md                 # Setup instructions, results interpretation
```

**utils.py** provides:
- `make_test_tensors(M, N, K, dtype)` — random inputs at LLaMA-style shapes
- `benchmark(fn, *args, warmup=10, rep=100)` — wall-clock timing via `triton.testing.do_bench`
- `check_accuracy(ref_fn, test_fn, *args, atol, rtol)` — numerical comparison
- `compute_memory_bytes(M, N, K, fused=True/False)` — theoretical memory traffic

### Phase 2: Core Fused Kernels (Days 2-3)

**Demo 1** — the most important one, implements the paper's central reparameterization:

```python
@triton.jit
def fused_gemm_residual_partial_rms_kernel(
    # GEMM inputs
    A_ptr, B_ptr,
    # Residual input
    C_ptr,
    # RMSNorm weight
    W_ptr,
    # Outputs: D (GEMM+residual), S (partial RMS), O (D*W)
    D_ptr, S_ptr, O_ptr,
    # Dimensions
    M, N, K,
    # Block sizes
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # Standard tiled GEMM accumulation loop
    # ...
    # EPILOGUE (the CODA part):
    # 1. Load residual tile C[m, n], add to accumulator
    # 2. Load RMSNorm weight W[n], multiply
    # 3. Accumulate partial sum-of-squares for RMSNorm
    # 4. Store D, O, S
```

**Demo 2** — simpler, single kernel:
```python
@triton.jit
def fused_gemm_swiglu_kernel(A_ptr, B_ptr, O_ptr, M, N, K, ...):
    # Tiled GEMM producing h[M, 2*N_out]
    # Epilogue: silu(h[even]) * h[odd] → O[M, N_out]
```

**Demo 3** — pairwise with auxiliary load:
```python
@triton.jit
def fused_gemm_rope_kernel(A_ptr, B_ptr, cos_ptr, sin_ptr, O_ptr, M, N, K, ...):
    # Tiled GEMM producing h[M, N]
    # Epilogue: load cos/sin, apply rotation to pairs
```

### Phase 3: Advanced Demos (Days 4-5)

- Demo 4: Cross-entropy with online softmax (stateful accumulation in epilogue)
- Demo 5: Backward pass kernel
- Demo 6: Full layer composition
- Demo 7: Numerical accuracy sweep
- Demo 8: Memory traffic analysis

### Phase 4: Polish (Day 6)

- `run_all.py` with formatted output table
- README with setup instructions and results interpretation
- Charts (optional, matplotlib) showing speedup and memory reduction

---

## Triton Kernel Design Notes for Ampere

**Tile sizes:** Start with BLOCK_M=128, BLOCK_N=128, BLOCK_K=32. RTX 3060 has 28 SMs with 96KB shared memory each — smaller tiles than Hopper. Autotune across {64, 128} × {64, 128} × {32, 64}.

**No TMA:** Use `tl.load` / `tl.store` with masking. Triton handles async copies internally on Ampere.

**No warp groups:** Triton abstracts this away — program in terms of blocks, not warps.

**Tensor cores:** Triton uses them automatically for `tl.dot()` on Ampere when inputs are fp16/bf16.

**Epilogue pattern:** After the `tl.dot` accumulation loop, the output tile is in registers. Apply all transformations (residual add, scaling, activation) before the final `tl.store`. This is the Triton equivalent of CUTLASS's epilogue visitor.

**Partial reductions:** For RMSNorm, each block computes `tl.sum(tile ** 2)` over its N-dimension slice. Store one partial per (row, block_id). A separate tiny kernel reduces across blocks.

---

## What We're Demonstrating vs. What We're Not

**Demonstrating (CODA's algorithmic ideas):**
- RMSNorm scale commutation through GEMM (the core reparameterization)
- Pairwise activations at register level (SwiGLU, RoPE)
- Online softmax as a stateful epilogue (cross-entropy fusion)
- Tile-local partial reductions + auxiliary combination
- Forward → backward epilogue symmetry (Theorem 1)
- Numerical accuracy improvement from fewer materializations

**Not demonstrating (Hopper-specific engineering):**
- Ping-Pong GEMM pipelining
- TMA-based async data movement
- Warp specialization (producer/consumer warps)
- Cluster-aware tile scheduling
- CUTLASS Epilogue Visitor Tree composition
- CuTeDSL/CuTe Python DSL

The speedup numbers will be smaller than the paper's (we lose the Hopper pipeline tricks), but the *relative* benefit of fusion vs. unfused should still be clear — and potentially larger on Ampere since memory bandwidth is more constrained (192 GB/s on RTX 3060 vs 3.35 TB/s on H100).

---

## Expected Results

| Demo | Metric | Expected Outcome |
|------|--------|-----------------|
| Demo 1: GEMM+Res+RMS | Speedup vs unfused | 1.1-1.3x (memory bandwidth saved) |
| Demo 2: GEMM+SwiGLU | Speedup vs unfused | 1.05-1.15x |
| Demo 3: GEMM+RoPE | Speedup vs unfused | 1.05-1.10x |
| Demo 4: GEMM+CrossEntropy | Speedup vs unfused | 1.1-1.3x (large vocab) |
| Demo 5: Backward | Speedup vs unfused | 1.2-1.5x (backward has more to fuse) |
| Demo 6: Full layer | Speedup vs unfused | 1.05-1.15x end-to-end |
| Demo 7: Numerics | Error vs FP32 ref | Fused ≤ unfused error |
| Demo 8: Memory | Bytes read/written | 30-50% reduction |

The lower memory bandwidth of RTX 3060 (192 GB/s vs H100's 3.35 TB/s) means memory-bound operations are a *larger* fraction of total time, so relative fusion benefits may actually be more visible than on H100.

---

## Hardware Requirements

- RTX 3060 (12GB VRAM, SM 86)
- CUDA 12.x
- PyTorch 2.x with Triton support
- Python 3.10+

Problem sizes should be scaled down from the paper's benchmarks:
- Paper: M=N=K ∈ {4096, 8192}, batch=16K tokens
- Demo: M=N=K ∈ {1024, 2048, 4096}, batch=4K tokens (to fit in 12GB)
