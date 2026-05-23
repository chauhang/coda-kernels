# CODA Demos — Ampere (RTX 3060)

Demonstrates CODA's core algorithmic ideas using Triton on Ampere GPUs, without requiring CUTLASS/CuTeDSL or Hopper hardware.

## Setup

```bash
pip install torch triton
```

Requires an NVIDIA GPU with compute capability >= 8.0 (RTX 3060, 3070, 3080, 3090, A100, etc.).

## Demo 1: Fused GEMM + Residual + RMSNorm

```bash
cd demos
python demo1_gemm_residual_rms.py
```

Demonstrates the paper's central reparameterization (Section 3.2.1):

**Before (4 separate kernels):**
```
h = A @ B          # GEMM — compute bound
h = h + C          # Residual — memory bound
h = RMSNorm(h, W)  # Normalize — memory bound (reads/writes full activation)
y = h @ B1         # GEMM — compute bound
```

**After (2 fused GEMMs + 1 tiny reduce):**
```
# GEMM 1 + epilogue: residual + partial RMS + weight scale — all in registers
D, S, O = fused_gemm(A, B, C, W)
# Tiny auxiliary: reduce tile partials → per-row rstd
R = reduce(S)
# GEMM 2 + epilogue: apply delayed RMSNorm scale
Y = fused_gemm(O, B1, R)
```

The key insight: `r * (h @ W₁) = (r * h) @ W₁ = h @ W₁ * r`. The row-wise
scale commutes through the GEMM, so it can be delayed to the second GEMM's
epilogue.

### What the demo measures

1. **Part A: GEMM1 epilogue** — fused kernel vs separate PyTorch ops
2. **Part B: Full pattern** — 4-way comparison (separate ops, torch.compile, CODA fused, hybrid cuBLAS+Triton)
3. **Part C: Numerical accuracy** — BF16 error vs FP32 reference
4. **Part D: Memory traffic** — why fusion helps (HBM analysis)
5. **Part E: Kernel profiling** — actual CUDA kernel launches and GPU time

### Key findings (RTX 3060, BF16)

**Fusion wins at small-to-medium sizes.** CODA's advantage comes from eliminating
memory-bound epilogue ops (residual, RMSNorm) by running them on the GEMM's
register-resident FP32 accumulator. This matters most when the epilogue is a
meaningful fraction of total time:

| Size | Separate | torch.compile | CODA fused | Why |
|------|----------|---------------|------------|-----|
| 1024 | 0.39 ms | 0.25 ms (1.6x) | 0.20 ms (2.0x) | Memory-bound regime: epilogue ops are ~30% of runtime. Fusing them into registers saves real time. |
| 2048 | 2.00 ms | 1.45 ms (1.4x) | 1.37 ms (1.5x) | Transitional: GEMM compute grows faster (O(n^3)) than epilogue data (O(n^2)). |
| 4096 | 12.8 ms | 10.7 ms (1.2x) | 10.8 ms (1.2x) | Compute-bound: the two GEMMs take ~10.7 ms; epilogue is <0.1 ms. Fusion savings are negligible, and cuBLAS's hand-tuned GEMM slightly outperforms Triton's. |

**CODA has better numerical accuracy.** The fused path keeps intermediate values in
FP32 registers instead of casting to BF16 between ops. Result: 31% lower error vs
FP32 reference compared to the unfused BF16 path.

**The hybrid approach validates CODA's core argument.** Running cuBLAS GEMMs with
separate Triton epilogue kernels (option 4) is slower than torch.compile because the
epilogue kernels must re-read the GEMM output from HBM. The win comes from operating
on data *in registers*, not just reducing kernel count.

**Profiler confirms the theory.** Unfused PyTorch launches 12 CUDA kernels;
torch.compile reduces to 4 (but can't fuse across the cuBLAS boundary); CODA
launches 3 (2 fused GEMMs + 1 tiny reduce). At 2048x2048x2048, CODA's 3-kernel
path runs in 1.37 ms vs 1.95 ms for the 12-kernel unfused path (1.42x from profiler).

**Implications for real models.** In Transformer inference, activation dimensions are
typically 1K-4K and batch sizes are small — the regime where CODA fusion helps most.
The paper's H100 benchmarks show the same diminishing-returns pattern: GEMM-Res-RMS-GEMM
forward speedup goes from ~1.15x at d=2048 to ~1.05x at d=8192.
