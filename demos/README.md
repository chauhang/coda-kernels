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

1. **Correctness** — fused output matches unfused PyTorch baseline
2. **Kernel timing** — fused vs unfused wall-clock time
3. **Full pattern** — end-to-end GEMM-Residual-RMSNorm-GEMM comparison
4. **Numerical accuracy** — fused vs unfused error relative to FP32 reference
5. **Memory traffic** — theoretical bytes saved from fusion
