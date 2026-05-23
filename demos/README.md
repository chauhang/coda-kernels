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

## Demo 4: Fused GEMM + Cross-Entropy (Online Softmax)

```bash
cd demos
python demo4_gemm_cross_entropy.py
```

Demonstrates fusing the LM head GEMM with cross-entropy loss using online softmax
(Section 3.2.2). The standard path writes the full logits tensor (batch × vocab) to
HBM, then reads it back for softmax + NLL. The fused path computes softmax statistics
directly on the GEMM's FP32 accumulator, so the logits tensor never exists in memory.

**Before (GEMM + cross-entropy as separate ops):**
```
logits = x @ W.T       # GEMM — writes M×V tensor to HBM
loss = F.cross_entropy(logits, targets)  # reads it back
```

**After (fused GEMM + online softmax epilogue + tiny reduce):**
```
# GEMM + epilogue: online softmax on FP32 accumulator
partial_lse, target_logit = fused_gemm_softmax(x, W, targets)
# Tiny reduce: combine partial LSE → final cross-entropy loss
loss = reduce_lse_cross_entropy(partial_lse, target_logit)
```

### What the demo measures

1. **Part A: Correctness** — fused vs F.cross_entropy across vocab sizes
2. **Part B: Vocab scaling** — speedup as vocab grows (8K → 65K)
3. **Part C: Numerical accuracy** — BF16 error vs FP32 reference
4. **Part D: Memory footprint** — peak GPU memory for intermediates
5. **Part E: Memory traffic** — HBM analysis (why logits elimination matters)
6. **Part F: Kernel profiling** — actual CUDA kernel launches and GPU time

### Key findings (RTX 3060, BF16)

**The primary benefit is memory, not speed.** The fused path eliminates the full
logits tensor, which dominates intermediate memory in LLM inference:

| Vocab | Separate ops | torch.compile | CODA fused | Fused reduction |
|-------|-------------|---------------|------------|-----------------|
| 8192  | 168 MB      | 34 MB         | 0.5 MB     | 310x            |
| 32000 | 655 MB      | 131 MB        | 2.1 MB     | 317x            |
| 65536 | 1342 MB     | 268 MB        | 4.2 MB     | 319x            |

**Speed gains are modest (~1.12-1.22x).** The GEMM is >95% of runtime at all
vocab sizes, so fusing the cross-entropy epilogue saves only the remaining ~5%.
torch.compile achieves similar speedup by fusing the softmax+NLL into one kernel.

| Vocab  | Separate | torch.compile   | CODA fused     |
|--------|----------|-----------------|----------------|
| 8192   | 6.3 ms   | 5.7 ms (1.10x)  | 5.6 ms (1.12x) |
| 32000  | 25.3 ms  | 20.4 ms (1.24x) | 20.7 ms (1.22x) |
| 65536  | 49.5 ms  | 40.8 ms (1.22x) | 42.7 ms (1.16x) |

**Dramatically better numerical accuracy.** The fused path computes softmax on the
FP32 accumulator, avoiding the BF16 logit round trip. Result: 300x lower error vs
FP32 reference (0.0005% vs 0.16% relative error).

**Implications for real models.** At V=32000 (Llama-2) with batch=2048, the unfused
path needs 655 MB just for logits. At V=128K (Llama-3), that would be ~2.6 GB. Fusing
cross-entropy into the GEMM epilogue reduces this to a few MB regardless of vocab size,
directly enabling larger batch sizes or longer sequences within the same GPU memory.
