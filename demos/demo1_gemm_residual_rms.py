"""Demo 1: Fused GEMM + Residual + Partial RMSNorm + Weight Scale

Demonstrates CODA's central reparameterization on Ampere (RTX 3060) using Triton.

The CODA insight: in a GEMM → Residual → RMSNorm → GEMM sequence, the RMSNorm
scale factor r commutes through the second GEMM. This lets us:
  1. Fuse residual + partial RMS reduction + weight scaling into GEMM 1's epilogue
  2. Apply the row-wise scale r in GEMM 2's epilogue
  3. Eliminate the standalone RMSNorm kernel entirely

This demo implements step 1: a single Triton kernel that computes:
  D = A @ B + C                         (GEMM with residual)
  S = mean(D^2, per block of N)         (partial RMS reduction)
  O = D * W                             (weight scaling)

And step 2: a second Triton kernel that computes:
  Y = (A2 @ B2) * r                     (GEMM with row-wise scale in epilogue)

Compared against separate PyTorch ops for each step.
"""

import torch
import triton
import triton.language as tl

from utils import (
    make_test_tensors,
    benchmark,
    check_accuracy,
    compute_memory_bytes,
    print_header,
    print_benchmark_row,
)
from reference import (
    separate_ops_gemm_residual_rmsnorm_gemm,
    compiled_gemm_residual_rmsnorm_gemm,
    unfused_gemm_residual_partial_rmsnorm,
)
from profiling import compare_profiles, get_gpu_info, export_chrome_traces, export_memory_timelines


# ---------------------------------------------------------------------------
# Kernel 1: Fused GEMM + Residual + Partial RMS + Weight Scale
# ---------------------------------------------------------------------------

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64, "BLOCK_K": 32}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_K": 32}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_K": 64}, num_stages=2, num_warps=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_K": 64}, num_stages=2, num_warps=8),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def fused_gemm_residual_partial_rms_kernel(
    # GEMM inputs
    A_ptr, B_ptr,
    # Residual input
    C_ptr,
    # RMSNorm weight
    W_ptr,
    # Outputs
    D_ptr,  # GEMM + residual output
    S_ptr,  # Partial mean-of-squares
    O_ptr,  # Weight-scaled output
    # Dimensions
    M, N, K,
    # Strides for A (M, K)
    stride_am, stride_ak,
    # Strides for B (K, N)
    stride_bk, stride_bn,
    # Strides for C, D, O (M, N)
    stride_cm, stride_cn,
    stride_dm, stride_dn,
    stride_om, stride_on,
    # Stride for S (M, num_blocks_n)
    stride_sm, stride_sn,
    # Block sizes
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused GEMM epilogue: D = A@B + C, S = mean(D^2), O = D * W."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # Pointers for A and B tiles
    a_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    # Accumulate GEMM in fp32
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k_start in range(0, K, BLOCK_K):
        k_mask = (k_start + offs_k) < K
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & k_mask[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=k_mask[:, None] & (offs_n[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # === EPILOGUE (the CODA part) ===

    # 1. Residual addition: D = acc + C
    c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    mask_mn = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    c = tl.load(c_ptrs, mask=mask_mn, other=0.0).to(tl.float32)
    d = acc + c

    # 2. Partial sum-of-squares over this N-block (raw sums; reduce_partials divides by N)
    d_sq = d * d
    partial_sum = tl.sum(d_sq, axis=1)

    # Store partial sum-of-squares
    s_ptrs = S_ptr + offs_m * stride_sm + pid_n * stride_sn
    tl.store(s_ptrs, partial_sum, mask=offs_m < M)

    # 3. Weight scaling: O = D * W (W broadcast across M)
    w = tl.load(W_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
    o = d * w[None, :]

    # Store D and O (cast back to input dtype)
    d_ptrs = D_ptr + offs_m[:, None] * stride_dm + offs_n[None, :] * stride_dn
    o_ptrs = O_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(d_ptrs, d.to(d_ptrs.dtype.element_ty), mask=mask_mn)
    tl.store(o_ptrs, o.to(o_ptrs.dtype.element_ty), mask=mask_mn)


# ---------------------------------------------------------------------------
# Kernel 2: Fused GEMM + Row-wise RMSNorm Scale (second GEMM in the pattern)
# ---------------------------------------------------------------------------

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32}, num_stages=3, num_warps=8),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def fused_gemm_rms_scale_kernel(
    # GEMM inputs
    A_ptr, B_ptr,
    # Row-wise RMSNorm scale
    R_ptr,
    # Output
    Y_ptr,
    # Dimensions
    M, N, K,
    # Strides
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_ym, stride_yn,
    # Block sizes
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """GEMM with row-wise scaling in epilogue: Y = (A @ B) * R[:, None].

    This is the second GEMM in CODA's reparameterized pattern.
    The RMSNorm scale r, which was delayed from before this GEMM, is applied
    here because r commutes through the linear map: r*(h@W) = (r*h)@W = h@W * r.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k_start in range(0, K, BLOCK_K):
        k_mask = (k_start + offs_k) < K
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & k_mask[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=k_mask[:, None] & (offs_n[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # === EPILOGUE: apply delayed RMSNorm scale ===
    r = tl.load(R_ptr + offs_m, mask=offs_m < M, other=1.0)
    y = acc * r[:, None]

    mask_mn = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    y_ptrs = Y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn
    tl.store(y_ptrs, y.to(y_ptrs.dtype.element_ty), mask=mask_mn)


# ---------------------------------------------------------------------------
# Auxiliary: reduce partial RMS → rstd
# ---------------------------------------------------------------------------

@triton.jit
def reduce_partials_kernel(
    S_ptr,     # (M, num_blocks) partial sums-of-squares
    R_ptr,     # (M,) output rstd
    N,
    num_blocks,
    stride_sm, stride_sn,
    eps: tl.constexpr,
    BLOCK_NB: tl.constexpr,
):
    """Tiny kernel: reduce tile partials → per-row rstd = 1/sqrt(sum(partials)/N + eps)."""
    pid_m = tl.program_id(0)
    offs_nb = tl.arange(0, BLOCK_NB)

    s_ptrs = S_ptr + pid_m * stride_sm + offs_nb * stride_sn
    s = tl.load(s_ptrs, mask=offs_nb < num_blocks, other=0.0)
    mean_sq = tl.sum(s, axis=0) / N.to(tl.float32)
    rstd = 1.0 / tl.sqrt(mean_sq + eps)

    tl.store(R_ptr + pid_m, rstd)


# ---------------------------------------------------------------------------
# Python wrappers
# ---------------------------------------------------------------------------

def fused_gemm_residual_partial_rms(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    W: torch.Tensor,
):
    """Fused GEMM + residual + partial RMS + weight scale.

    Returns (D, S, O).
    S has one partial sum-of-squares per (row, N-tile). BLOCK_N is fixed at
    128 so the S shape is deterministic and independent of autotune.
    """
    M, K = A.shape
    _, N = B.shape
    assert C.shape == (M, N)
    assert W.shape == (N,)

    BLOCK_N = 128
    D = torch.empty(M, N, dtype=A.dtype, device=A.device)
    O = torch.empty(M, N, dtype=A.dtype, device=A.device)
    num_blocks_n = triton.cdiv(N, BLOCK_N)
    S = torch.empty(M, num_blocks_n, dtype=torch.float32, device=A.device)

    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), num_blocks_n)

    fused_gemm_residual_partial_rms_kernel[grid](
        A, B, C, W,
        D, S, O,
        M, N, K,
        A.stride(0), A.stride(1),
        B.stride(0), B.stride(1),
        C.stride(0), C.stride(1),
        D.stride(0), D.stride(1),
        O.stride(0), O.stride(1),
        S.stride(0), S.stride(1),
        BLOCK_N=BLOCK_N,
    )

    return D, S, O


def reduce_partials(S: torch.Tensor, N: int, eps: float = 1e-6):
    """Reduce partial sums-of-squares → per-row rstd."""
    M, num_blocks = S.shape
    R = torch.empty(M, dtype=torch.float32, device=S.device)
    BLOCK_NB = triton.next_power_of_2(num_blocks)

    reduce_partials_kernel[(M,)](
        S, R,
        N, num_blocks,
        S.stride(0), S.stride(1),
        eps=eps,
        BLOCK_NB=BLOCK_NB,
    )
    return R


def fused_gemm_rms_scale(
    A: torch.Tensor,
    B: torch.Tensor,
    R: torch.Tensor,
):
    """Fused GEMM + row-wise RMSNorm scale: Y = (A @ B) * R[:, None]."""
    M, K = A.shape
    _, N = B.shape
    Y = torch.empty(M, N, dtype=A.dtype, device=A.device)

    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), triton.cdiv(N, meta["BLOCK_N"]))

    fused_gemm_rms_scale_kernel[grid](
        A, B, R, Y,
        M, N, K,
        A.stride(0), A.stride(1),
        B.stride(0), B.stride(1),
        Y.stride(0), Y.stride(1),
    )
    return Y


# ---------------------------------------------------------------------------
# Epilogue-only kernels (cuBLAS does the GEMM, Triton fuses the post-ops)
# ---------------------------------------------------------------------------

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64}, num_warps=4),
        triton.Config({"BLOCK_M": 128}, num_warps=8),
    ],
    key=["M", "N"],
)
@triton.jit
def epilogue_residual_partial_rms_kernel(
    H_ptr, C_ptr, W_ptr,
    D_ptr, S_ptr, O_ptr,
    M, N,
    stride_hm, stride_hn,
    stride_cm, stride_cn,
    stride_dm, stride_dn,
    stride_om, stride_on,
    stride_sm, stride_sn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Epilogue-only: reads GEMM output H, fuses residual + partial RMS + weight scale."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    h = tl.load(H_ptr + offs_m[:, None] * stride_hm + offs_n[None, :] * stride_hn,
                mask=mask, other=0.0).to(tl.float32)
    c = tl.load(C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
                mask=mask, other=0.0).to(tl.float32)
    d = h + c

    d_sq = d * d
    partial_sum = tl.sum(d_sq, axis=1)
    tl.store(S_ptr + offs_m * stride_sm + pid_n * stride_sn, partial_sum, mask=offs_m < M)

    w = tl.load(W_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
    o = d * w[None, :]

    tl.store(D_ptr + offs_m[:, None] * stride_dm + offs_n[None, :] * stride_dn,
             d.to(D_ptr.dtype.element_ty), mask=mask)
    tl.store(O_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
             o.to(O_ptr.dtype.element_ty), mask=mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128}, num_warps=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128}, num_warps=8),
    ],
    key=["M", "N"],
)
@triton.jit
def epilogue_rms_scale_kernel(
    Y_ptr, R_ptr, Z_ptr,
    M, N,
    stride_ym, stride_yn,
    stride_zm, stride_zn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Epilogue-only: reads GEMM output Y, applies row-wise rstd scale."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    y = tl.load(Y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn,
                mask=mask, other=0.0).to(tl.float32)
    r = tl.load(R_ptr + offs_m, mask=offs_m < M, other=1.0)
    z = y * r[:, None]

    tl.store(Z_ptr + offs_m[:, None] * stride_zm + offs_n[None, :] * stride_zn,
             z.to(Z_ptr.dtype.element_ty), mask=mask)


def hybrid_epilogue_residual_partial_rms(
    H: torch.Tensor, C: torch.Tensor, W: torch.Tensor,
):
    """Epilogue-only wrapper: fuse residual + partial RMS + weight scale on cuBLAS output."""
    M, N = H.shape
    BLOCK_N = 128
    D = torch.empty_like(H)
    O = torch.empty_like(H)
    num_blocks_n = triton.cdiv(N, BLOCK_N)
    S = torch.empty(M, num_blocks_n, dtype=torch.float32, device=H.device)

    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), num_blocks_n)
    epilogue_residual_partial_rms_kernel[grid](
        H, C, W, D, S, O, M, N,
        H.stride(0), H.stride(1),
        C.stride(0), C.stride(1),
        D.stride(0), D.stride(1),
        O.stride(0), O.stride(1),
        S.stride(0), S.stride(1),
        BLOCK_N=BLOCK_N,
    )
    return D, S, O


def hybrid_epilogue_rms_scale(Y: torch.Tensor, R: torch.Tensor):
    """Epilogue-only wrapper: apply row-wise rstd scale to cuBLAS output."""
    M, N = Y.shape
    Z = torch.empty_like(Y)
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), triton.cdiv(N, meta["BLOCK_N"]))
    epilogue_rms_scale_kernel[grid](
        Y, R, Z, M, N,
        Y.stride(0), Y.stride(1),
        Z.stride(0), Z.stride(1),
    )
    return Z


def hybrid_gemm_residual_rmsnorm_gemm(
    A: torch.Tensor,
    B0: torch.Tensor,
    C: torch.Tensor,
    W: torch.Tensor,
    B1: torch.Tensor,
    eps: float = 1e-6,
):
    """Hybrid: cuBLAS GEMMs + Triton epilogue-only fusion.

    Uses cuBLAS for peak GEMM performance, Triton only for the epilogue ops.
    This isolates the fusion benefit from the Triton-vs-cuBLAS GEMM gap.

        cuBLAS GEMM1:    H = A @ B0
        Triton epilogue: D, S, O = fuse(H + C, partial_rms, W)
        Tiny reduce:     R = reduce(S)
        cuBLAS GEMM2:    Y_raw = O @ B1
        Triton epilogue: Y = Y_raw * R[:, None]

    Returns (D, Y, R).
    """
    H = torch.mm(A, B0)
    D, S, O = hybrid_epilogue_residual_partial_rms(H, C, W)
    R = reduce_partials(S, H.shape[1], eps)
    Y_raw = torch.mm(O, B1)
    Y = hybrid_epilogue_rms_scale(Y_raw, R)
    return D, Y, R


# ---------------------------------------------------------------------------
# Full reparameterized pattern
# ---------------------------------------------------------------------------

def coda_gemm_residual_rmsnorm_gemm(
    A: torch.Tensor,
    B0: torch.Tensor,
    C: torch.Tensor,
    W: torch.Tensor,
    B1: torch.Tensor,
    eps: float = 1e-6,
):
    """Full CODA reparameterized pattern:

    Standard (4 kernels):
        h = A @ B0; h = h + C; h = RMSNorm(h, W); y = h @ B1

    CODA (2 fused GEMMs + 1 tiny reduce):
        GEMM1+epilogue: D, S, O = fused_gemm_residual_partial_rms(A, B0, C, W)
        Auxiliary:      R = reduce_partials(S)
        GEMM2+epilogue: Y = fused_gemm_rms_scale(O, B1, R)

    Returns (D, Y, R) — D is the residual stream, Y is the final output.
    """
    D, S, O = fused_gemm_residual_partial_rms(A, B0, C, W)
    R = reduce_partials(S, B0.shape[1], eps)
    Y = fused_gemm_rms_scale(O, B1, R)
    return D, Y, R


def unfused_gemm_residual_rmsnorm_gemm(
    A: torch.Tensor,
    B0: torch.Tensor,
    C: torch.Tensor,
    W: torch.Tensor,
    B1: torch.Tensor,
    eps: float = 1e-6,
):
    """Unfused baseline: separate PyTorch ops.

    h = A @ B0
    h = h + C
    rstd = 1/sqrt(mean(h^2, dim=-1) + eps)
    h_norm = h * rstd[:, None] * W[None, :]
    y = h_norm @ B1

    Returns (h, y, rstd).
    """
    h = torch.mm(A, B0)
    h = h + C
    h_fp32 = h.float()
    rstd = torch.rsqrt(h_fp32.pow(2).mean(dim=-1) + eps)
    h_norm = (h_fp32 * rstd[:, None] * W.float().unsqueeze(0)).to(A.dtype)
    y = torch.mm(h_norm, B1)
    return h.to(A.dtype), y, rstd


# ---------------------------------------------------------------------------
# Main: run the demo
# ---------------------------------------------------------------------------

def run_demo():
    torch.manual_seed(42)
    device = "cuda"
    dtype = torch.bfloat16

    gpu_name = torch.cuda.get_device_name()
    print_header("Demo 1: Fused GEMM + Residual + RMSNorm (CODA Reparameterization)")
    print(f"  Device: {gpu_name}")
    print(f"  Dtype:  {dtype}")
    print()
    print("  CODA's key insight: in GEMM → Residual → RMSNorm → GEMM,")
    print("  the RMSNorm scale r commutes through the 2nd GEMM.")
    print("  This lets us fuse residual + norm into GEMM epilogues,")
    print("  eliminating standalone memory-bound kernels.")

    # ==================================================================
    # Part A: GEMM1 epilogue — fused vs separate PyTorch ops
    # ==================================================================
    # This compares the FIRST half of the pattern:
    #   Unfused:  torch.addmm (GEMM+residual) → separate partial RMS → separate weight scale
    #   Fused:    single Triton kernel does GEMM + residual + partial RMS + weight scale
    #
    # The fused kernel reads A, B, C, W and writes D, S, O in ONE pass.
    # The unfused path reads/writes intermediate D between each step.

    print_header("Part A: GEMM1 Epilogue (fused kernel vs separate PyTorch ops)")

    for M, N, K in [(1024, 1024, 1024), (2048, 2048, 2048), (4096, 4096, 4096)]:
        print(f"\n--- M={M}, N={N}, K={K} ---")

        A, B, C, W = make_test_tensors(M, N, K, dtype=dtype, device=device)

        # Correctness
        ref_D, _, ref_O = unfused_gemm_residual_partial_rmsnorm(A, B, C, W)
        test_D, _, test_O = fused_gemm_residual_partial_rms(A, B, C, W)

        print("  Accuracy:")
        check_accuracy(
            [ref_D, ref_O],
            [test_D, test_O],
            names=["D (GEMM+residual)", "O (weight-scaled)"],
            atol=5e-2, rtol=5e-2,
        )

        # Benchmark
        ms_unfused = benchmark(unfused_gemm_residual_partial_rmsnorm, A, B, C, W)
        ms_fused = benchmark(fused_gemm_residual_partial_rms, A, B, C, W)

        print("  Timing:")
        print_benchmark_row("Separate ops (PyTorch)", ms_unfused)
        print_benchmark_row("Fused Triton epilogue", ms_fused, ms_unfused)

        # Memory analysis
        unfused_bytes, _, fused_bytes = compute_memory_bytes(M, N, K)
        reduction_pct = (1 - fused_bytes / unfused_bytes) * 100
        print(f"  Memory traffic: {unfused_bytes/1e6:.0f} MB → {fused_bytes/1e6:.0f} MB ({reduction_pct:.0f}% saved)")

    # ==================================================================
    # Part B: Full pattern — 3-way comparison
    # ==================================================================
    # Compares the COMPLETE GEMM-Residual-RMSNorm-GEMM sequence:
    #
    #   1. Separate PyTorch ops  — what framework code looks like
    #        h = mm(A, B0)       ← cuBLAS GEMM, writes h to HBM
    #        h = h + C           ← reads h, reads C, writes h
    #        rstd = rsqrt(...)   ← reads h, writes rstd
    #        h_norm = h*rstd*W   ← reads h, reads rstd, reads W, writes h_norm
    #        y = mm(h_norm, B1)  ← cuBLAS GEMM, reads h_norm, writes y
    #        Total: 5+ kernel launches, h read/written ~4 times
    #
    #   2. torch.compile         — compiler fuses elementwise ops
    #        May fuse (add + rsqrt + scale) into 1 kernel, but the GEMMs
    #        remain opaque cuBLAS calls with materialization boundaries.
    #
    #   3. CODA (Triton fused)   — 2 fused GEMMs + 1 tiny reduce
    #        GEMM1 epilogue: computes h, adds C, computes partial RMS,
    #                        multiplies by W — all before writing to HBM
    #        Tiny reduce: combines tile partials → per-row rstd
    #        GEMM2 epilogue: computes y, multiplies by rstd in registers
    #        Total: 3 kernel launches, h never re-read from HBM

    print_header("Part B: Full GEMM-Residual-RMSNorm-GEMM (4-way comparison)")
    print()
    print("  Note: CODA reorders BF16 operations (applying RMSNorm scale after GEMM2")
    print("  instead of before), so small numerical differences vs the unfused path are")
    print("  expected. Part C quantifies this — CODA typically has LOWER error vs FP32.")

    results = []

    for M, N, K in [(1024, 1024, 1024), (2048, 2048, 2048), (4096, 4096, 4096)]:
        print(f"\n--- M={M}, N={N}, K={K} ---")

        A, B0, C, W = make_test_tensors(M, N, K, dtype=dtype, device=device)
        B1 = torch.randn(N, N, dtype=dtype, device=device)

        # Correctness (CODA vs separate ops)
        ref_h, ref_y, _ = separate_ops_gemm_residual_rmsnorm_gemm(A, B0, C, W, B1)
        test_h, test_y, _ = coda_gemm_residual_rmsnorm_gemm(A, B0, C, W, B1)

        print("  Accuracy (CODA vs separate ops):")
        check_accuracy(
            [ref_h, ref_y],
            [test_h, test_y],
            names=["h (residual stream)", "y (final output)"],
            atol=3.0, rtol=5e-3,
        )

        # Warm up torch.compile and hybrid
        _ = compiled_gemm_residual_rmsnorm_gemm(A, B0, C, W, B1)
        _ = hybrid_gemm_residual_rmsnorm_gemm(A, B0, C, W, B1)

        # Benchmark all four
        ms_separate = benchmark(separate_ops_gemm_residual_rmsnorm_gemm, A, B0, C, W, B1)
        ms_compiled = benchmark(compiled_gemm_residual_rmsnorm_gemm, A, B0, C, W, B1)
        ms_coda = benchmark(coda_gemm_residual_rmsnorm_gemm, A, B0, C, W, B1)
        ms_hybrid = benchmark(hybrid_gemm_residual_rmsnorm_gemm, A, B0, C, W, B1)

        print("  Timing:")
        print_benchmark_row("1. Separate PyTorch ops", ms_separate)
        print_benchmark_row("2. torch.compile", ms_compiled, ms_separate)
        print_benchmark_row("3. CODA (fused Triton)", ms_coda, ms_separate)
        print_benchmark_row("4. Hybrid (cuBLAS + Triton epilogue)", ms_hybrid, ms_separate)

        results.append((M, N, K, ms_separate, ms_compiled, ms_coda, ms_hybrid))

    # Summary table
    print_header("Summary: Speedup over Separate PyTorch Ops")
    print(f"  {'Shape':>20s}  {'Separate':>10s}  {'Compiled':>10s}  {'CODA':>10s}  {'Hybrid':>10s}  {'Compiled':>10s}  {'CODA':>10s}  {'Hybrid':>10s}")
    print(f"  {'':>20s}  {'(ms)':>10s}  {'(ms)':>10s}  {'(ms)':>10s}  {'(ms)':>10s}  {'speedup':>10s}  {'speedup':>10s}  {'speedup':>10s}")
    print(f"  {'-'*20}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*10}")
    for M, N, K, ms_sep, ms_comp, ms_coda, ms_hyb in results:
        shape = f"{M}x{N}x{K}"
        sp_comp = ms_sep / ms_comp
        sp_coda = ms_sep / ms_coda
        sp_hyb = ms_sep / ms_hyb
        print(f"  {shape:>20s}  {ms_sep:10.3f}  {ms_comp:10.3f}  {ms_coda:10.3f}  {ms_hyb:10.3f}  {sp_comp:9.2f}x  {sp_coda:9.2f}x  {sp_hyb:9.2f}x")

    print()
    print("  Note on Hybrid (option 4): it is typically slower than torch.compile because")
    print("  the epilogue kernels must re-read the GEMM output from HBM. They cannot access")
    print("  cuBLAS's register-resident accumulator. This validates CODA's core argument:")
    print("  the win comes from operating on data in registers, not just reducing kernel count.")

    # ==================================================================
    # Part C: Numerical accuracy (reproduces Figure 6 idea from paper)
    # ==================================================================
    # The CODA reparameterization keeps more computation in FP32 registers
    # (the epilogue operates on the FP32 accumulator before casting to BF16).
    # The unfused path casts to BF16 between each op, accumulating rounding error.

    print_header("Part C: Numerical Accuracy (BF16 error vs FP32 reference)")

    M, N, K = 2048, 2048, 2048
    A, B0, C, W = make_test_tensors(M, N, K, dtype=dtype, device=device)
    B1 = torch.randn(N, N, dtype=dtype, device=device)

    # FP32 ground truth
    _, ref_y_f32, _ = separate_ops_gemm_residual_rmsnorm_gemm(
        A.float(), B0.float(), C.float(), W.float(), B1.float()
    )

    # BF16 paths
    _, y_separate, _ = separate_ops_gemm_residual_rmsnorm_gemm(A, B0, C, W, B1)
    _, y_coda, _ = coda_gemm_residual_rmsnorm_gemm(A, B0, C, W, B1)

    err_separate = (y_separate.float() - ref_y_f32).abs().mean().item()
    err_coda = (y_coda.float() - ref_y_f32).abs().mean().item()
    ref_scale = ref_y_f32.abs().mean().item()

    print(f"  Reference scale (mean |y_fp32|): {ref_scale:.4f}")
    print(f"  Mean absolute error vs FP32:")
    print(f"    Separate BF16 ops:   {err_separate:.6f}  (relative: {err_separate/ref_scale:.4%})")
    print(f"    CODA fused BF16:     {err_coda:.6f}  (relative: {err_coda/ref_scale:.4%})")
    ratio = err_coda / err_separate
    print(f"    Error ratio (CODA / separate): {ratio:.3f}")
    if ratio < 1.0:
        print(f"    → CODA has {(1-ratio)*100:.0f}% LOWER error (fewer BF16 round trips)")
    else:
        print(f"    → CODA has {(ratio-1)*100:.0f}% higher error")

    # ==================================================================
    # Part D: What's happening under the hood (educational)
    # ==================================================================
    print_header("Part D: Why Fusion Helps — Memory Traffic Analysis")
    print()
    print("  Theoretical HBM bytes for the GEMM1 epilogue ops (GEMM2 is the same")
    print("  in all paths, so it is excluded). Validate with: ncu --metrics")
    print("  dram__bytes_read.sum,dram__bytes_write.sum python demo1_gemm_residual_rms.py")
    print()
    print("  UNFUSED (10+ kernels):          COMPILED (4 kernels):           CODA (3 kernels):")
    print("  ──────────────────────          ─────────────────────           ──────────────────")
    print("  GEMM:  read A,B → write h      GEMM: read A,B → write h       GEMM1+epilogue:")
    print("  Add:   read h,C → write h      Fused: read h,C,W              read A,B,C,W")
    print("  RMS:   read h   → write rstd          → write h_norm          → write D,S,O")
    print("  Scale: read h,W → write h_norm (resid+RMS in one kernel,      (epilogue runs on FP32")
    print("  + type casts, copies            but h still re-read from        accumulator in regs —")
    print("                                  HBM after cuBLAS writes it)     h never hits HBM)")
    print("  h read from HBM: 3×            h read from HBM: 1×            h read from HBM: 0×")
    print()
    for M, N, K in [(2048, 2048, 2048), (4096, 4096, 4096)]:
        unfused_bytes, compiled_bytes, fused_bytes = compute_memory_bytes(M, N, K)
        print(f"  M=N=K={M}: unfused {unfused_bytes/1e6:.0f} MB, "
              f"compiled {compiled_bytes/1e6:.0f} MB ({(1-compiled_bytes/unfused_bytes)*100:.0f}% less), "
              f"CODA {fused_bytes/1e6:.0f} MB ({(1-fused_bytes/unfused_bytes)*100:.0f}% less)")


def run_profiling():
    """Part E: CUDA kernel profiling — shows actual kernel launches and GPU time."""
    torch.manual_seed(42)
    device = "cuda"
    dtype = torch.bfloat16

    print_header("Part E: CUDA Kernel Profiling (actual kernel launches & GPU time)")
    get_gpu_info()

    M, N, K = 2048, 2048, 2048
    A, B0, C, W = make_test_tensors(M, N, K, dtype=dtype, device=device)
    B1 = torch.randn(N, N, dtype=dtype, device=device)

    # Warm up torch.compile, Triton autotune, and hybrid
    _ = compiled_gemm_residual_rmsnorm_gemm(A, B0, C, W, B1)
    _ = coda_gemm_residual_rmsnorm_gemm(A, B0, C, W, B1)
    _ = hybrid_gemm_residual_rmsnorm_gemm(A, B0, C, W, B1)

    print(f"\n  Shape: M={M}, N={N}, K={K}")
    print(f"  This profiles the FULL GEMM-Residual-RMSNorm-GEMM pattern.")
    print(f"  Watch the kernel count: unfused launches 10+ kernels,")
    print(f"  CODA launches only 3 (2 fused GEMMs + 1 tiny reduce).")
    print(f"  Hybrid uses cuBLAS GEMMs + Triton epilogue-only kernels.")

    fns_and_labels = [
        (lambda: separate_ops_gemm_residual_rmsnorm_gemm(A, B0, C, W, B1),
         "1. Separate PyTorch ops"),
        (lambda: compiled_gemm_residual_rmsnorm_gemm(A, B0, C, W, B1),
         "2. torch.compile"),
        (lambda: coda_gemm_residual_rmsnorm_gemm(A, B0, C, W, B1),
         "3. CODA (fused Triton)"),
        (lambda: hybrid_gemm_residual_rmsnorm_gemm(A, B0, C, W, B1),
         "4. Hybrid (cuBLAS + Triton epilogue)"),
    ]

    compare_profiles(fns_and_labels)

    # Export Chrome traces
    print_header("Chrome Traces (open in chrome://tracing or ui.perfetto.dev)")
    export_chrome_traces(fns_and_labels, trace_dir="traces")

    # Memory timelines
    print_header("Memory Timelines (interactive GPU memory-over-time charts)")
    print("  Shows per-tensor allocations over time for each approach.")
    export_memory_timelines(fns_and_labels, trace_dir="traces")


if __name__ == "__main__":
    run_demo()
    run_profiling()
