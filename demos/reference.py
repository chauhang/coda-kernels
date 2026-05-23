"""Unfused PyTorch baselines for GEMM + Residual + RMSNorm.

Provides three levels of "unfused" to compare against:
  1. Fully separate ops (worst case — what framework code typically looks like)
  2. torch.compile'd version (what a compiler can do automatically)
  3. The fused Triton kernel (CODA approach)

These match the reference implementations in kernels/refs/gpt.py.
"""

import torch
import triton


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

def rmsnorm_fwd(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6):
    """Standalone RMSNorm: reads x from memory, writes normalized x back."""
    x_fp32 = x.float()
    rstd = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_fp32 * rstd * weight.float().unsqueeze(0)).to(x.dtype), rstd.squeeze(-1)


# ---------------------------------------------------------------------------
# Level 1: Fully separate PyTorch ops (the "standard" Transformer path)
# ---------------------------------------------------------------------------

def separate_ops_gemm_residual_rmsnorm_gemm(
    A: torch.Tensor,
    B0: torch.Tensor,
    C: torch.Tensor,
    W: torch.Tensor,
    B1: torch.Tensor,
    eps: float = 1e-6,
):
    """What a typical PyTorch Transformer does: 5 separate kernel launches.

    Kernel 1: h = A @ B0                      (GEMM — cuBLAS)
    Kernel 2: h = h + C                       (elementwise add)
    Kernel 3: rstd = rsqrt(mean(h^2) + eps)   (reduction)
    Kernel 4: h_norm = h * rstd * W           (elementwise scale)
    Kernel 5: y = h_norm @ B1                  (GEMM — cuBLAS)

    Each kernel reads/writes the full (M, N) activation tensor from/to HBM.
    """
    # Kernel 1: GEMM
    h = torch.mm(A, B0)
    # Kernel 2: residual add
    h = h + C
    # Kernel 3+4: RMSNorm (two fused elementwise ops, but still reads h from HBM)
    h_fp32 = h.float()
    rstd = torch.rsqrt(h_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
    h_norm = (h_fp32 * rstd * W.float().unsqueeze(0)).to(A.dtype)
    # Kernel 5: second GEMM
    y = torch.mm(h_norm, B1)
    return h.to(A.dtype), y, rstd.squeeze(-1)


# ---------------------------------------------------------------------------
# Level 2: torch.compile (let the compiler try to fuse)
# ---------------------------------------------------------------------------

@torch.compile(fullgraph=True, dynamic=False)
def compiled_gemm_residual_rmsnorm_gemm(
    A: torch.Tensor,
    B0: torch.Tensor,
    C: torch.Tensor,
    W: torch.Tensor,
    B1: torch.Tensor,
    eps: float = 1e-6,
):
    """Same computation, but with torch.compile.

    The compiler may fuse some elementwise ops (residual + norm scaling),
    but it cannot fuse them into the GEMM epilogue — the GEMM is a cuBLAS
    call that the compiler treats as opaque.
    """
    h = torch.mm(A, B0)
    h = h + C
    h_fp32 = h.float()
    rstd = torch.rsqrt(h_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
    h_norm = (h_fp32 * rstd * W.float().unsqueeze(0)).to(A.dtype)
    y = torch.mm(h_norm, B1)
    return h.to(A.dtype), y, rstd.squeeze(-1)


# ---------------------------------------------------------------------------
# Partial-reduction reference (for kernel-level accuracy comparison)
# ---------------------------------------------------------------------------

def unfused_gemm_residual_partial_rmsnorm(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    W: torch.Tensor,
    block_size: int = 128,
):
    """Unfused baseline matching CODA's K0 pattern (GEMM1 epilogue only).

    1. GEMM + residual: D = A @ B + C
    2. Partial RMS: S = mean(D^2, blocks)
    3. Weight scale: O = D * W

    Returns (D, S, O).
    """
    D = torch.addmm(C.float(), A.float(), B.float()).to(A.dtype)
    D_fp32 = D.float()
    N = D.shape[1]
    num_blocks = triton.cdiv(N, block_size)
    S = torch.zeros(D.shape[0], num_blocks, dtype=torch.float32, device=D.device)
    for i in range(num_blocks):
        start = i * block_size
        end = min(start + block_size, N)
        S[:, i] = D_fp32[:, start:end].pow(2).mean(dim=-1)
    O = (D_fp32 * W.float().unsqueeze(0)).to(A.dtype)
    return D, S, O


def compute_rstd_from_partials(S: torch.Tensor, eps: float = 1e-6):
    """Auxiliary kernel: reduce partial mean-of-squares → rstd."""
    return torch.rsqrt(S.mean(dim=-1) + eps)
