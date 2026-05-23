"""Shared utilities for CODA Ampere demos."""

import torch
import triton


def make_test_tensors(
    M: int,
    N: int,
    K: int,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    """Create random tensors for GEMM + residual + RMSNorm testing.

    Returns:
        A: (M, K) input activation
        B: (K, N) weight matrix
        C: (M, N) residual stream
        W: (N,)   RMSNorm weight (gamma)
    """
    A = torch.randn(M, K, dtype=dtype, device=device)
    B = torch.randn(K, N, dtype=dtype, device=device)
    C = torch.randn(M, N, dtype=dtype, device=device)
    W = torch.ones(N, dtype=dtype, device=device) + 0.1 * torch.randn(N, dtype=dtype, device=device)
    return A, B, C, W


def benchmark(fn, *args, warmup=25, rep=100, **kwargs):
    """Benchmark a function using Triton's do_bench. Returns median ms."""
    ms = triton.testing.do_bench(lambda: fn(*args, **kwargs), warmup=warmup, rep=rep)
    return ms


def check_accuracy(ref_outputs, test_outputs, names=None, atol=1e-2, rtol=1e-2):
    """Compare reference and test outputs, print max errors."""
    if names is None:
        names = [f"output_{i}" for i in range(len(ref_outputs))]

    all_pass = True
    for name, ref, test in zip(names, ref_outputs, test_outputs):
        ref_f = ref.float()
        test_f = test.float()
        abs_err = (ref_f - test_f).abs().max().item()
        rel_err = (abs_err / (ref_f.abs().max().item() + 1e-12))
        passed = torch.allclose(ref_f, test_f, atol=atol, rtol=rtol)
        status = "PASS" if passed else "FAIL"
        print(f"  {name:20s}: abs_err={abs_err:.2e}, rel_err={rel_err:.2e} [{status}]")
        if not passed:
            all_pass = False
    return all_pass


def compute_memory_bytes(M, N, K, element_bytes=2):
    """Compute theoretical memory traffic for fused vs unfused patterns.

    Returns (unfused_bytes, fused_bytes) for the GEMM-Residual-RMSNorm-GEMM pattern.
    """
    # Unfused: 4 separate kernels
    # GEMM1: read A(M,K) + B(K,N), write h(M,N)
    gemm1_read = (M * K + K * N) * element_bytes
    gemm1_write = M * N * element_bytes
    # Residual: read h(M,N) + z(M,N), write h(M,N)
    residual_read = 2 * M * N * element_bytes
    residual_write = M * N * element_bytes
    # RMSNorm: read h(M,N) + gamma(N), write h_norm(M,N) + rstd(M)
    rmsnorm_read = M * N * element_bytes + N * element_bytes
    rmsnorm_write = M * N * element_bytes + M * 4  # rstd is fp32
    # GEMM2: read h_norm(M,N) + W1(N,?), write y(M,?)
    # (not counted here — GEMM2 is the same in both paths)

    unfused = gemm1_read + gemm1_write + residual_read + residual_write + rmsnorm_read + rmsnorm_write

    # Fused: GEMM1 epilogue does residual + partial RMS + weight scale in one pass
    # Read A(M,K) + B(K,N) + C(M,N) + W(N)
    # Write D(M,N) + O(M,N) + S(M, num_blocks) [tiny]
    fused_read = (M * K + K * N + M * N) * element_bytes + N * element_bytes
    fused_write = 2 * M * N * element_bytes + M * 4  # S partials negligible

    return unfused, fused_read + fused_write


def print_header(title: str):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


def print_benchmark_row(label: str, ms: float, baseline_ms: float = None):
    if baseline_ms is not None:
        speedup = baseline_ms / ms
        print(f"  {label:40s}: {ms:8.3f} ms  ({speedup:.2f}x)")
    else:
        print(f"  {label:40s}: {ms:8.3f} ms")
