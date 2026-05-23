"""Demo 4: Fused GEMM + Cross-Entropy (Online Softmax in GEMM Epilogue)

Demonstrates Section 3.2.3 of the CODA paper: fusing the LM head GEMM with
cross-entropy loss using online softmax statistics computed in the GEMM epilogue.

The unfused path:
  logits = x @ W_lm              # GEMM — writes full (M, V) logits to HBM
  loss = cross_entropy(logits)   # reads logits back from HBM

The fused path:
  # GEMM epilogue: per output tile, compute partial log-sum-exp + extract target logit
  partial_lse, target_logit = fused_gemm_softmax(x, W_lm, targets)
  # Tiny auxiliary: combine partial LSE across tiles → per-sample loss
  loss = reduce_lse(partial_lse, target_logit)

The full logits tensor (batch x vocab) never exists in HBM.
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from utils import benchmark, print_header, print_benchmark_row
from profiling import compare_profiles, get_gpu_info, export_chrome_traces, export_memory_timelines


# ---------------------------------------------------------------------------
# Kernel 1: Fused GEMM + Online Softmax Epilogue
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
def fused_gemm_online_softmax_kernel(
    A_ptr, B_ptr,
    Targets_ptr,
    PartialLSE_ptr,
    TargetLogit_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_pm, stride_pn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """GEMM with online softmax epilogue.

    Per output tile (BLOCK_M x BLOCK_N):
      1. Compute GEMM tile (FP32 accumulator)
      2. Compute tile-local max and sum-of-exp (online softmax statistics)
      3. Store partial log-sum-exp per (row, N-tile)
      4. Extract target logit if the target column falls in this tile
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

    # === EPILOGUE: Online softmax statistics ===

    row_mask = offs_m < M
    col_mask = offs_n[None, :] < N

    # Mask OOB columns to -inf so they don't affect max or sum_exp
    acc_masked = tl.where(col_mask, acc, float('-inf'))

    # Per-row max over this tile's columns
    local_max = tl.max(acc_masked, axis=1)

    # sum(exp(logit - max)) for numerical stability
    exp_vals = tl.exp(acc_masked - local_max[:, None])
    exp_vals = tl.where(col_mask, exp_vals, 0.0)
    local_sum_exp = tl.sum(exp_vals, axis=1)

    # Partial log-sum-exp for this tile
    safe_sum = tl.where(local_sum_exp > 0.0, local_sum_exp, 1.0)
    local_lse = local_max + tl.log(safe_sum)
    local_lse = tl.where(local_sum_exp > 0.0, local_lse, float('-inf'))

    lse_ptrs = PartialLSE_ptr + offs_m * stride_pm + pid_n * stride_pn
    tl.store(lse_ptrs, local_lse, mask=row_mask)

    # Extract target logit if it falls in this tile's N-range
    targets = tl.load(Targets_ptr + offs_m, mask=row_mask, other=0)
    target_in_tile = (targets >= pid_n * BLOCK_N) & (targets < (pid_n + 1) * BLOCK_N)
    target_in_tile = target_in_tile & row_mask

    # Gather target logit from accumulator using one-hot mask
    target_local_col = targets - pid_n * BLOCK_N
    target_local_col = tl.where(target_in_tile, target_local_col, 0)
    one_hot = tl.arange(0, BLOCK_N)[None, :] == target_local_col[:, None]
    target_logits = tl.sum(tl.where(one_hot, acc, 0.0), axis=1)

    tl.store(TargetLogit_ptr + offs_m, target_logits, mask=target_in_tile)


# ---------------------------------------------------------------------------
# Kernel 2: Reduce partial LSE → per-sample cross-entropy loss
# ---------------------------------------------------------------------------

@triton.jit
def reduce_lse_cross_entropy_kernel(
    PartialLSE_ptr,
    TargetLogit_ptr,
    Loss_ptr,
    num_blocks,
    stride_pm, stride_pn,
    BLOCK_NB: tl.constexpr,
):
    """Reduce partial log-sum-exp across N-tiles → cross-entropy loss.

    For each row: loss = -target_logit + logsumexp(partial_lse_0, ..., partial_lse_B)
    """
    pid_m = tl.program_id(0)
    offs_nb = tl.arange(0, BLOCK_NB)

    lse_ptrs = PartialLSE_ptr + pid_m * stride_pm + offs_nb * stride_pn
    partial_lse = tl.load(lse_ptrs, mask=offs_nb < num_blocks, other=float('-inf'))

    # Global logsumexp across tiles (numerically stable)
    max_lse = tl.max(partial_lse, axis=0)
    global_lse = max_lse + tl.log(tl.sum(tl.exp(partial_lse - max_lse), axis=0))

    target_logit = tl.load(TargetLogit_ptr + pid_m)
    loss = -target_logit + global_lse
    tl.store(Loss_ptr + pid_m, loss)


# ---------------------------------------------------------------------------
# Python wrappers
# ---------------------------------------------------------------------------

BLOCK_N = 128


def fused_gemm_cross_entropy(
    A: torch.Tensor,
    B: torch.Tensor,
    targets: torch.Tensor,
):
    """Fused GEMM + cross-entropy via online softmax in the GEMM epilogue.

    Returns per-sample loss (M,).
    The full logits tensor (M, N) is never materialized.
    """
    M, K = A.shape
    _, N = B.shape

    num_blocks = triton.cdiv(N, BLOCK_N)
    partial_lse = torch.full((M, num_blocks), float('-inf'),
                             dtype=torch.float32, device=A.device)
    target_logit = torch.zeros(M, dtype=torch.float32, device=A.device)

    grid = lambda META: (triton.cdiv(M, META['BLOCK_M']), num_blocks)

    fused_gemm_online_softmax_kernel[grid](
        A, B, targets,
        partial_lse, target_logit,
        M, N, K,
        A.stride(0), A.stride(1),
        B.stride(0), B.stride(1),
        partial_lse.stride(0), partial_lse.stride(1),
        BLOCK_N=BLOCK_N,
    )

    loss = torch.empty(M, dtype=torch.float32, device=A.device)
    BLOCK_NB = triton.next_power_of_2(num_blocks)

    reduce_lse_cross_entropy_kernel[(M,)](
        partial_lse, target_logit, loss,
        num_blocks,
        partial_lse.stride(0), partial_lse.stride(1),
        BLOCK_NB=BLOCK_NB,
    )

    return loss


# ---------------------------------------------------------------------------
# Reference implementations
# ---------------------------------------------------------------------------

def separate_ops_cross_entropy(A, B, targets):
    """Unfused: GEMM + F.cross_entropy as separate ops."""
    logits = torch.mm(A, B)
    loss = F.cross_entropy(logits.float(), targets, reduction='none')
    return loss


@torch.compile(fullgraph=True, dynamic=False)
def compiled_cross_entropy(A, B, targets):
    """torch.compile'd version — compiler can't fuse across the cuBLAS GEMM boundary."""
    logits = torch.mm(A, B)
    loss = F.cross_entropy(logits.float(), targets, reduction='none')
    return loss


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def check_loss_accuracy(ref_loss, test_loss, label, atol=2.0, rtol=1e-2):
    """Compare per-sample loss values.

    The fused path computes softmax on the FP32 GEMM accumulator directly.
    The unfused path casts BF16 logits to FP32, so BF16 rounding introduces
    small differences. atol=2.0 accounts for this (individual logit errors
    of ~1 unit are expected from the BF16 round trip).
    """
    abs_err = (ref_loss.float() - test_loss.float()).abs().max().item()
    rel_err = abs_err / (ref_loss.float().abs().mean().item() + 1e-12)
    passed = abs_err < atol and rel_err < rtol
    status = "PASS" if passed else "FAIL"
    print(f"  {label:30s}: abs_err={abs_err:.2e}, rel_err={rel_err:.2e} [{status}]")
    return passed


def measure_peak_memory(fn, *args, **kwargs):
    """Measure peak GPU memory allocated during fn execution."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    fn(*args, **kwargs)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    return peak - baseline


def run_demo():
    torch.manual_seed(42)
    device = "cuda"
    dtype = torch.bfloat16

    print_header("Demo 4: Fused GEMM + Cross-Entropy (Online Softmax)")
    props = torch.cuda.get_device_properties(0)
    print(f"  Device: {props.name}")
    print(f"  Dtype:  {dtype}")
    print()
    print("  CODA's insight: the LM head GEMM produces logits (batch x vocab),")
    print("  which the unfused path writes to HBM, then cross-entropy reads back.")
    print("  By computing online softmax statistics in the GEMM epilogue,")
    print("  the full logits tensor never needs to exist in memory.")

    # ==================================================================
    # Part A: Correctness (fused vs PyTorch F.cross_entropy)
    # ==================================================================
    print_header("Part A: Correctness (fused vs F.cross_entropy)")
    print()
    print("  Both paths compute cross-entropy from the same GEMM output.")
    print("  The fused path operates on FP32 accumulator values directly;")
    print("  the unfused path casts BF16 logits to FP32 for the softmax.")

    M, K = 2048, 4096

    for V in [8192, 32000, 65536]:
        print(f"\n--- M={M}, K={K}, V={V} ---")
        A = torch.randn(M, K, dtype=dtype, device=device)
        B = torch.randn(K, V, dtype=dtype, device=device)
        targets = torch.randint(0, V, (M,), device=device)

        ref_loss = separate_ops_cross_entropy(A, B, targets)
        test_loss = fused_gemm_cross_entropy(A, B, targets)

        check_loss_accuracy(ref_loss, test_loss, "per-sample loss")

        ref_mean = ref_loss.mean().item()
        test_mean = test_loss.mean().item()
        print(f"  Mean loss: unfused={ref_mean:.4f}, fused={test_mean:.4f}")

    # ==================================================================
    # Part B: Vocab size scaling
    # ==================================================================
    print_header("Part B: Vocab Size Scaling")
    print()
    print("  As vocab grows, the logits tensor (M x V) grows linearly.")
    print("  The unfused path pays for writing and reading it from HBM.")
    print("  The fused path stores only partial LSE (M x num_tiles), which is tiny.")

    M, K = 2048, 4096
    results = []

    for V in [8192, 16384, 32000, 65536]:
        A = torch.randn(M, K, dtype=dtype, device=device)
        B = torch.randn(K, V, dtype=dtype, device=device)
        targets = torch.randint(0, V, (M,), device=device)

        # Warmup torch.compile
        _ = compiled_cross_entropy(A, B, targets)

        ms_sep = benchmark(separate_ops_cross_entropy, A, B, targets)
        ms_comp = benchmark(compiled_cross_entropy, A, B, targets)
        ms_fused = benchmark(fused_gemm_cross_entropy, A, B, targets)

        results.append((V, ms_sep, ms_comp, ms_fused))

        print(f"\n--- V={V} (logits: {M*V*2/1e6:.0f} MB BF16) ---")
        print("  Timing:")
        print_benchmark_row("1. Separate PyTorch ops", ms_sep)
        print_benchmark_row("2. torch.compile", ms_comp, ms_sep)
        print_benchmark_row("3. CODA (fused Triton)", ms_fused, ms_sep)

    # Summary table
    print_header("Summary: Speedup over Separate PyTorch Ops")
    print(f"  {'Vocab':>8s}  {'Logits':>10s}  {'Separate':>10s}  {'Compiled':>10s}  {'Fused':>10s}  {'Compiled':>10s}  {'Fused':>10s}")
    print(f"  {'':>8s}  {'(MB)':>10s}  {'(ms)':>10s}  {'(ms)':>10s}  {'(ms)':>10s}  {'speedup':>10s}  {'speedup':>10s}")
    print(f"  {'-'*8}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*10}")
    for V, ms_sep, ms_comp, ms_fused in results:
        logits_mb = M * V * 2 / 1e6
        sp_comp = ms_sep / ms_comp
        sp_fused = ms_sep / ms_fused
        print(f"  {V:8d}  {logits_mb:10.0f}  {ms_sep:10.3f}  {ms_comp:10.3f}  {ms_fused:10.3f}  {sp_comp:9.2f}x  {sp_fused:9.2f}x")

    print()
    print("  Note: torch.compile may outperform the fused Triton kernel at larger vocab")
    print("  sizes because cuBLAS's hand-tuned GEMM is faster than Triton's. The GEMM")
    print("  dominates runtime (>95%), so a small GEMM throughput gap outweighs the")
    print("  savings from fusing cross-entropy into the epilogue. The primary benefit")
    print("  of fusion here is MEMORY, not speed — see Part C.")

    # ==================================================================
    # Part C: Numerical accuracy (fused vs unfused, both compared to FP32)
    # ==================================================================
    print_header("Part C: Numerical Accuracy (BF16 error vs FP32 reference)")
    print()
    print("  The fused path computes softmax directly on the FP32 GEMM accumulator.")
    print("  The unfused path writes BF16 logits, then casts back to FP32 for softmax.")
    print("  The extra BF16 round trip introduces rounding error.")

    M, K, V = 2048, 4096, 32000
    A = torch.randn(M, K, dtype=dtype, device=device)
    B = torch.randn(K, V, dtype=dtype, device=device)
    targets = torch.randint(0, V, (M,), device=device)

    # FP32 reference (no BF16 anywhere)
    A_fp32 = A.float()
    B_fp32 = B.float()
    logits_fp32 = torch.mm(A_fp32, B_fp32)
    loss_fp32 = F.cross_entropy(logits_fp32, targets, reduction='none')

    loss_unfused = separate_ops_cross_entropy(A, B, targets)
    loss_fused = fused_gemm_cross_entropy(A, B, targets)

    err_unfused = (loss_unfused.float() - loss_fp32).abs().mean().item()
    err_fused = (loss_fused.float() - loss_fp32).abs().mean().item()
    scale = loss_fp32.abs().mean().item()

    print(f"  Reference scale (mean |loss_fp32|): {scale:.4f}")
    print(f"  Mean absolute error vs FP32:")
    print(f"    Unfused BF16 path:  {err_unfused:.6f}  (relative: {err_unfused/scale*100:.4f}%)")
    print(f"    Fused BF16 path:    {err_fused:.6f}  (relative: {err_fused/scale*100:.4f}%)")
    ratio = err_fused / (err_unfused + 1e-12)
    print(f"    Error ratio (fused / unfused): {ratio:.3f}")
    if ratio < 1.0:
        print(f"    -> Fused has {(1-ratio)*100:.0f}% LOWER error (avoids BF16 logit round trip)")
    else:
        print(f"    -> Fused has {(ratio-1)*100:.0f}% higher error")

    # ==================================================================
    # Part D: Memory footprint
    # ==================================================================
    print_header("Part D: Memory Footprint (peak GPU memory for intermediate tensors)")
    print()
    print("  The unfused path allocates the full logits tensor (M x V).")
    print("  torch.compile still materializes logits (can't fuse across cuBLAS boundary).")
    print("  The CODA fused path only allocates partial LSE (M x num_tiles) + target logits (M).")

    M, K = 2048, 4096
    for V in [8192, 32000, 65536]:
        A = torch.randn(M, K, dtype=dtype, device=device)
        B = torch.randn(K, V, dtype=dtype, device=device)
        targets = torch.randint(0, V, (M,), device=device)

        # Warmup compiled path
        _ = compiled_cross_entropy(A, B, targets)

        mem_unfused = measure_peak_memory(separate_ops_cross_entropy, A, B, targets)
        mem_compiled = measure_peak_memory(compiled_cross_entropy, A, B, targets)
        mem_fused = measure_peak_memory(fused_gemm_cross_entropy, A, B, targets)

        print(f"\n  V={V}:")
        print(f"    Separate ops:     {mem_unfused/1e6:8.1f} MB")
        print(f"    torch.compile:    {mem_compiled/1e6:8.1f} MB")
        print(f"    CODA fused:       {mem_fused/1e6:8.1f} MB")
        if mem_unfused > 0:
            print(f"    Fused reduction:  {mem_unfused/mem_fused:6.0f}x vs separate ops")

    # ==================================================================
    # Part E: What's happening under the hood
    # ==================================================================
    print_header("Part E: Why Fusion Helps — Memory Traffic Analysis")
    print()
    print("  UNFUSED (GEMM + cross-entropy):         FUSED (GEMM + online softmax epilogue):")
    print("  ──────────────────────────────           ──────────────────────────────────────")
    print("  GEMM:  read x,W → write logits           GEMM+epilogue:")
    print("  CE:    read logits → compute loss           read x,W,targets")
    print("         (max, sum_exp, target gather)        epilogue: online softmax + target")
    print("         write loss                           extract on FP32 accumulator")
    print("                                              write partial_lse, target_logit")
    print("  logits read/written: 2x full tensor       Tiny reduce:")
    print("  Kernel launches: 3-4                        read partial_lse, target_logit")
    print("  Peak memory: M x V x 4 (FP32)              write loss")
    print("                                            logits tensor: NEVER MATERIALIZED")
    print("                                            Kernel launches: 2")
    print("                                            Peak memory: M x num_tiles x 4 (tiny)")
    print()
    for V in [8192, 32000, 65536]:
        num_tiles = triton.cdiv(V, BLOCK_N)
        logits_bytes = M * V * 4  # FP32
        fused_bytes = M * num_tiles * 4 + M * 4
        print(f"  V={V}: logits tensor {logits_bytes/1e6:.0f} MB vs partial stats {fused_bytes/1e6:.2f} MB "
              f"({logits_bytes/fused_bytes:.0f}x smaller)")


def run_profiling():
    """Part F: CUDA kernel profiling."""
    torch.manual_seed(42)
    device = "cuda"
    dtype = torch.bfloat16

    print_header("Part F: CUDA Kernel Profiling (actual kernel launches & GPU time)")
    get_gpu_info()

    M, K, V = 2048, 4096, 32000
    A = torch.randn(M, K, dtype=dtype, device=device)
    B = torch.randn(K, V, dtype=dtype, device=device)
    targets = torch.randint(0, V, (M,), device=device)

    print(f"\n  Shape: M={M}, K={K}, V={V}")
    print(f"  Logits tensor: {M*V*2/1e6:.0f} MB (BF16), {M*V*4/1e6:.0f} MB (FP32)")
    print(f"  This profiles the FULL GEMM + cross-entropy pattern.")
    print(f"  The fused path eliminates the logits tensor entirely.")

    # Warmup
    _ = compiled_cross_entropy(A, B, targets)
    _ = fused_gemm_cross_entropy(A, B, targets)
    for _ in range(10):
        separate_ops_cross_entropy(A, B, targets)
        fused_gemm_cross_entropy(A, B, targets)
    torch.cuda.synchronize()

    fns_and_labels = [
        (lambda: separate_ops_cross_entropy(A, B, targets), "1. Separate PyTorch ops"),
        (lambda: compiled_cross_entropy(A, B, targets), "2. torch.compile"),
        (lambda: fused_gemm_cross_entropy(A, B, targets), "3. CODA (fused Triton)"),
    ]

    compare_profiles(fns_and_labels)

    # Chrome traces
    print_header("Chrome Traces (open in chrome://tracing or ui.perfetto.dev)")
    export_chrome_traces(fns_and_labels, trace_dir="traces_demo4")

    # Memory timelines
    print_header("Memory Timelines (interactive GPU memory-over-time charts)")
    print("  Shows per-tensor allocations over time. The unfused path shows a")
    print("  large logits tensor spike; the fused path stays nearly flat.")
    export_memory_timelines(fns_and_labels, trace_dir="traces_demo4")


if __name__ == "__main__":
    run_demo()
    run_profiling()
