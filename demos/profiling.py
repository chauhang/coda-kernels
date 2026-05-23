"""Profiling utilities for CODA demos.

Shows actual CUDA kernel launches, GPU time, and memory throughput
using torch.profiler and torch.cuda.Event.
"""

import os
import torch
from torch.profiler import profile, ProfilerActivity
from contextlib import contextmanager


def profile_kernels(fn, *args, label="", n_iter=10, **kwargs):
    """Profile a function and print CUDA kernel execution details.

    Shows:
      - Number of CUDA kernel launches (per iteration, averaged over n_iter)
      - Each kernel's name, GPU time, and call count
      - Total GPU time
    """
    # Warmup
    for _ in range(5):
        fn(*args, **kwargs)
    torch.cuda.synchronize()

    with profile(
        activities=[ProfilerActivity.CUDA],
        record_shapes=True,
    ) as prof:
        for _ in range(n_iter):
            fn(*args, **kwargs)
        torch.cuda.synchronize()

    events = prof.key_averages()

    # Filter to CUDA kernels only (exclude CPU ops)
    cuda_events = [e for e in events if e.device_time_total > 0]
    cuda_events.sort(key=lambda e: -e.device_time_total)

    total_gpu_us = sum(e.device_time_total for e in cuda_events) / n_iter
    total_launches = sum(e.count for e in cuda_events) // n_iter

    print(f"\n  [{label}]")
    print(f"  Total CUDA kernels launched: {total_launches}")
    print(f"  Total GPU time: {total_gpu_us:.0f} us ({total_gpu_us/1000:.3f} ms)")
    print(f"  {'Kernel':60s} {'Calls':>6s} {'GPU time':>10s} {'% total':>8s}")
    print(f"  {'-'*60} {'-'*6} {'-'*10} {'-'*8}")

    for e in cuda_events[:15]:  # top 15
        avg_time = e.device_time_total / n_iter
        avg_count = e.count // n_iter
        pct = avg_time / total_gpu_us * 100 if total_gpu_us > 0 else 0
        name = e.key[:58]
        print(f"  {name:60s} {avg_count:6d} {avg_time:8.0f} us {pct:7.1f}%")

    return total_launches, total_gpu_us


def compare_profiles(fns_and_labels, *shared_args, **shared_kwargs):
    """Profile multiple functions and show side-by-side comparison.

    Args:
        fns_and_labels: list of (fn, label) tuples
        *shared_args: arguments passed to each fn
    """
    results = []
    for fn, label in fns_and_labels:
        torch.cuda.empty_cache()
        launches, gpu_us = profile_kernels(fn, *shared_args, label=label, **shared_kwargs)
        results.append((label, launches, gpu_us))

    print(f"\n  {'='*70}")
    print(f"  COMPARISON SUMMARY")
    print(f"  {'='*70}")
    print(f"  {'Method':40s} {'Kernels':>8s} {'GPU time':>10s} {'Speedup':>8s}")
    print(f"  {'-'*40} {'-'*8} {'-'*10} {'-'*8}")

    baseline_us = results[0][2] if results else 1
    for label, launches, gpu_us in results:
        speedup = baseline_us / gpu_us if gpu_us > 0 else 0
        print(f"  {label:40s} {launches:8d} {gpu_us:8.0f} us {speedup:7.2f}x")

    return results


@contextmanager
def cuda_timer(label=""):
    """Context manager that times a block using CUDA events (most accurate)."""
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    yield
    end.record()
    torch.cuda.synchronize()
    elapsed_ms = start.elapsed_time(end)
    print(f"  {label:40s}: {elapsed_ms:.3f} ms")


def profile_memory_traffic(fn, *args, label="", **kwargs):
    """Estimate actual memory throughput by measuring time and knowing data sizes.

    This uses CUDA events for accurate timing and reports achieved bandwidth.
    Compare against peak bandwidth to see how memory-bound the kernel is.
    """
    props = torch.cuda.get_device_properties(0)
    peak_bw_gbps = 2.0 * props.memory_clock_rate * (props.memory_bus_width / 8) / 1e6

    for _ in range(5):
        fn(*args, **kwargs)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    n_iter = 20
    torch.cuda.synchronize()
    start.record()
    for _ in range(n_iter):
        fn(*args, **kwargs)
    end.record()
    torch.cuda.synchronize()

    elapsed_ms = start.elapsed_time(end) / n_iter

    print(f"\n  [{label}]")
    print(f"  Avg time: {elapsed_ms:.3f} ms")
    print(f"  Peak memory bandwidth: {peak_bw_gbps:.0f} GB/s")

    return elapsed_ms


def get_gpu_info():
    """Print GPU info relevant to understanding profiling results."""
    props = torch.cuda.get_device_properties(0)
    peak_bw_gbps = 2.0 * props.memory_clock_rate * (props.memory_bus_width / 8) / 1e6
    print(f"  GPU: {props.name}")
    print(f"  SMs: {props.multi_processor_count}")
    print(f"  VRAM: {props.total_memory / 1e9:.1f} GB")
    print(f"  Peak memory bandwidth: {peak_bw_gbps:.0f} GB/s")
    print(f"  Compute capability: {props.major}.{props.minor}")


def export_memory_timelines(fns_and_labels, *shared_args, trace_dir="traces", **shared_kwargs):
    """Export memory snapshots and timelines for each function.

    Generates two artifacts per function:
    - .pickle snapshot: drag into https://pytorch.org/memory_viz for interactive explorer
    - .html timeline: self-contained memory-over-time chart (requires matplotlib)

    See: https://pytorch.org/blog/understanding-gpu-memory-1/
    """
    import warnings
    import pickle

    os.makedirs(trace_dir, exist_ok=True)

    paths = []
    for fn, label in fns_and_labels:
        for _ in range(5):
            fn(*shared_args, **shared_kwargs)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        torch.cuda.memory._record_memory_history(max_entries=100000)

        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            profile_memory=True,
            record_shapes=True,
            with_stack=True,
        ) as prof:
            fn(*shared_args, **shared_kwargs)
            torch.cuda.synchronize()

        slug = label.lower().replace(" ", "_").replace("(", "").replace(")", "")

        # Snapshot for pytorch.org/memory_viz
        snapshot_path = os.path.join(trace_dir, f"memory_{slug}.pickle")
        snapshot = torch.cuda.memory._snapshot()
        with open(snapshot_path, "wb") as f:
            pickle.dump(snapshot, f)

        # HTML timeline
        html_path = os.path.join(trace_dir, f"memory_{slug}.html")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            try:
                prof.export_memory_timeline(html_path, device="cuda:0")
            except Exception:
                html_path = "(matplotlib not available)"

        torch.cuda.memory._record_memory_history(enabled=None)

        paths.append((label, html_path))
        print(f"  {label:40s} → {html_path}")
        print(f"  {'':40s}   {snapshot_path} (drag into pytorch.org/memory_viz)")

    return paths


def export_chrome_traces(fns_and_labels, *shared_args, trace_dir="traces", **shared_kwargs):
    """Profile each function and export Chrome trace JSON files.

    Open the traces in chrome://tracing or https://ui.perfetto.dev
    """
    os.makedirs(trace_dir, exist_ok=True)

    paths = []
    for fn, label in fns_and_labels:
        for _ in range(10):
            fn(*shared_args, **shared_kwargs)
        torch.cuda.synchronize()

        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=True,
            with_stack=True,
        ) as prof:
            fn(*shared_args, **shared_kwargs)
            torch.cuda.synchronize()

        slug = label.lower().replace(" ", "_").replace("(", "").replace(")", "")
        path = os.path.join(trace_dir, f"{slug}.json")
        prof.export_chrome_trace(path)
        paths.append((label, path))
        print(f"  {label:40s} → {path}")

    print(f"\n  Open in browser: chrome://tracing  or  https://ui.perfetto.dev")
    return paths
