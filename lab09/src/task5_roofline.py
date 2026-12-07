import os
import platform
import subprocess
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch


def get_mac_cpu_info() -> str:
    try:
        brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        return brand or platform.processor()
    except Exception:
        return f"{platform.system()} {platform.machine()}"


def time_matmul(n: int, warmup: int = 10, reps: int = 30) -> float:
    a = torch.randn(n, n, dtype=torch.float32, device="cpu")
    b = torch.randn(n, n, dtype=torch.float32, device="cpu")
    for _ in range(warmup):
        _ = torch.matmul(a, b)

    times_s = []
    for _ in range(reps):
        t0 = time.perf_counter()
        _ = torch.matmul(a, b)
        t1 = time.perf_counter()
        times_s.append(t1 - t0)
    return float(np.median(times_s))


def time_elemwise_add(num_elems: int, warmup: int = 10, reps: int = 50) -> float:
    x = torch.randn(num_elems, dtype=torch.float32, device="cpu")
    y = torch.randn(num_elems, dtype=torch.float32, device="cpu")
    for _ in range(warmup):
        _ = x + y

    times_s = []
    for _ in range(reps):
        t0 = time.perf_counter()
        _ = x + y
        t1 = time.perf_counter()
        times_s.append(t1 - t0)
    return float(np.median(times_s))


def main():
    os.makedirs("outputs", exist_ok=True)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(4)

    cpu_model = get_mac_cpu_info()
    # Published reference approximations for Apple M2 (GB/s memory bandwidth, GFLOP/s FP32 peak)
    peak_bw_gb_s = 100.0
    peak_gflops = 1900.0

    sizes = [128, 256, 512, 1024, 2048]
    mm_rows = []
    for n in sizes:
        dt = time_matmul(n)
        flops = 2.0 * (n ** 3)
        achieved_flops = flops / dt
        achieved_gflops = achieved_flops / 1e9
        # Arithmetic intensity for square matmul ~ 2*n^3 / (3 * 4 * n^2) = n / 6 FLOPs/byte
        ai_flops_per_byte = (2.0 * (n ** 3)) / (3.0 * 4.0 * (n ** 2))
        ridge_ai = peak_gflops / peak_bw_gb_s
        bound = "Compute-bound" if ai_flops_per_byte >= ridge_ai else "Memory/Cache-bound"
        mm_rows.append({
            "Workload": f"MatMul_{n}x{n}",
            "n": n,
            "Median_Time_ms": round(dt * 1000.0, 4),
            "Achieved_FLOP_per_s": f"{achieved_flops:.3e}",
            "Achieved_GFLOP_s": round(achieved_gflops, 2),
            "Arithmetic_Intensity_FLOP_B": round(ai_flops_per_byte, 2),
            "Classification": bound,
        })

    df_mm = pd.DataFrame(mm_rows)

    # Element-wise add across varying sizes
    add_sizes = [1_000_000, 10_000_000, 33_554_432]  # up to ~128 MB working set
    add_rows = []
    for elems in add_sizes:
        dt = time_elemwise_add(elems)
        bytes_moved = 3.0 * 4.0 * elems
        bw_bps = bytes_moved / dt
        bw_gb_s = bw_bps / 1e9
        add_rows.append({
            "Workload": f"ElemwiseAdd_{elems}",
            "Elements_N": elems,
            "Bytes_Moved_3x4xN": int(bytes_moved),
            "Median_Time_ms": round(dt * 1000.0, 4),
            "Achieved_BW_Bytes_per_s": f"{bw_bps:.3e}",
            "Achieved_GB_s": round(bw_gb_s, 2),
            "Classification": "Memory-bound",
        })

    df_add = pd.DataFrame(add_rows)

    print(f"=== Task 5: Roofline-Style Experiment (CPU: {cpu_model}, Ref BW={peak_bw_gb_s} GB/s, Ref Peak={peak_gflops} GFLOP/s) ===")
    print("\n--- Matrix Multiplications ---")
    print(df_mm.to_string(index=False))
    print("\n--- Element-wise Add ---")
    print(df_add.to_string(index=False))

    df_mm.to_csv("outputs/task5_roofline_matmul.csv", index=False)
    df_add.to_csv("outputs/task5_roofline_add.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.3))
    ax1.plot(df_mm["n"], df_mm["Achieved_GFLOP_s"], marker="o", linewidth=2)
    ax1.set_xlabel("Matrix Dimension n")
    ax1.set_ylabel("Achieved GFLOP/s (2*n^3 / time)")
    ax1.set_title("MatMul Throughput vs. Matrix Size")
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2.plot(df_add["Elements_N"], df_add["Achieved_GB_s"], marker="s", linewidth=2)
    ax2.axhline(peak_bw_gb_s, linestyle="--", label=f"Ref Peak BW (~{peak_bw_gb_s} GB/s)")
    ax2.set_xlabel("Number of Elements N")
    ax2.set_ylabel("Achieved Bandwidth (GB/s)")
    ax2.set_title("Element-wise Add Bandwidth (3*4*N / time)")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig("outputs/task5_roofline.png", dpi=150)
    print("\nSaved: outputs/task5_roofline_matmul.csv, outputs/task5_roofline_add.csv & outputs/task5_roofline.png")


if __name__ == "__main__":
    main()