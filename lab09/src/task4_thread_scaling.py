import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from task2_latency_percentiles import FashionCNN


def main():
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    seed = 42
    warmup = 10
    reps = 100
    max_threads = os.cpu_count() or 8
    raw_counts = [1, 2, 4, 8, max_threads]
    thread_counts = []
    for t in raw_counts:
        if t not in thread_counts:
            thread_counts.append(t)

    torch.manual_seed(seed)
    np.random.seed(seed)

    model = FashionCNN().to("cpu")
    ckpt = "models/fashion_cnn.pt"
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()

    x = torch.randn(1, 1, 28, 28, device="cpu")
    base_time_ms = None
    rows = []

    with torch.no_grad():
        for t in thread_counts:
            torch.set_num_threads(t)
            for _ in range(warmup):
                _ = model(x)

            times_ms = []
            for _ in range(reps):
                t0 = time.perf_counter()
                _ = model(x)
                t1 = time.perf_counter()
                times_ms.append((t1 - t0) * 1000.0)

            mean_ms = float(np.mean(times_ms))
            p50_ms = float(np.percentile(times_ms, 50))
            if base_time_ms is None:
                base_time_ms = mean_ms
            speedup = base_time_ms / mean_ms
            rows.append({
                "Threads": t,
                "Mean_Latency_ms": round(mean_ms, 4),
                "p50_Latency_ms": round(p50_ms, 4),
                "Speedup": round(speedup, 3),
                "Ideal_Linear_Speedup": float(t),
            })

    df = pd.DataFrame(rows)
    print(f"=== Task 4: CPU Thread Scaling (detected os.cpu_count()={max_threads}) ===")
    print(df.to_string(index=False))
    df.to_csv("outputs/task4_thread_scaling.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(df["Threads"], df["Speedup"], marker="o", linewidth=2, label="Measured Speedup")
    ax.plot(df["Threads"], df["Ideal_Linear_Speedup"], linestyle="--", marker="s", label="Ideal Linear Speedup")
    ax.set_xlabel("CPU Thread Count")
    ax.set_ylabel("Speedup (vs. 1 Thread)")
    ax.set_title("CPU Thread Scaling vs. Ideal Linear Speedup")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("outputs/task4_thread_scaling.png", dpi=150)
    print("Saved: outputs/task4_thread_scaling.csv & outputs/task4_thread_scaling.png")


if __name__ == "__main__":
    main()