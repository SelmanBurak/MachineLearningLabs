import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from task2_latency_percentiles import FashionCNN


def main():
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    seed = 42
    warmup = 10
    reps = 100
    batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128]

    torch.manual_seed(seed)
    np.random.seed(seed)

    model = FashionCNN().to("cpu")
    ckpt = "models/fashion_cnn.pt"
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()

    rows = []
    with torch.no_grad():
        for bs in batch_sizes:
            x = torch.randn(bs, 1, 28, 28, device="cpu")
            for _ in range(warmup):
                _ = model(x)

            times_s = []
            for _ in range(reps):
                t0 = time.perf_counter()
                _ = model(x)
                t1 = time.perf_counter()
                times_s.append(t1 - t0)

            arr_ms = np.array(times_s) * 1000.0
            mean_batch_s = float(np.mean(times_s))
            throughput = bs / mean_batch_s
            rows.append({
                "Batch_Size": bs,
                "Batch_p50_ms": round(float(np.percentile(arr_ms, 50)), 4),
                "Batch_p95_ms": round(float(np.percentile(arr_ms, 95)), 4),
                "Mean_Batch_ms": round(mean_batch_s * 1000.0, 4),
                "Throughput_samples_per_sec": round(throughput, 1),
            })

    df = pd.DataFrame(rows)
    best_row = df.loc[df["Throughput_samples_per_sec"].idxmax()]
    print("=== Task 3: Throughput vs. Batch Size ===")
    print(df.to_string(index=False))
    print(
        f"\nPeak throughput: {best_row['Throughput_samples_per_sec']} samples/s "
        f"at batch_size={int(best_row['Batch_Size'])}."
    )
    df.to_csv("outputs/task3_batch_throughput.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(df["Batch_Size"], df["Throughput_samples_per_sec"], marker="o", linewidth=2)
    ax.set_xscale("log", base=2)
    ax.set_xticks(batch_sizes)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("Batch Size (log2 scale)")
    ax.set_ylabel("Throughput (samples / sec)")
    ax.set_title("CPU Inference Throughput vs. Batch Size")
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("outputs/task3_batch_throughput.png", dpi=150)
    print("Saved: outputs/task3_batch_throughput.csv & outputs/task3_batch_throughput.png")


if __name__ == "__main__":
    main()