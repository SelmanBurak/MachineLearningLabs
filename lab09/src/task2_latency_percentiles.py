import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


class FashionCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def train_quick_model(seed: int = 42) -> nn.Module:
    torch.manual_seed(seed)
    np.random.seed(seed)
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    train_ds = datasets.FashionMNIST(root="data", train=True, download=True, transform=tfm)
    loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=0)

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = FashionCNN().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    for _ in range(2):
        model.train()
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()

    model = model.to("cpu")
    model.eval()
    return model


def main():
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    warmup_runs = 10
    timed_runs = 100
    seed = 42

    model = train_quick_model(seed=seed)
    torch.save(model.state_dict(), "models/fashion_cnn.pt")

    torch.manual_seed(seed)
    np.random.seed(seed)
    x_single = torch.randn(1, 1, 28, 28, device="cpu")

    # Measure very first call (cold-start effect: first kernel dispatch / cache / lazy init)
    with torch.no_grad():
        t0 = time.perf_counter()
        _ = model(x_single)
        t1 = time.perf_counter()
        cold_start_ms = (t1 - t0) * 1000.0

        # Remaining warm-up runs (total warmup = 10)
        for _ in range(warmup_runs - 1):
            _ = model(x_single)

        # Timed repetitions (100 runs)
        latencies_ms = []
        for _ in range(timed_runs):
            s0 = time.perf_counter()
            _ = model(x_single)
            s1 = time.perf_counter()
            latencies_ms.append((s1 - s0) * 1000.0)

    arr = np.array(latencies_ms)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    p99 = float(np.percentile(arr, 99))
    mean_ms = float(np.mean(arr))
    throughput_sps = 1000.0 / mean_ms

    summary = pd.DataFrame([{
        "Seed": seed,
        "Warmup": warmup_runs,
        "Repetitions": timed_runs,
        "ColdStart_1stCall_ms": round(cold_start_ms, 4),
        "p50_ms": round(p50, 4),
        "p95_ms": round(p95, 4),
        "p99_ms": round(p99, 4),
        "Mean_ms": round(mean_ms, 4),
        "Throughput_samples_per_sec": round(throughput_sps, 1),
    }])

    print("=== Task 2: Single-Sample CPU Latency Percentiles & Cold-Start ===")
    print(summary.to_string(index=False))
    summary.to_csv("outputs/task2_latency_summary.csv", index=False)
    pd.DataFrame({"run_idx": np.arange(1, timed_runs + 1), "latency_ms": arr}).to_csv(
        "outputs/task2_latency_runs.csv", index=False
    )

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.hist(arr, bins=20, edgecolor="black", alpha=0.8)
    ax.axvline(p50, linestyle="--", linewidth=1.5, label=f"p50: {p50:.3f} ms")
    ax.axvline(p95, linestyle="-.", linewidth=1.5, label=f"p95: {p95:.3f} ms")
    ax.axvline(p99, linestyle=":", linewidth=1.8, label=f"p99: {p99:.3f} ms")
    ax.set_xlabel("Single-Sample Inference Latency (ms)")
    ax.set_ylabel("Count")
    ax.set_title(f"CPU Latency Distribution (1st call cold-start: {cold_start_ms:.3f} ms)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("outputs/task2_latency_hist.png", dpi=150)
    print("Saved: outputs/task2_latency_summary.csv & outputs/task2_latency_hist.png")


if __name__ == "__main__":
    main()