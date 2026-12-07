import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


class CompactCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def get_loaders(batch_size: int = 128):
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    train_ds = datasets.FashionMNIST(root="data", train=True, download=True, transform=tfm)
    test_ds = datasets.FashionMNIST(root="data", train=False, download=True, transform=tfm)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)
    return train_loader, test_loader


def evaluate_acc(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model = model.to(device)
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            preds = model(x).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return 100.0 * correct / total


def measure_cpu_latency_ms(model: nn.Module, runs: int = 100, warmup: int = 20) -> float:
    cpu_dev = torch.device("cpu")
    model_cpu = model.to(cpu_dev)
    model_cpu.eval()
    dummy = torch.randn(1, 1, 28, 28, device=cpu_dev)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model_cpu(dummy)
        times_ms = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = model_cpu(dummy)
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000.0)
    return float(np.percentile(times_ms, 95))


def get_size_mb(model: nn.Module, path: str) -> float:
    torch.save(model.state_dict(), path)
    return os.path.getsize(path) / (1024 * 1024)


def main():
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    torch.manual_seed(42)

    backend = "qnnpack"
    torch.backends.quantized.engine = backend

    train_dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cpu_dev = torch.device("cpu")
    train_loader, test_loader = get_loaders()

    model = CompactCNN().to(train_dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, 4):
        model.train()
        for x, y in train_loader:
            x, y = x.to(train_dev), y.to(train_dev)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        acc = evaluate_acc(model, test_loader, train_dev)
        print(f"Epoch {epoch}/3 | Test Acc: {acc:.2f}%")

    # Move cleanly to CPU before quantization and evaluation
    model = model.to(cpu_dev)
    fp32_acc = evaluate_acc(model, test_loader, cpu_dev)
    fp32_size = get_size_mb(model, "models/task2_fp32.pt")
    fp32_lat = measure_cpu_latency_ms(model)

    # Dynamic quantization (qnnpack)
    dyn_model = torch.ao.quantization.quantize_dynamic(
        model,
        {nn.Linear},
        dtype=torch.qint8,
    )
    dyn_acc = evaluate_acc(dyn_model, test_loader, cpu_dev)
    dyn_size = get_size_mb(dyn_model, "models/task2_dynamic_int8.pt")
    dyn_lat = measure_cpu_latency_ms(dyn_model)

    df = pd.DataFrame([
        {
            "Variant": "FP32_Baseline",
            "Backend": backend,
            "Test_Acc_%": round(fp32_acc, 2),
            "Size_MB": round(fp32_size, 3),
            "CPU_p95_Latency_ms": round(fp32_lat, 3),
        },
        {
            "Variant": "Dynamic_INT8",
            "Backend": backend,
            "Test_Acc_%": round(dyn_acc, 2),
            "Size_MB": round(dyn_size, 3),
            "CPU_p95_Latency_ms": round(dyn_lat, 3),
        },
    ])

    print("\n=== Task 2: Post-Training Dynamic Quantization ===")
    print(df.to_string(index=False))
    df.to_csv("outputs/task2_dynamic_quant.csv", index=False)


if __name__ == "__main__":
    main()