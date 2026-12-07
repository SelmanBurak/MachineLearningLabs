import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.ao.quantization import QuantStub, DeQuantStub, get_default_qconfig, prepare, convert
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


class QuantizableCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.quant = QuantStub()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(128, num_classes)
        self.dequant = DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.flatten(x)
        x = self.relu3(self.fc1(x))
        x = self.fc2(x)
        x = self.dequant(x)
        return x


def get_loaders(batch_size: int = 128, calib_size: int = 500, seed: int = 42):
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    train_ds = datasets.FashionMNIST(root="data", train=True, download=True, transform=tfm)
    test_ds = datasets.FashionMNIST(root="data", train=False, download=True, transform=tfm)

    rng = np.random.default_rng(seed)
    calib_indices = rng.choice(len(train_ds), size=calib_size, replace=False).tolist()
    calib_ds = Subset(train_ds, calib_indices)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    calib_loader = DataLoader(calib_ds, batch_size=64, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)
    return train_loader, calib_loader, test_loader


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
    train_loader, calib_loader, test_loader = get_loaders(calib_size=500, seed=42)

    model = QuantizableCNN().to(train_dev)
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

    model = model.to(cpu_dev)
    fp32_acc = evaluate_acc(model, test_loader, cpu_dev)
    fp32_size = get_size_mb(model, "models/task3_fp32.pt")
    fp32_lat = measure_cpu_latency_ms(model)

    # Static PTQ calibration on 500 random training images
    model.eval()
    model.qconfig = get_default_qconfig(backend)
    prepared_model = prepare(model)

    with torch.no_grad():
        for x, _ in calib_loader:
            prepared_model(x.to(cpu_dev))

    static_model = convert(prepared_model)
    static_acc = evaluate_acc(static_model, test_loader, cpu_dev)
    static_size = get_size_mb(static_model, "models/task3_static_int8.pt")
    static_lat = measure_cpu_latency_ms(static_model)

    df = pd.DataFrame([
        {
            "Variant": "FP32_Baseline",
            "Backend": backend,
            "Calib_Samples": 0,
            "Test_Acc_%": round(fp32_acc, 2),
            "Size_MB": round(fp32_size, 3),
            "CPU_p95_Latency_ms": round(fp32_lat, 3),
        },
        {
            "Variant": "Static_INT8_Calib500",
            "Backend": backend,
            "Calib_Samples": 500,
            "Test_Acc_%": round(static_acc, 2),
            "Size_MB": round(static_size, 3),
            "CPU_p95_Latency_ms": round(static_lat, 3),
        },
    ])

    print("\n=== Task 3: Post-Training Static Quantization (500 Calibration Samples) ===")
    print(df.to_string(index=False))
    df.to_csv("outputs/task3_static_quant.csv", index=False)


if __name__ == "__main__":
    main()