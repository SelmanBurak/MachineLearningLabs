import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


class ProjectBaselineCNN(nn.Module):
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


def build_dataloaders(batch_size: int = 128, val_ratio: float = 0.15, seed: int = 42):
    # Lab 4 style deterministic split + preprocessing pipeline
    generator = torch.Generator().manual_seed(seed)
    train_tfm = transforms.Compose([
        transforms.RandomAffine(degrees=5, translate=(0.03, 0.03)),
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    eval_tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])

    full_train = datasets.FashionMNIST(root="data", train=True, download=True, transform=train_tfm)
    val_full = datasets.FashionMNIST(root="data", train=True, download=True, transform=eval_tfm)
    test_ds = datasets.FashionMNIST(root="data", train=False, download=True, transform=eval_tfm)

    n_total = len(full_train)
    n_val = int(n_total * val_ratio)
    n_train = n_total - n_val
    indices = torch.randperm(n_total, generator=generator).tolist()
    train_idx, val_idx = indices[:n_train], indices[n_train:]

    train_loader = DataLoader(torch.utils.data.Subset(full_train, train_idx), batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(torch.utils.data.Subset(val_full, val_idx), batch_size=256, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)
    return train_loader, val_loader, test_loader


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model = model.to(device)
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            correct += (model(x).argmax(dim=1) == y).sum().item()
            total += y.size(0)
    return 100.0 * correct / total


def measure_latency_ms(model: nn.Module, runs: int = 100, warmup: int = 20) -> float:
    cpu = torch.device("cpu")
    m = model.to(cpu)
    m.eval()
    x = torch.randn(1, 1, 28, 28, device=cpu)
    with torch.no_grad():
        for _ in range(warmup):
            _ = m(x)
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = m(x)
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000.0)
    return float(np.percentile(times, 95))


def main():
    os.makedirs("project_milestone", exist_ok=True)
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cpu_dev = torch.device("cpu")

    train_loader, val_loader, test_loader = build_dataloaders(batch_size=128, val_ratio=0.15, seed=seed)
    model = ProjectBaselineCNN().to(train_dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    best_state = None
    for epoch in range(1, 4):
        model.train()
        for x, y in train_loader:
            x, y = x.to(train_dev), y.to(train_dev)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        val_acc = evaluate(model, val_loader, train_dev)
        print(f"Epoch {epoch}/3 | Val Acc: {val_acc:.2f}%")
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    baseline_model = ProjectBaselineCNN().to(cpu_dev)
    baseline_model.load_state_dict(best_state)

    ckpt_path = "project_milestone/baseline_model.pt"
    torch.save(baseline_model.state_dict(), ckpt_path)
    size_mb = os.path.getsize(ckpt_path) / (1024 * 1024)
    val_acc_final = evaluate(baseline_model, val_loader, cpu_dev)
    test_acc_final = evaluate(baseline_model, test_loader, cpu_dev)
    p95_lat_ms = measure_latency_ms(baseline_model)

    metrics = {
        "project": "Edge-Optimized Classifier Baseline (Lab 8 Milestone)",
        "seed": seed,
        "split": {"train": 0.85, "val": 0.15, "test_official": 10000},
        "val_accuracy_pct": round(val_acc_final, 2),
        "test_accuracy_pct": round(test_acc_final, 2),
        "model_size_mb": round(size_mb, 3),
        "cpu_p95_latency_ms": round(p95_lat_ms, 3),
        "checkpoint_path": ckpt_path,
    }

    metrics_path = "project_milestone/metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("=== Task 6: Project Milestone Saved ===")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()