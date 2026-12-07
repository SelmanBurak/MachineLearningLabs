import copy
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.prune as prune
from torch.ao.quantization import QuantStub, DeQuantStub, get_default_qconfig, prepare, convert
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


class StudentCNN(nn.Module):
    def __init__(self, c1: int = 32, c2: int = 64, hidden: int = 128, num_classes: int = 10):
        super().__init__()
        self.quant = QuantStub()
        self.conv1 = nn.Conv2d(1, c1, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(c2 * 7 * 7, hidden)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(hidden, num_classes)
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


class TeacherCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def get_loaders(batch_size: int = 128, calib_size: int = 500, seed: int = 42):
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    train_ds = datasets.FashionMNIST(root="data", train=True, download=True, transform=tfm)
    test_ds = datasets.FashionMNIST(root="data", train=False, download=True, transform=tfm)
    rng = np.random.default_rng(seed)
    calib_ds = Subset(train_ds, rng.choice(len(train_ds), size=calib_size, replace=False).tolist())
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0),
        DataLoader(calib_ds, batch_size=64, shuffle=False, num_workers=0),
        DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0),
    )


def eval_acc(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model = model.to(device)
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            correct += (model(x).argmax(dim=1) == y).sum().item()
            total += y.size(0)
    return 100.0 * correct / total


def cpu_p95_ms(model: nn.Module, runs: int = 100, warmup: int = 20) -> float:
    cpu = torch.device("cpu")
    m = model.to(cpu)
    m.eval()
    dummy = torch.randn(1, 1, 28, 28, device=cpu)
    with torch.no_grad():
        for _ in range(warmup):
            _ = m(dummy)
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = m(dummy)
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000.0)
    return float(np.percentile(times, 95))


def save_size_mb(model: nn.Module, path: str) -> float:
    torch.save(model.state_dict(), path)
    return os.path.getsize(path) / (1024 * 1024)


def apply_pruning_and_remove(model: nn.Module, amount: float = 0.3) -> nn.Module:
    m = copy.deepcopy(model).to("cpu")
    for _, module in m.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            prune.l1_unstructured(module, name="weight", amount=amount)
            prune.remove(module, "weight")
    return m


def apply_static_ptq(model: nn.Module, calib_loader: DataLoader, backend: str = "qnnpack") -> nn.Module:
    torch.backends.quantized.engine = backend
    m = copy.deepcopy(model).to("cpu")
    m.eval()
    m.qconfig = get_default_qconfig(backend)
    prep = prepare(m)
    with torch.no_grad():
        for x, _ in calib_loader:
            prep(x.to("cpu"))
    return convert(prep)


def main():
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    torch.manual_seed(42)

    backend = "qnnpack"
    torch.backends.quantized.engine = backend
    train_dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cpu_dev = torch.device("cpu")

    train_loader, calib_loader, test_loader = get_loaders()
    ce = nn.CrossEntropyLoss()

    # 1. Train Teacher (3 epochs)
    teacher = TeacherCNN().to(train_dev)
    opt_t = torch.optim.Adam(teacher.parameters(), lr=1e-3)
    for _ in range(3):
        teacher.train()
        for x, y in train_loader:
            x, y = x.to(train_dev), y.to(train_dev)
            opt_t.zero_grad()
            loss = ce(teacher(x), y)
            loss.backward()
            opt_t.step()
    teacher = teacher.to(cpu_dev)
    teacher.eval()
    teacher_cpu = teacher

    # 2. Baseline Student (3 epochs)
    base_student = StudentCNN().to(train_dev)
    opt_b = torch.optim.Adam(base_student.parameters(), lr=1e-3)
    for _ in range(3):
        base_student.train()
        for x, y in train_loader:
            x, y = x.to(train_dev), y.to(train_dev)
            opt_b.zero_grad()
            loss = ce(base_student(x), y)
            loss.backward()
            opt_b.step()
    base_student = base_student.to(cpu_dev)
    base_cpu = base_student

    # 3. Distilled Student (3 epochs with KD loss)
    distill_student = StudentCNN().to(train_dev)
    opt_d = torch.optim.Adam(distill_student.parameters(), lr=1e-3)
    T, alpha = 3.0, 0.5
    for _ in range(3):
        distill_student.train()
        for x, y in train_loader:
            x_dev, y_dev = x.to(train_dev), y.to(train_dev)
            with torch.no_grad():
                t_logits = teacher(x.to(cpu_dev)).to(train_dev)
            s_logits = distill_student(x_dev)
            kd_loss = F.kl_div(
                F.log_softmax(s_logits / T, dim=1),
                F.softmax(t_logits / T, dim=1),
                reduction="batchmean",
            ) * (T * T)
            loss = alpha * kd_loss + (1.0 - alpha) * ce(s_logits, y_dev)
            opt_d.zero_grad()
            loss.backward()
            opt_d.step()
    distill_student = distill_student.to(cpu_dev)
    distill_cpu = distill_student

    # 4. Pruned Student
    pruned_cpu = apply_pruning_and_remove(base_cpu, amount=0.3)

    # 5. Dynamic Quantized Student
    dyn_cpu = torch.ao.quantization.quantize_dynamic(copy.deepcopy(base_cpu), {nn.Linear}, dtype=torch.qint8)

    # 6. Static Quantized Student
    static_cpu = apply_static_ptq(base_cpu, calib_loader, backend=backend)

    # 7. Pruned + Static Quantized Student
    pruned_quant_cpu = apply_static_ptq(pruned_cpu, calib_loader, backend=backend)

    # 8. Distilled + Static Quantized Student
    distill_quant_cpu = apply_static_ptq(distill_cpu, calib_loader, backend=backend)

    variants = [
        ("teacher_fp32", teacher_cpu),
        ("baseline", base_cpu),
        ("pruned", pruned_cpu),
        ("distilled", distill_cpu),
        ("dynamic_quant", dyn_cpu),
        ("static_quant", static_cpu),
        ("pruned+quant", pruned_quant_cpu),
        ("distilled+quant", distill_quant_cpu),
    ]

    rows = []
    for name, m in variants:
        acc = eval_acc(m, test_loader, cpu_dev)
        sz = save_size_mb(m, f"models/task5_{name}.pt")
        lat = cpu_p95_ms(m)
        rows.append({
            "Variant": name,
            "Test_Acc_%": round(acc, 2),
            "Size_MB": round(sz, 3),
            "CPU_p95_Latency_ms": round(lat, 3),
        })

    df = pd.DataFrame(rows)
    print("=== Task 5: Model Variants Comparison ===")
    print(df.to_string(index=False))
    df.to_csv("outputs/task5_variants.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    for _, r in df.iterrows():
        ax1.scatter(r["CPU_p95_Latency_ms"], r["Test_Acc_%"], s=70)
        ax1.annotate(r["Variant"], (r["CPU_p95_Latency_ms"], r["Test_Acc_%"]), fontsize=8, xytext=(4, 3), textcoords="offset points")

    ax1.set_xlabel("CPU p95 Latency (ms)")
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_title("Accuracy vs. CPU Latency")
    ax1.grid(True, linestyle="--", alpha=0.5)

    for _, r in df.iterrows():
        ax2.scatter(r["Size_MB"], r["Test_Acc_%"], s=70)
        ax2.annotate(r["Variant"], (r["Size_MB"], r["Test_Acc_%"]), fontsize=8, xytext=(4, 3), textcoords="offset points")

    ax2.set_xlabel("Model Size (MB)")
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.set_title("Accuracy vs. Model Size")
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig("outputs/task5_tradeoffs.png", dpi=150)
    print("Saved: outputs/task5_variants.csv & outputs/task5_tradeoffs.png")


if __name__ == "__main__":
    main()