import os
import time
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


class ExportableCNN(nn.Module):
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
        return self.classifier(self.features(x))


def get_train_loader(batch_size: int = 128):
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    train_ds = datasets.FashionMNIST(root="data", train=True, download=True, transform=tfm)
    return DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)


def measure_ort_latency_ms(sess: ort.InferenceSession, input_name: str, runs: int = 100, warmup: int = 20) -> float:
    dummy = np.random.randn(1, 1, 28, 28).astype(np.float32)
    for _ in range(warmup):
        _ = sess.run(None, {input_name: dummy})
    times_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = sess.run(None, {input_name: dummy})
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)
    return float(np.percentile(times_ms, 95))


def main():
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    torch.manual_seed(42)
    np.random.seed(42)

    train_dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cpu_dev = torch.device("cpu")
    train_loader = get_train_loader()

    model = ExportableCNN().to(train_dev)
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

    model = model.to(cpu_dev)
    model.eval()

    onnx_path = "models/task4_model.onnx"
    sample_input = torch.randn(1, 1, 28, 28, device=cpu_dev)

    torch.onnx.export(
        model,
        sample_input,
        onnx_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )

    with torch.no_grad():
        pt_out = model(sample_input).numpy()

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    ort_sess = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])
    input_name = ort_sess.get_inputs()[0].name
    ort_out = ort_sess.run(None, {input_name: sample_input.numpy()})[0]

    max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))
    within_tol = bool(max_abs_diff <= 1e-4)
    onnx_size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
    ort_p95_ms = measure_ort_latency_ms(ort_sess, input_name)

    df = pd.DataFrame([{
        "ONNX_Path": onnx_path,
        "ONNX_Size_MB": round(onnx_size_mb, 3),
        "Max_Abs_Diff": f"{max_abs_diff:.2e}",
        "Within_1e-4": within_tol,
        "ORT_CPU_p95_Latency_ms": round(ort_p95_ms, 3),
    }])

    print("=== Task 4: ONNX Export, Numerical Validation & ORT Latency ===")
    print(df.to_string(index=False))
    df.to_csv("outputs/task4_onnx_eval.csv", index=False)


if __name__ == "__main__":
    main()