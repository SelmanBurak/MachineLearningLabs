import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from codecarbon import EmissionsTracker
from task2_latency_percentiles import FashionCNN


def main():
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs/codecarbon_logs", exist_ok=True)

    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)

    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    train_ds = datasets.FashionMNIST(root="data", train=True, download=True, transform=tfm)
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=0)

    # 1. Single training run (1 epoch) tracked with CodeCarbon
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = FashionCNN().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    tracker_train = EmissionsTracker(
        project_name="lab09_single_training_run",
        output_dir="outputs/codecarbon_logs",
        save_to_file=True,
        log_level="error",
    )
    tracker_train.start()
    model.train()
    for x, y in train_loader:
        x, y = x.to(dev), y.to(dev)
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
    train_emissions_kg = tracker_train.stop()
    train_energy_kwh = float(getattr(tracker_train._total_energy, "kWh", 0.0) or 0.0)

    model_cpu = model.to("cpu")
    model_cpu.eval()
    torch.save(model_cpu.state_dict(), "models/fashion_cnn.pt")

    # 2. Single inference run (100 single-sample passes after 10 warm-up) tracked with CodeCarbon
    x_single = torch.randn(1, 1, 28, 28, device="cpu")
    with torch.no_grad():
        for _ in range(10):
            _ = model_cpu(x_single)

    tracker_inf = EmissionsTracker(
        project_name="lab09_single_inference_run",
        output_dir="outputs/codecarbon_logs",
        save_to_file=True,
        log_level="error",
    )
    tracker_inf.start()
    with torch.no_grad():
        for _ in range(100):
            _ = model_cpu(x_single)
    inf_emissions_kg = tracker_inf.stop()
    inf_energy_kwh = float(getattr(tracker_inf._total_energy, "kWh", 0.0) or 0.0)

    df = pd.DataFrame([
        {
            "Run_Type": "Single_Training_Run_1Epoch",
            "Device": str(dev),
            "Energy_kWh": f"{train_energy_kwh:.8e}",
            "Carbon_kg_CO2eq": f"{float(train_emissions_kg or 0.0):.8e}",
        },
        {
            "Run_Type": "Single_Inference_Run_100xBatch1",
            "Device": "cpu",
            "Energy_kWh": f"{inf_energy_kwh:.8e}",
            "Carbon_kg_CO2eq": f"{float(inf_emissions_kg or 0.0):.8e}",
        },
    ])

    print("=== Task 6: CodeCarbon Energy & Carbon Estimates ===")
    print(df.to_string(index=False))
    print(
        "\nWhy these are estimates: CodeCarbon relies on software power models/OS telemetry "
        "(not a calibrated external wall/rail power meter), Apple Silicon lacks Intel RAPL/NVML "
        "counters in standard mode, short runs have high measurement noise, and carbon intensity "
        "uses regional/grid averages rather than real-time marginal generation mix."
    )
    df.to_csv("outputs/task6_codecarbon.csv", index=False)


if __name__ == "__main__":
    main()