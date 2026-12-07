import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn


def quantize_symmetric_per_tensor(w: torch.Tensor, bits: int):
    qmax = (1 << (bits - 1)) - 1
    max_abs = w.abs().max().item()
    scale = max_abs / qmax if max_abs > 0 else 1.0
    q = torch.clamp(torch.round(w / scale), -qmax, qmax)
    w_hat = q * scale
    mse = torch.mean((w - w_hat) ** 2).item()
    return w_hat, scale, mse


def quantize_symmetric_per_channel(w: torch.Tensor, bits: int):
    # For Conv2d weight shape (C_out, C_in, kH, kW), scale per output channel C_out
    qmax = (1 << (bits - 1)) - 1
    c_out = w.shape[0]
    w_flat = w.view(c_out, -1)
    max_abs = w_flat.abs().amax(dim=1, keepdim=True)
    scale = torch.where(max_abs > 0, max_abs / qmax, torch.ones_like(max_abs))
    q = torch.clamp(torch.round(w_flat / scale), -qmax, qmax)
    w_hat = (q * scale).view_as(w)
    mse = torch.mean((w - w_hat) ** 2).item()
    return w_hat, scale.squeeze().numpy(), mse


def main():
    os.makedirs("outputs", exist_ok=True)
    torch.manual_seed(42)

    # Pick a representative conv weight tensor (e.g., 32x16x3x3 with varying channel scales)
    conv = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, bias=False)
    # Give channels slightly different magnitudes to highlight per-tensor vs per-channel
    with torch.no_grad():
        for c in range(conv.weight.shape[0]):
            conv.weight[c] *= (0.5 + 0.15 * (c % 8))
    w = conv.weight.detach().clone()

    rows = []
    for bits in [8, 4, 2]:
        _, s_pt, mse_pt = quantize_symmetric_per_tensor(w, bits)
        _, s_pc, mse_pc = quantize_symmetric_per_channel(w, bits)
        rows.append({
            "Bits": f"{bits}-bit",
            "PerTensor_Scale": round(float(s_pt), 6),
            "PerTensor_MSE": f"{mse_pt:.8f}",
            "PerChannel_MeanScale": round(float(np.mean(s_pc)), 6),
            "PerChannel_MSE": f"{mse_pc:.8f}",
            "MSE_Ratio_PT_vs_PC": round(mse_pt / mse_pc, 4) if mse_pc > 0 else 0.0,
        })

    df = pd.DataFrame(rows)
    print("=== Task 1: Manual Symmetric Quantization MSE ===")
    print(df.to_string(index=False))
    df.to_csv("outputs/task1_manual_quant.csv", index=False)

    # Plot MSE comparison (log scale)
    labels = ["8-bit", "4-bit", "2-bit"]
    pt_vals = [float(r["PerTensor_MSE"]) for r in rows]
    pc_vals = [float(r["PerChannel_MSE"]) for r in rows]

    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - width / 2, pt_vals, width, label="Per-Tensor")
    ax.bar(x + width / 2, pc_vals, width, label="Per-Channel")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Reconstruction MSE (log scale)")
    ax.set_title("Manual Symmetric Quantization: Per-Tensor vs Per-Channel")
    ax.legend()
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("outputs/task1_manual_quant.png", dpi=150)
    print("Saved: outputs/task1_manual_quant.csv & outputs/task1_manual_quant.png")


if __name__ == "__main__":
    main()