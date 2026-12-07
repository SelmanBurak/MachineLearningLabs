import os
import time
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from task2_latency_percentiles import FashionCNN


def run_pytorch_trials(model: torch.nn.Module, x: torch.Tensor, warmup: int = 10, reps: int = 100, trials: int = 5):
    trial_medians = []
    all_latencies = []
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)

        for _ in range(trials):
            lat = []
            for _ in range(reps):
                t0 = time.perf_counter()
                _ = model(x)
                t1 = time.perf_counter()
                lat.append((t1 - t0) * 1000.0)
            arr = np.array(lat)
            trial_medians.append(float(np.median(arr)))
            all_latencies.extend(lat)

    combined = np.array(all_latencies)
    return {
        "p50_ms": float(np.percentile(combined, 50)),
        "p95_ms": float(np.percentile(combined, 95)),
        "p99_ms": float(np.percentile(combined, 99)),
        "mean_ms": float(np.mean(combined)),
        "trial_median_std_ms": float(np.std(trial_medians, ddof=1)),
        "throughput_sps": float(1000.0 / np.mean(combined)),
    }


def run_ort_trials(sess: ort.InferenceSession, input_name: str, x_np: np.ndarray, warmup: int = 10, reps: int = 100, trials: int = 5):
    trial_medians = []
    all_latencies = []
    for _ in range(warmup):
        _ = sess.run(None, {input_name: x_np})

    for _ in range(trials):
        lat = []
        for _ in range(reps):
            t0 = time.perf_counter()
            _ = sess.run(None, {input_name: x_np})
            t1 = time.perf_counter()
            lat.append((t1 - t0) * 1000.0)
        arr = np.array(lat)
        trial_medians.append(float(np.median(arr)))
        all_latencies.extend(lat)

    combined = np.array(all_latencies)
    return {
        "p50_ms": float(np.percentile(combined, 50)),
        "p95_ms": float(np.percentile(combined, 95)),
        "p99_ms": float(np.percentile(combined, 99)),
        "mean_ms": float(np.mean(combined)),
        "trial_median_std_ms": float(np.std(trial_medians, ddof=1)),
        "throughput_sps": float(1000.0 / np.mean(combined)),
    }


def main():
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)

    model = FashionCNN().to("cpu")
    ckpt = "models/fashion_cnn.pt"
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()

    x = torch.randn(1, 1, 28, 28, device="cpu")
    onnx_path = "models/lab09_fashion_cnn.onnx"
    torch.onnx.export(
        model,
        x,
        onnx_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    ort_sess = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])
    input_name = ort_sess.get_inputs()[0].name
    x_np = x.numpy()

    pt_stats = run_pytorch_trials(model, x, warmup=10, reps=100, trials=5)
    ort_stats = run_ort_trials(ort_sess, input_name, x_np, warmup=10, reps=100, trials=5)

    diff_p50 = abs(pt_stats["p50_ms"] - ort_stats["p50_ms"])
    combined_var_threshold = max(pt_stats["trial_median_std_ms"], ort_stats["trial_median_std_ms"])
    exceeds_variation = bool(diff_p50 > combined_var_threshold)

    df = pd.DataFrame([
        {
            "Runtime": "PyTorch_CPU_1Thread",
            "p50_ms": round(pt_stats["p50_ms"], 4),
            "p95_ms": round(pt_stats["p95_ms"], 4),
            "p99_ms": round(pt_stats["p99_ms"], 4),
            "Mean_ms": round(pt_stats["mean_ms"], 4),
            "Trial_Median_Std_ms": round(pt_stats["trial_median_std_ms"], 4),
            "Throughput_sps": round(pt_stats["throughput_sps"], 1),
        },
        {
            "Runtime": "ONNXRuntime_CPU_1Thread",
            "p50_ms": round(ort_stats["p50_ms"], 4),
            "p95_ms": round(ort_stats["p95_ms"], 4),
            "p99_ms": round(ort_stats["p99_ms"], 4),
            "Mean_ms": round(ort_stats["mean_ms"], 4),
            "Trial_Median_Std_ms": round(ort_stats["trial_median_std_ms"], 4),
            "Throughput_sps": round(ort_stats["throughput_sps"], 1),
        },
    ])

    print("=== Task 7: PyTorch vs. ONNX Runtime (Same Protocol, 5 Trials x 100 Reps, 10 Warm-up) ===")
    print(df.to_string(index=False))
    print(f"\n|p50_PT - p50_ORT| = {diff_p50:.4f} ms | Max Trial-to-Trial Std = {combined_var_threshold:.4f} ms")
    print(f"Exceeds run-to-run variation (by p50 vs. trial std)? -> {exceeds_variation}")
    df.to_csv("outputs/task7_pytorch_vs_ort.csv", index=False)


if __name__ == "__main__":
    main()