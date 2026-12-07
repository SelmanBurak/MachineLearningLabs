# Lab 9: Benchmarking and Acceleration Concepts

## 1. Benchmark Protocol (`PROTOCOL.md`)
- Defined the benchmark protocol prior to measurement following Ch. 12.4 guidelines: single-sample (`batch_size = 1`) Fashion-MNIST CNN inference as the core workload, latency percentiles (`p50`, `p95`, `p99`) and throughput (`samples/sec`) as primary metrics, `10` warm-up runs, `100` timed repetitions, seed `42`, laptop plugged into AC power, minimal background apps, and explicit hardware/thread logging.

## 2. Single-Sample Latency Percentiles & Cold-Start
- Measured on Apple Silicon CPU (`outputs/task2_latency_summary.csv`, `outputs/task2_latency_hist.png`): first-call cold-start latency was **4.2098 ms**, whereas post-warmup single-sample latencies over 100 repetitions achieved **p50 = 0.2267 ms**, **p95 = 0.2528 ms**, **p99 = 0.2741 ms**, and mean throughput **4404.0 samples/s**.
- The ~18x cold-start gap reflects initial thread pool activation, lazy initialization, and cache/runtime warm-up.

## 3. Throughput vs. Batch Size
- Evaluated batch sizes `[1, 2, 4, 8, 16, 32, 64, 128]` (`outputs/task3_batch_throughput.csv`, `outputs/task3_batch_throughput.png`).
- Throughput rises from **3855.0 samples/s** at batch size `1` to **15720.8 samples/s** at batch size `128`, with diminishing marginal gains after batch size `64` (**14194.0 samples/s**) and a brief dip at batch size `16` (**9447.8 samples/s**) due to cache/scheduling dynamics.

## 4. CPU Thread Scaling
- Tested thread counts `[1, 2, 4, 8]` (`os.cpu_count() = 8`) on single-sample inference (`outputs/task4_thread_scaling.csv`, `outputs/task4_thread_scaling.png`).
- Speedup stays near **1.0x** (`1.000x` at 1–2 threads, `0.983x` at 4 threads) and drops to **0.765x** at 8 threads because small single-sample workloads lack enough parallel work to amortize thread synchronization and contention overhead.

## 5. Roofline-Style Analysis
- Evaluated square matrix multiplications (`n` in `[128, 256, 512, 1024, 2048]`) using $\text{FLOP/s} = 2n^3 / t$ and element-wise additions (`N` up to `33,554,432`) using $\text{Bandwidth} = 3 \times 4 \times N / t$ against Apple M2 reference peaks (`outputs/task5_roofline_matmul.csv`, `outputs/task5_roofline_add.csv`, `outputs/task5_roofline.png`).
- Matrix multiplications reach up to **1391.98 GFLOP/s** (`1024x1024`) with high arithmetic intensity (`21.33` to `341.33 FLOP/byte`), classifying as **compute-bound**, whereas element-wise addition is **memory-bound** (reaching ~**68.8–69.6 GB/s** on large working sets).

## 6. CodeCarbon Energy & Carbon Estimates
- Tracked a 1-epoch training run (`mps`: **5.37e-06 kWh**, **3.56e-06 kg CO2eq**) and a 100-pass single-sample CPU inference run (**3.63e-08 kWh**, **2.40e-08 kg CO2eq**) (`outputs/task6_codecarbon.csv`).
- These values are estimates rather than direct physical measurements because CodeCarbon relies on software/OS power models rather than calibrated external power meters, Apple Silicon lacks standard RAPL/NVML counters, short runs have higher relative noise, and grid carbon intensity uses regional/average factors.

## 7. PyTorch vs. ONNX Runtime
- Compared PyTorch CPU (`1` thread) and ONNX Runtime (`CPUExecutionProvider`, `1` thread) under the same protocol (`10` warm-up, `5` trials $\times$ `100`` reps, seed `42`; `outputs/task7_pytorch_vs_ort.csv`).
- ONNX Runtime achieved **p50 = 0.1451 ms** (**6683.9 samples/s**) vs. PyTorch **p50 = 0.2583 ms** (**3655.8 samples/s**). The `0.1132 ms` p50 difference exceeds trial-to-trial variation (`max std = 0.0364 ms`), indicating a genuine runtime difference rather than run-to-run noise.