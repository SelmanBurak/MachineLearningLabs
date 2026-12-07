# Lab 9 Benchmark Protocol (Ch. 12.4 Checklist)

- **Workload:** Single-sample (`batch_size = 1`) forward inference for Fashion-MNIST CNN (and companion batch/thread/roofline/training/ONNX Runtime workloads specified in Tasks 2–7).
- **Primary Metrics:** Latency percentiles (`p50`, `p95`, `p99` in ms) and throughput (`samples/sec`), plus achieved FLOP/s, memory bandwidth (`GB/s`), and estimated energy/carbon (`kWh`, `kg CO2eq`) in dedicated tasks.
- **Warm-up & Repetitions:** `10` warm-up runs followed by `100` timed repetitions per configuration, with fixed random seed `42` (`torch.manual_seed(42)`, `np.random.seed(42)`).
- **Controlled Hardware & Environment Conditions:**
  - Laptop plugged into wall power (`AC power`) during all measurements.
  - Background applications closed as much as practical; no heavy concurrent workloads.
  - Fixed thread/device settings explicitly logged per experiment (`torch.get_num_threads()`, `CPUExecutionProvider`).
- **Measurement Granularity & Caveats:** Wall-clock timer (`time.perf_counter()`) around inference calls; cold-start vs. post-warmup behavior recorded separately; CodeCarbon estimates are hardware/OS-dependent approximations rather than calibrated lab power-meter readings.