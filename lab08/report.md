# Lab 8: Quantization and Export

## 1. Manual Symmetric Quantization (8-bit, 4-bit, 2-bit)
- Symmetric quantization with `zero_point = 0` and scale $\text{scale} = \max(|w|) / (2^{b-1} - 1)$ was evaluated on a `32x16x3x3` convolutional weight tensor (`outputs/task1_manual_quant.csv`, `outputs/task1_manual_quant.png`).
- Lowering bit-width increases reconstruction MSE sharply as quantization step size grows, while **per-channel** scaling consistently achieves ~2x lower MSE than **per-tensor** scaling by preventing channels with larger magnitudes from inflating the shared scale.

## 2. Post-Training Dynamic Quantization (`qnnpack`)
- Using `torch.backends.quantized.engine = "qnnpack"` on Apple Silicon, dynamic INT8 quantization on `nn.Linear` (`outputs/task2_dynamic_quant.csv`) reduced checkpoint size from **1.612 MB** to **0.461 MB** while preserving test accuracy (**90.88%** vs. **90.89%**). Single-sample CPU p95 latency was **0.195 ms** (FP32) vs. **0.297 ms** (Dynamic INT8) due to runtime activation quantization/dequantization overhead on a small model.

## 3. Post-Training Static Quantization (500 Calibration Samples)
- Static PTQ calibrated on **500 random training images** (`outputs/task3_static_quant.csv`) reduced size from **1.612 MB** to **0.409 MB** with **90.96%** test accuracy and **0.274 ms** CPU p95 latency.
- **Why the calibration subset must represent real data:** Static quantization computes fixed activation scale and zero-point parameters from observer min/max statistics prior to inference. If calibration samples do not match real input distributions (e.g., synthetic noise, unnormalized inputs, or missing classes), activation ranges can clip important signals or waste quantization bins, degrading test accuracy.

## 4. ONNX Export & ONNX Runtime Validation
- Exported `models/task4_model.onnx` (**1.61 MB**, opset 14) and verified numerical agreement against PyTorch FP32 outputs with `max_abs_diff = 1.91e-06` ($\le 10^{-4}$).
- Single-thread ONNX Runtime (`CPUExecutionProvider`) p95 latency was **0.251 ms** (`outputs/task4_onnx_eval.csv`).

## 5. Model Variants & Deployment Targets
- Comparison across `teacher_fp32`, `baseline`, `pruned`, `distilled`, `dynamic_quant`, `static_quant`, `pruned+quant`, and `distilled+quant` is saved in `outputs/task5_variants.csv` and plotted in `outputs/task5_tradeoffs.png`.
- **Target choices:**
  - **Cloud:** `teacher_fp32` (highest accuracy at **90.59%** where memory/compute budgets are generous).
  - **Edge:** `distilled+quant` (**90.27%** accuracy, **0.409 MB**, **0.284 ms** p95 CPU latency — strong accuracy-to-footprint balance).
  - **Mobile:** `distilled+quant` / `static_quant` (**0.409 MB**, `qnnpack` compatible, compact footprint and fast inference).
  - **TinyML:** `pruned+quant` / `distilled+quant` (**0.409 MB**, minimal storage footprint; combined with tighter channel/bit budgets for tight MCU memory).

## 6. Individual Project Milestone
- Data pipeline (`src/task6_project_milestone.py`), trained baseline checkpoint (`project_milestone/baseline_model.pt`), and `project_milestone/metrics.json` are prepared for commit.