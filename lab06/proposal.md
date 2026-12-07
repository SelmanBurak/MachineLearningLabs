# Individual Project Proposal: Edge-Optimized Turkish Traffic Sign Classifier

**Student Name:** Selman Burak Uygurtürk  
**Student ID:** 72922  
**Course:** Machine Learning [CII5SE039CI] — Group 01  

---

## 1. Problem Statement
Autonomous driving assistance systems (ADAS) and dashcam-based road monitoring units deployed in Turkey must recognize country-specific traffic signs in real time under constrained edge hardware budgets. Standard deep vision backbones achieve high recognition accuracy on real-world road imagery but exceed strict on-device memory and CPU latency limits in full-precision (FP32) format. This project designs, trains, and compresses a lightweight, country-specific traffic sign classifier capable of accurate single-thread CPU inference under challenging real-world conditions (motion blur, lighting variations, and viewing angles).

## 2. Dataset
- **Dataset:** Turkish Traffic Sign Recognition Dataset (real-world RGB traffic sign images across Turkish regulatory, warning, and mandatory sign classes).
- **Split:** Stratified train / validation / test split (70% / 15% / 15%, fixed seed = 42) to handle class imbalance across rare and common signs.
- **Preprocessing & Augmentation:** Resizing to $64 \times 64$, channel-wise normalization, and domain-specific augmentations (random rotation, affine perspective shift, brightness/contrast jitter, and slight Gaussian blur) during training.

## 3. Architectures & Success Metrics
- **Teacher Model:** ResNet-34 adapted for traffic sign classification (~21.3M parameters, ~85 MB FP32).
- **Student Model:** Compact 3-block Depthwise-Separable CNN with Batch Normalization (~250k parameters, ~1.0 MB FP32).
- **Primary Accuracy Metrics:** Top-1 Test Accuracy $\ge 90.0\%$ and Macro F1-Score $\ge 0.88$ (to ensure strong performance on minority sign classes).
- **Systems Metrics:** Single-sample CPU inference latency (p95 over 100 timed runs after 20 warm-up passes) and serialized model file size on disk.

## 4. Deployment Constraints
| Constraint | Target Budget | Measurement Protocol |
| :--- | :---: | :--- |
| **Inference Latency** | $\le 50\text{ ms}$ | Batch size = 1, CPU-only, p95 wall-clock time |
| **Model Size** | $\le 5\text{ MB}$ | Serialized quantized / TorchScript artifact on disk |
| **Target Hardware** | Edge CPU (ARM64 / x86) | No GPU acceleration required at inference |

## 5. Planned Optimization Strategy: Distillation + Quantization
1. **Stage 1 — Teacher Fine-Tuning:** Fine-tune ResNet-34 on the Turkish Traffic Sign dataset with `CosineAnnealingLR` and class-weighted Cross-Entropy loss, logging baseline accuracy, Macro-F1, size, and latency in MLflow.
2. **Stage 2 — Baseline Student:** Train the compact Depthwise-Separable CNN from scratch to establish the unoptimized edge baseline.
3. **Stage 3 — Knowledge Distillation:** Transfer dark knowledge from ResNet-34 to the student CNN using temperature-scaled KL-divergence + Cross-Entropy loss ($T \in \{2, 4\}$, $\alpha \in \{0.5, 0.7\}$).
4. **Stage 4 — INT8 Quantization & Export:** Apply PyTorch static/dynamic INT8 quantization and TorchScript/ONNX export to further reduce disk footprint (~0.3–0.5 MB) and minimize CPU inference latency.

## 6. Evaluation & Deliverables
- Reproducible YAML-driven training, distillation, and quantization pipeline logged in MLflow.
- Comparison table and Pareto plots across **Teacher (ResNet-34 FP32)**, **Student (Scratch FP32)**, **Student (Distilled FP32)**, and **Student (Distilled + INT8)** measuring Top-1 Accuracy, Macro F1-Score, Size (MB), and CPU Latency (ms).