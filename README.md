# OsteoSight — Multi-Paradigm Musculoskeletal X-Ray Segmentation Studio

**Live Application:** [osteo-sight.vercel.app](https://osteo-sight.vercel.app)  
**Inference API (Swagger Docs):** [osteosight-api.onrender.com/docs](https://osteosight-api.onrender.com/docs)

OsteoSight is an end-to-end medical imaging research platform and real-time inference studio for 3-class musculoskeletal radiograph segmentation (**Background**, **Intact Bone ($C_1$)**, and **Fracture ($C_2$)**) trained on the **FracAtlas** dataset. It benchmarks CNN, Vision Transformer, and single-stage instance segmentation architectures exported to **ONNX Runtime** behind a FastAPI inference service and an interactive React + TypeScript diagnostic studio.

---

## Key Engineering & Research Highlights

- **Anatomical Hierarchy & CLAHE Preprocessing:** Rasterizes fracture polygons ($C_2$) directly atop intact bone masks ($C_1$) to constrain fissure predictions within cortical bone boundaries, paired with Contrast Limited Adaptive Histogram Equalization (CLAHE) to enhance subtle hairline fractures without amplifying background noise.
- **Cross-Paradigm Model Suite (6 Exported ONNX Checkpoints):**
  - **B1 — U-Net:** Unweighted Cross-Entropy baseline demonstrating majority-class gradient collapse (`0.0000` Fracture Dice despite `0.8768` Bone Dice).
  - **B2 — SegFormer-B0:** Hierarchical Vision Transformer achieving the highest whole-bone accuracy (`0.9315` Bone Dice) and fastest GPU forward pass (`2.43 ms`), while illustrating Stride-4 decoding blur on fine cortical cracks (`0.1487` Fracture Dice).
  - **B3 — YOLOv8-Seg:** Single-stage instance segmentation baseline (`0.2799` Fracture Dice, `0.2029` Fracture Recall).
  - **Ablation — U-Net + Hybrid Loss:** Controlled ablation combining Focal Loss + Soft Dice Loss, isolating class-imbalance recovery from skip-connection noise (`0.2665` Fracture Precision).
  - **P1 — AttResUNet + Hybrid Loss:** Residual U-Net with additive Attention Gates ($\alpha \in [0, 1]$) suppressing trabecular false positives (`0.4691` Fracture Precision).
  - **P2 — P2-HighRes-YOLOv8-Seg:** Activates a high-resolution Stride-4 $P_2$ detection head with a $64 \times 64$ Protonet mask decoder, boosting Fracture Recall by **+76.0%** (`0.2029` $\rightarrow$ `0.3571`) over baseline YOLOv8-Seg.
- **Zero-Latency Interactive Triage Studio:**
  - **Diagnostic Studio:** Live Softmax probability thresholding ($\tau \in [0.15, 0.85]$), layer opacity controls, real-time biomarker calculation (bone area, fracture area, fracture-to-bone ratio, peak confidence), custom X-ray uploads, and client-side PNG Triage Card export.
  - **Explainability Lab:** Interactive raw-vs-CLAHE split-screen slider and Attention Gate ($\alpha$) spatial activation heatmaps.
  - **Cross-Paradigm Arena & Benchmark Explorer:** Synchronized 4-model side-by-side comparison viewport and sortable Pareto efficiency analytics.
- **Memory-Optimized Cloud Inference:** FastAPI + ONNX Runtime (`1.32.0`) backend utilizing single-session lazy loading, sequential execution, disabled memory arenas, and explicit garbage collection to serve all 6 ONNX checkpoints within a 512 MB cloud container.

---

## System Architecture

```text
+----------------------------------------------------------------------+
|                   React + TypeScript + Vite (Vercel)                 |
|  Diagnostic Studio | Explainability Lab | Cross-Paradigm Arena | QA  |
+----------------------------------+-----------------------------------+
                                   | Multipart Image + Model ID
                                   v
+----------------------------------------------------------------------+
|               FastAPI + ONNX Runtime 1.32.0 (Render)                 |
|  CLAHE Preprocessing -> Lazy ONNX Session Cache -> Softmax Post-Proc |
|  [unet_base | segformer | yolov8_base | unet_hybrid | attresunet | p2]|
+----------------------------------------------------------------------+