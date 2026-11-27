```markdown
# OsteoSight — Portfolio & Resume Reference

- **Live Demo:** https://osteo-sight.vercel.app
- **API Docs:** https://osteosight-api.onrender.com/docs
- **GitHub:** https://github.com/koushikkaarunya/OsteoSight

## Resume Bullet Points

- **Full-Stack ML Deployment:** Engineered and deployed **OsteoSight** (`osteo-sight.vercel.app`), an end-to-end musculoskeletal X-ray segmentation platform serving 6 PyTorch-to-ONNX models via **FastAPI**, **ONNX Runtime**, and **React/TypeScript**, reducing peak container memory below 512 MB through lazy session caching, memory-arena disabling, and explicit garbage collection.
- **Medical Computer Vision & Architectures:** Benchmarked CNN, Vision Transformer, and instance segmentation paradigms (**AttResUNet**, **SegFormer-B0**, **P2-HighRes-YOLOv8-Seg**) on 1,000 stratified FracAtlas radiographs using CLAHE preprocessing and Focal + Soft Dice Hybrid Loss, improving fracture precision by **+76%** over standard U-Net skip connections (`0.2665` -> `0.4691`) and boosting YOLOv8 fracture recall by **+76.0%** via a Stride-4 $P_2$ Protonet head.
- **Interactive Clinical Analytics & Explainability:** Built a 4-workspace diagnostic studio featuring real-time client-side Softmax probability thresholding ($\tau$), automated bone/fracture biomarker quantification, interactive CLAHE and Attention Gate ($\alpha$) visualizers, and HTML5 Canvas PNG triage report generation.