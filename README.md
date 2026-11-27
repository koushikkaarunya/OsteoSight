# OsteoSight

**A full-stack X-ray segmentation studio for musculoskeletal fracture research.** OsteoSight brings model benchmarking, interactive mask review, preprocessing inspection, inference telemetry, and failure-mode analysis into one browser-based workspace.

> **Research prototype:** synthetic scans and heuristic fallback outputs are for interface demonstration and engineering only. They are not a diagnosis and must not be used to make clinical decisions. A deployed model is only as valid as its training, validation, calibration, and clinical review process.

## Project overview

The UI and inference service are separate deployable applications. The React client works without a running API by using deterministic sample scans and a lightweight client-side fallback. When the service is available, it sends the selected X-ray to FastAPI, which runs an ONNX checkpoint when present or its OpenCV heuristic until weights are installed.

```text
┌──────────────────────────────┐       HTTPS / multipart        ┌──────────────────────────────┐
│ React 18 + TypeScript + Vite │ ──────────────────────────────▶ │ FastAPI + OpenCV + ONNX RT   │
│ Vercel                       │ ◀────────────────────────────── │ Docker / Hugging Face Spaces │
│ HTML5 Canvas + Recharts      │       JSON masks + telemetry    │ CPUExecutionProvider         │
└──────────────┬───────────────┘                                 └──────────────┬───────────────┘
               │ Client offline fallback                                      │
               └──── sample engine / local image heuristic ──────────────────┘
```

The three segmentation classes are **C0 Background**, **C1 Intact Bone**, and **C2 Fracture Region**. Inputs are resized to 256 × 256. ONNX files are loaded from `backend/models/` at service startup.

## Research methodology and locked benchmark

The benchmark registry records the supplied locked FracAtlas experiment: 1,000 scans split into 700 train / 150 validation / 150 test, seed 42, at 256 × 256. The table below reports the locked values stored in the app. Dice, precision, recall, and IoU are unitless fractions; latency is in milliseconds.

| Model | Paradigm | Macro Dice | Bone Dice | Fracture Dice | Precision | Recall | IoU | HD (px) | Params (M) | GFLOPs | Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1: U-Net | CNN | 0.6160 | 0.8768 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 256.0 | 7.76 | 13.72 | 5.46 |
| B2: SegFormer-B0 | Transformer | 0.6883 | 0.9315 | 0.1487 | 0.4090 | 0.0909 | 0.0803 | 159.4 | 3.72 | 1.69 | 2.43 |
| B3: YOLOv8-Seg | YOLO-Seg | 0.7169 | 0.8954 | 0.2799 | 0.4514 | 0.2029 | 0.1627 | 171.7 | 3.39 | 1.92 | 12.38 |
| Abl: U-Net + Hybrid Loss | CNN | 0.7077 | 0.8478 | 0.3149 | 0.2665 | 0.3848 | 0.1869 | 117.2 | 7.76 | 13.72 | 5.46 |
| P1: AttResUNet + Hybrid | CNN · proposed | **0.7699** | 0.8845 | **0.4545** | 0.4691 | 0.4407 | **0.2941** | 119.0 | 7.81 | 14.65 | 7.59 |
| P2: P2-HighRes-YOLOv8-Seg | YOLO-Seg · proposed | 0.7269 | 0.8844 | 0.3237 | 0.2961 | 0.3571 | 0.1931 | 119.1 | **3.18** | 2.11 | 16.34 |

The controlled loss ablation moves fracture Dice from **0.0000** (unweighted U-Net) to **0.3149** (U-Net + hybrid loss), then the proposed AttResUNet reaches **0.4545 fracture Dice** and **0.7699 macro Dice**. P2 adds a stride-4 feature path; the locked experiment reports a **+76.0% fracture-recall gain** against the YOLOv8 baseline with 3.18M parameters. These results describe this experiment and do not establish general clinical performance.

## Systems engineering highlights

- **Canvas mask compositing:** an animation-frame renderer draws the 256 × 256 scan at 512 × 512 with bone and fracture overlays, contour emphasis, ground-truth comparison, pixel inspection, and pan/zoom.
- **Interactive thresholding:** the probability threshold τ updates overlays and area biomarkers in the browser; moving the slider does not request another inference.
- **Preprocessing inspection:** a local tile-based CLAHE implementation provides a before/after wipe and clipping controls. The separate backend preview endpoint exposes server-side CLAHE output and timing.
- **Attention explainability:** the Explainability Lab visualizes AttResUNet spatial attention weights α as a heatmap, with a note on additive attention gating before skip concatenation.
- **Per-stage telemetry:** CLAHE, forward-pass, post-processing, and total latency are shown beside fracture area, bone area, fracture-to-bone ratio, peak probability, and threshold-based triage routing.
- **Graceful offline behavior:** sample scans and custom uploads can be explored with client-side heuristics when the API cannot be reached; missing ONNX checkpoints use backend heuristic mode.
- **Failure-mode review:** the benchmark explorer documents projection overlap and pediatric growth-plate ambiguity, alongside proposed multi-view fusion and MedSAM pseudo-labeling directions.

## Quickstart: local full stack

Requirements: Node.js/npm and Python 3.12. From the `osteosight/` directory:

```bash
cd backend
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
cd ../frontend
npm install
cp .env.example .env.local
cd ..
./run_dev.sh
```

Open [http://localhost:5173](http://localhost:5173) for the app and [http://localhost:8000/docs](http://localhost:8000/docs) for the API docs. `run_dev.sh` starts Uvicorn in the background and Vite in the foreground; Ctrl+C stops both. With no checkpoints installed, the top status pill reports the FastAPI fallback or client edge mode.

To build the frontend separately:

```bash
cd frontend
npm run build
```

## Export and install trained checkpoints

The production backend requirements intentionally omit PyTorch and Ultralytics. Run the export utility in a training environment or Google Colab, where you can install those larger tools separately.

### PyTorch segmentation models in Colab

1. Upload or mount the trained checkpoint and make the project exporter available in the notebook.
2. Install export-time tools (the exact torch build should match your Colab runtime):

   ```bash
   pip install onnx onnxscript
   ```

3. Provide a Python module that constructs the corresponding architecture and exposes `build_model(architecture)`. Its forward method must return 3-class logits shaped `(N, 3, 256, 256)`.
4. From the `backend/` directory, export and validate the graph with opset 17. Example for AttResUNet:

   ```bash
   python scripts/export_to_onnx.py torch \
     --checkpoint /content/attresunet_checkpoint.pt \
     --arch attresunet \
     --module osteosight_models \
     --output /content/attresunet.onnx
   ```

   Use `--arch unet` or `--arch segformer` for the corresponding model. The exporter runs `onnx.checker.check_model` after export.

### Ultralytics segmentation models

From `backend/`, install Ultralytics in the export environment and run:

```bash
pip install ultralytics
python scripts/export_to_onnx.py yolo \
  --checkpoint /content/p2_yolov8.pt \
  --output /content/p2_yolov8.onnx
```

The utility requests 256-pixel input, opset 17, simplification, and dynamic input size from Ultralytics. Repeat with your YOLOv8-Seg checkpoint and `yolov8_base.onnx` output as needed.

Copy the resulting files into `backend/models/` using the recognized names, for example:

```text
backend/models/attresunet.onnx
backend/models/p2_yolov8.onnx
```

Restart the backend/container. `ONNXModelManager` scans the model directory on startup and automatically serves loaded checkpoints with `engineMode: "onnx"`; models without files stay available as `fallback_heuristic`. The current ONNX adapter expects three-class segmentation logits or supported YOLOv8-Seg detection/prototype outputs.

## Deployment

### Hugging Face Spaces (Docker SDK)

1. Create a new Space and select **Docker** as the SDK.
2. Put the **contents of `backend/` at the Space repository root** so `Dockerfile`, `requirements.txt`, `app/`, and `models/` are at the root of the Docker build context.
3. Include the exported `.onnx` weights in `models/` (or download them during your own image build if your workflow stores weights externally).
4. Push the Space repository. The image runs as UID 1000 and listens on port 7860, as expected by Spaces.
5. Verify `https://<space-host>/api/health`; set that base URL as the frontend's `VITE_API_URL`.

Local container smoke run:

```bash
docker build -t osteosight-api ./backend
docker run --rm -p 7860:7860 osteosight-api
```

### Vercel frontend

1. Import the repository into Vercel and set the project **Root Directory** to `frontend/`.
2. Use `npm run build` as the build command and `dist` as the output directory.
3. Add the environment variable `VITE_API_URL` with the deployed backend's base URL, for example `https://<your-space>.hf.space` (no `/api` suffix needed).
4. Deploy. `vercel.json` rewrites client-side routes to `index.html`. The API client strips a trailing slash from `VITE_API_URL`; if the service is unavailable, the UI falls back to client-side sample/custom-image processing.

For local development, the example environment file sets `VITE_API_URL=http://localhost:8000`.

## Repository layout

```text
osteosight/
├── README.md
├── run_dev.sh
├── backend/
│   ├── Dockerfile
│   ├── app/                 # FastAPI, preprocessing, ONNX registry
│   ├── models/              # Place exported ONNX checkpoints here
│   ├── scripts/             # PyTorch and Ultralytics export utility
│   └── requirements.txt
└── frontend/
    ├── src/components/      # Diagnostic, explainability, arena, benchmark views
    ├── src/data/            # Locked benchmark and sample scans
    ├── src/services/        # API client and offline fallback
    └── vercel.json
```
