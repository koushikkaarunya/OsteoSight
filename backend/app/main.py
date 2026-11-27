"""FastAPI API for CLAHE previews and ONNX/fallback segmentation."""
from __future__ import annotations

import base64
from io import BytesIO
from typing import Annotated

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from .inference import MODEL_IDS, ONNXModelManager
from .preprocessing import decode_and_preprocess, decode_image

app = FastAPI(title="OsteoSight Inference API", version="0.2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False, allow_methods=["*"], allow_headers=["*"])
manager = ONNXModelManager()


def png_base64(rgb: np.ndarray) -> str:
    output = BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB").save(output, format="PNG", optimize=True)
    return base64.b64encode(output.getvalue()).decode("ascii")


def fail_bad_image(exc: Exception) -> HTTPException:
    return HTTPException(status_code=400, detail=str(exc))


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "loadedOnnxModels": manager.loaded_models, "availableFallbackModels": manager.fallback_models,
            "onnxRuntimeVersion": ort.__version__}


@app.get("/api/models")
def models() -> dict:
    return {"models": manager.model_listing()}


@app.post("/api/predict")
async def predict(
    file: Annotated[UploadFile, File(...)],
    model_id: Annotated[str, Form()] = "attresunet",
    clahe_clip: Annotated[float, Form()] = 2.0,
    clahe_grid: Annotated[int, Form()] = 8,
) -> dict:
    if model_id not in MODEL_IDS:
        raise HTTPException(status_code=422, detail=f"model_id must be one of: {', '.join(MODEL_IDS)}")
    image_bytes = await file.read()
    try:
        input_tensor, clahe_rgb, clahe_ms = decode_and_preprocess(image_bytes, clahe_clip, clahe_grid, model_id)
        result = manager.predict(model_id, input_tensor, clahe_rgb)
    except ValueError as exc:
        raise fail_bad_image(exc) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc
    total_ms = clahe_ms + result["inferenceMs"] + result["postprocessMs"]
    return {
        "modelId": model_id,
        "engineMode": result["engineMode"],
        "latencyBreakdown": {"claheMs": round(clahe_ms, 4), "inferenceMs": round(result["inferenceMs"], 4),
                             "postprocessMs": round(result["postprocessMs"], 4), "totalMs": round(total_ms, 4)},
        "claheImageBase64": png_base64(clahe_rgb),
        "boneMask": result["boneMask"].reshape(-1).astype(np.uint8).tolist(),
        "fractureProbMap": np.round(np.clip(result["fractureProbMap"], 0, 1).reshape(-1), 4).tolist(),
        "attentionMap": np.round(np.clip(result["attentionMap"], 0, 1).reshape(-1), 4).tolist(),
    }


@app.post("/api/clahe-preview")
async def clahe_preview(
    file: Annotated[UploadFile, File(...)],
    clahe_clip: Annotated[float, Form()] = 2.0,
    clahe_grid: Annotated[int, Form()] = 8,
) -> dict:
    image_bytes = await file.read()
    try:
        original_rgb, _ = decode_image(image_bytes)
        # Keep preview dimensions consistent and modest even for large uploads.
        original_rgb = cv2.resize(original_rgb, (256, 256), interpolation=cv2.INTER_AREA if max(original_rgb.shape[:2]) > 256 else cv2.INTER_LINEAR)
        _, clahe_rgb, clahe_ms = decode_and_preprocess(image_bytes, clahe_clip, clahe_grid)
    except ValueError as exc:
        raise fail_bad_image(exc) from exc
    return {"originalImageBase64": png_base64(original_rgb), "claheImageBase64": png_base64(clahe_rgb), "claheMs": round(clahe_ms, 4)}
