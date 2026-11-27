"""ONNX inference and deterministic OpenCV demo fallback."""
from __future__ import annotations
import time
from typing import Any
import cv2
import numpy as np
from .model_registry import MODEL_CONFIGS, MODEL_FILES, MODEL_IDS, ONNXModelRegistry
from .preprocessing import SIZE, extract_fallback_bone_and_attention

class ONNXModelManager:
    """Inference facade backed by the lazy, single-session checkpoint registry."""
    def __init__(self, models_dir: str | None = None) -> None:
        self.registry = ONNXModelRegistry(models_dir)

    @property
    def loaded_models(self) -> list[str]: return self.registry.loaded_models

    @property
    def fallback_models(self) -> list[str]: return self.registry.fallback_models

    def model_listing(self) -> list[dict[str, Any]]: return self.registry.model_listing()

    def predict(self, model_id: str, input_tensor: np.ndarray, clahe_rgb: np.ndarray) -> dict[str, Any]:
        if model_id not in MODEL_FILES:
            raise ValueError(f"Unknown model_id: {model_id}")
        with self.registry.use_session(model_id) as session:
            if session is None:
                return self._fallback(model_id, clahe_rgb)
            started = time.perf_counter()
            input_name = session.get_inputs()[0].name
            outputs = session.run(None, {input_name: input_tensor})
            inference_ms = (time.perf_counter() - started) * 1000.0
            post_started = time.perf_counter()
            bone_fallback, attention_fallback = extract_fallback_bone_and_attention(
                cv2.cvtColor(clahe_rgb, cv2.COLOR_RGB2GRAY))
            fracture, bone, attention = self._decode_outputs(outputs, bone_fallback, attention_fallback)
            postprocess_ms = (time.perf_counter() - post_started) * 1000.0
            del outputs
            session = None
            return {"engineMode": "onnx", "fractureProbMap": fracture, "boneMask": bone,
                    "attentionMap": attention, "inferenceMs": inference_ms,
                    "postprocessMs": postprocess_ms}

    def _fallback(self, model_id: str, clahe_rgb: np.ndarray) -> dict[str, Any]:
        started = time.perf_counter()
        gray = cv2.cvtColor(clahe_rgb, cv2.COLOR_RGB2GRAY)
        smooth = cv2.GaussianBlur(gray, (0, 0), 1.2).astype(np.float32)
        gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        cortex = cv2.GaussianBlur(mag, (0, 0), 1.4)
        cortex = np.clip(cortex / max(float(np.percentile(cortex, 99)), 1e-5), 0, 1)
        local_bone_level = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 5.0)
        dark_line = np.clip((local_bone_level - gray.astype(np.float32) - 8.0) / 78.0, 0, 1)
        bone_hint = (gray > np.percentile(gray, 60)).astype(np.uint8)
        bone_hint = cv2.morphologyEx(bone_hint, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        # Multi-orientation black-hat response highlights thin dark fissures
        # traversing brighter cortical regions, including oblique and spiral lines.
        responses = []
        for angle in (0, 45, 90, 135):
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 3))
            matrix = cv2.getRotationMatrix2D((6, 1), angle, 1.0)
            kernel = cv2.warpAffine(kernel, matrix, (13, 13), flags=cv2.INTER_NEAREST)
            responses.append(cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel).astype(np.float32))
        blackhat = np.maximum.reduce(responses)
        blackhat = np.clip(blackhat / max(float(np.percentile(blackhat, 99.5)), 1e-5), 0, 1)
        evidence = np.clip(.56 * dark_line * bone_hint + .34 * blackhat * bone_hint + .10 * cortex, 0, 1)
        settings = {
            "unet_base": (0.02, .30), "segformer": (.28, .22), "yolov8_base": (.58, .28),
            "unet_hybrid": (.66, .25), "attresunet": (.92, .24), "p2_yolov8": (.88, .22),
        }
        peak, threshold = settings[model_id]
        evidence = np.maximum(evidence - threshold, 0) / max(1.0 - threshold, 1e-5)
        prob = np.clip(peak * evidence, 0, peak).astype(np.float32)
        inference_ms = (time.perf_counter() - started) * 1000.0
        post_started = time.perf_counter()
        bone, attention = extract_fallback_bone_and_attention(gray)
        prob = cv2.GaussianBlur(prob, (0, 0), .65).astype(np.float32)
        if model_id in {"attresunet", "p2_yolov8"}:
            attention = np.clip(.12 + .55 * attention + .33 * prob / max(peak, 1e-6), 0, 1).astype(np.float32)
        postprocess_ms = (time.perf_counter() - post_started) * 1000.0
        return {"engineMode": "fallback_heuristic", "fractureProbMap": prob, "boneMask": bone.astype(np.uint8),
                "attentionMap": attention.astype(np.float32), "inferenceMs": inference_ms, "postprocessMs": postprocess_ms}


    @staticmethod
    def _decode_outputs(outputs: list[np.ndarray], fallback_bone: np.ndarray, fallback_attention: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        arrays = [np.asarray(output) for output in outputs]
        logits = next((a for a in arrays if a.ndim == 4 and a.shape[1] == 3), None)
        if logits is not None:
            values = logits.astype(np.float32)
            values -= values.max(axis=1, keepdims=True)
            probs = np.exp(values)
            probs /= np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)
            classes = np.argmax(probs[0], axis=0).astype(np.uint8)
            fracture = probs[0, 2]
            attention_head = next((a for a in arrays if a is not logits and a.size >= SIZE * SIZE and (a.ndim == 2 or (a.ndim == 4 and a.shape[1] == 1))), None)
            if attention_head is not None:
                attention = attention_head.reshape(attention_head.shape[-2:]).astype(np.float32)
                attention = np.clip(cv2.resize(attention, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR), 0, 1)
            else:
                attention = fallback_attention
            return cv2.resize(fracture, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR).astype(np.float32), (classes == 1).astype(np.uint8), attention
        proto = next((a for a in arrays if a.ndim == 4 and a.shape[1] >= 1), None)
        det = next((a for a in arrays if a.ndim == 3), None)
        if proto is not None and det is not None:
            return ONNXModelManager._decode_yolo(det, proto), fallback_bone, fallback_attention
        # Some exported networks return probabilities directly (fracture, bone, optional attention).
        spatial = [a for a in arrays if a.ndim in (2, 3, 4)]
        fracture = next((a for a in spatial if a.size >= SIZE * SIZE and (a.ndim == 2 or (a.ndim == 4 and a.shape[1] == 1))), None)
        if fracture is not None:
            values = fracture.reshape(fracture.shape[-2:]).astype(np.float32)
            fracture_map = cv2.resize(values, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
            return np.clip(fracture_map, 0, 1), fallback_bone, fallback_attention
        return np.zeros((SIZE, SIZE), np.float32), fallback_bone, fallback_attention

    @staticmethod
    def _decode_yolo(det: np.ndarray, proto: np.ndarray) -> np.ndarray:
        detections = det[0]
        if detections.shape[0] < detections.shape[1]:
            detections = detections.T
        prototypes = proto[0].astype(np.float32)
        channels, mh, mw = prototypes.shape
        # YOLOv8-seg layout: xywh, class scores, then mask coefficients.
        coeff_start = detections.shape[1] - channels
        if coeff_start <= 4:
            return np.zeros((SIZE, SIZE), np.float32)
        class_scores = detections[:, 4:coeff_start]
        scores = class_scores.max(axis=1)
        indexes = np.flatnonzero(scores >= 0.20)
        if indexes.size == 0:
            return np.zeros((SIZE, SIZE), np.float32)
        order = indexes[np.argsort(scores[indexes])[-100:]]
        masks = np.zeros((mh, mw), np.float32)
        for idx in order:
            coeff = detections[idx, coeff_start:]
            mask = 1.0 / (1.0 + np.exp(-np.clip(np.tensordot(coeff, prototypes, axes=(0, 0)), -30, 30)))
            cx, cy, width, height = detections[idx, :4]
            sx, sy = mw / SIZE, mh / SIZE
            x1, x2 = int(max(0, (cx-width/2)*sx)), int(min(mw, (cx+width/2)*sx))
            y1, y2 = int(max(0, (cy-height/2)*sy)), int(min(mh, (cy+height/2)*sy))
            cropped = np.zeros_like(mask)
            if x2 > x1 and y2 > y1:
                cropped[y1:y2, x1:x2] = mask[y1:y2, x1:x2]
            masks = np.maximum(masks, cropped * float(scores[idx]))
        return cv2.resize(masks, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR).clip(0, 1).astype(np.float32)
