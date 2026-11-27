"""Image decoding, deterministic CLAHE preprocessing, and fallback maps."""
from __future__ import annotations

import time
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

SIZE = 256
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def decode_image(image_bytes: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Decode supported image bytes; return RGB and grayscale uint8 arrays."""
    if not image_bytes:
        raise ValueError("Uploaded image is empty")
    raw = np.frombuffer(image_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if decoded is None:
        try:
            with Image.open(BytesIO(image_bytes)) as source:
                rgb = np.asarray(source.convert("RGB"))
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            return rgb, gray
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ValueError("Unsupported or corrupt image; upload PNG, JPG, or WebP") from exc
    if decoded.ndim == 2:
        gray = decoded
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    elif decoded.shape[2] == 4:
        rgb = cv2.cvtColor(decoded, cv2.COLOR_BGRA2RGB)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    else:
        rgb = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return rgb, gray


def decode_and_preprocess(
    image_bytes: bytes,
    clip_limit: float = 2.0,
    tile_grid_size: int = 8,
    model_id: str | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Decode and CLAHE-enhance, then apply model-specific NCHW normalization.

    SegFormer-B0 uses ImageNet mean/std normalization. The U-Net and YOLO
    checkpoints consume RGB values scaled to [0, 1].
    """
    if clip_limit <= 0 or not np.isfinite(clip_limit):
        raise ValueError("clip_limit must be a finite positive number")
    if not 1 <= tile_grid_size <= 64:
        raise ValueError("tile_grid_size must be between 1 and 64")
    started = time.perf_counter()
    rgb, gray = decode_image(image_bytes)
    interpolation = cv2.INTER_AREA if gray.shape[0] > SIZE or gray.shape[1] > SIZE else cv2.INTER_LINEAR
    gray = cv2.resize(gray, (SIZE, SIZE), interpolation=interpolation)
    clahe_gray = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(tile_grid_size, tile_grid_size)).apply(gray)
    clahe_rgb = cv2.cvtColor(clahe_gray, cv2.COLOR_GRAY2RGB)
    normalized = clahe_rgb.astype(np.float32) / 255.0
    if model_id == "segformer":
        normalized = (normalized - IMAGENET_MEAN) / IMAGENET_STD
    input_tensor = np.transpose(normalized, (2, 0, 1))[None, ...].astype(np.float32, copy=False)
    clahe_ms = (time.perf_counter() - started) * 1000.0
    return input_tensor, clahe_rgb, clahe_ms


def extract_fallback_bone_and_attention(clahe_gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate a cleaned bone mask and smooth cortical-gradient attention."""
    gray = np.asarray(clahe_gray)
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray.astype(np.uint8), (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    _, binary = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Suppress bright speckle and fill small cancellous gaps while retaining cortex.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bone = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    bone = cv2.morphologyEx(bone, cv2.MORPH_CLOSE, kernel).astype(np.uint8)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)
    scale = float(np.percentile(magnitude, 99.5))
    attention = np.clip(magnitude / max(scale, 1e-6), 0.0, 1.0)
    attention = cv2.GaussianBlur(attention, (0, 0), sigmaX=1.2)
    attention = np.clip(attention, 0.0, 1.0).astype(np.float32)
    return bone, attention
