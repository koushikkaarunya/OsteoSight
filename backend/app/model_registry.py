"""Low-memory ONNX checkpoint discovery and single-session lifecycle."""
from __future__ import annotations
import gc
from contextlib import contextmanager
from pathlib import Path
from threading import RLock
from typing import Iterator
import onnxruntime as ort

MODEL_IDS = ("unet_base", "segformer", "yolov8_base", "unet_hybrid", "attresunet", "p2_yolov8")
MODEL_FILES = {model_id: f"{model_id}.onnx" for model_id in MODEL_IDS}
MODEL_CONFIGS = [
    {"id": "unet_base", "name": "B1: U-Net", "paradigm": "CNN", "isProposed": False},
    {"id": "segformer", "name": "B2: SegFormer-B0", "paradigm": "Transformer", "isProposed": False},
    {"id": "yolov8_base", "name": "B3: YOLOv8-Seg", "paradigm": "YOLO-Seg", "isProposed": False},
    {"id": "unet_hybrid", "name": "Abl: U-Net + Hybrid Loss", "paradigm": "CNN", "isProposed": False},
    {"id": "attresunet", "name": "P1: AttResUNet + Hybrid", "paradigm": "CNN", "isProposed": True},
    {"id": "p2_yolov8", "name": "P2: P2-HighRes-YOLOv8-Seg", "paradigm": "YOLO-Seg", "isProposed": True},
]

class ONNXModelRegistry:
    """Scan checkpoint files on startup and cache no more than one session."""
    def __init__(self, models_dir: str | Path | None = None) -> None:
        self.models_dir = Path(models_dir) if models_dir else Path(__file__).resolve().parents[1] / "models"
        self._available: set[str] = set()
        self._session: ort.InferenceSession | None = None
        self._active_model_id: str | None = None
        self.load_errors: dict[str, str] = {}
        self._lock = RLock()
        self.load_present_models()

    def load_present_models(self) -> None:
        """Discover recognized .onnx filenames without creating sessions."""
        present = {path.stem for path in self.models_dir.glob("*.onnx") if path.is_file()}
        self._available = set(MODEL_IDS).intersection(present)

    @property
    def available_models(self) -> list[str]:
        return [model_id for model_id in MODEL_IDS if model_id in self._available]

    @property
    def loaded_models(self) -> list[str]:
        # Preserve the /api/health contract: these are available checkpoint keys,
        # not eagerly instantiated InferenceSession objects.
        return self.available_models

    @property
    def active_model_id(self) -> str | None:
        return self._active_model_id

    @property
    def fallback_models(self) -> list[str]:
        return [model_id for model_id in MODEL_IDS if model_id not in self._available or model_id in self.load_errors]

    def model_listing(self) -> list[dict]:
        return [{**item, "onnxLoaded": item["id"] == self._active_model_id,
                 "onnxAvailable": item["id"] in self._available,
                 "onnxFile": MODEL_FILES[item["id"]]} for item in MODEL_CONFIGS]

    def _load_locked(self, model_id: str) -> ort.InferenceSession | None:
        if self._active_model_id == model_id and self._session is not None:
            return self._session
        previous = self._session
        self._session = None
        self._active_model_id = None
        if previous is not None:
            del previous
            gc.collect()
        if model_id not in self._available or model_id in self.load_errors:
            return None
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        try:
            session = ort.InferenceSession(str(self.models_dir / MODEL_FILES[model_id]),
                                           sess_options=options, providers=["CPUExecutionProvider"])
        except Exception as exc:
            self.load_errors[model_id] = str(exc)
            gc.collect()
            return None
        self._session = session
        self._active_model_id = model_id
        return session

    @contextmanager
    def use_session(self, model_id: str) -> Iterator[ort.InferenceSession | None]:
        """Hold the lock through inference so concurrent switches cannot overlap sessions."""
        if model_id not in MODEL_FILES:
            raise ValueError(f"Unknown model_id: {model_id}")
        with self._lock:
            yield self._load_locked(model_id)
