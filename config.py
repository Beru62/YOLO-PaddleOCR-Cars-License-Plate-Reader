
"""Конфигурация проекта."""

MODEL_PATH: str = "models/best.pt"
MODEL_CONFIDENCE: float = 0.5
MODEL_DEVICE: str = "0"

OCR_LANGUAGES: list[str] = ["ru"]
OCR_GPU: bool = True
OCR_ALLOWLIST: str = "АВЕКМНОРСТУХ0123456789"
OCR_IMAGE_HEIGHT: int = 200

INPUT_SOURCE: str = "data/image.jpg"

OUTPUT_SAVE: bool = True
OUTPUT_DIRECTORY: str = "results"
OUTPUT_SHOW: bool = True
