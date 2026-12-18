from pathlib import Path

import numpy as np
from ultralytics import YOLO

import config


class PlateDetector:
    """Обнаружение автомобильных номеров с помощью YOLO."""

    def __init__(self) -> None:
        """Загружает обученную YOLO-модель."""
        if not Path(config.MODEL_PATH).is_file():
            raise FileNotFoundError(config.MODEL_PATH)

        self.model = YOLO(config.MODEL_PATH)
        self.confidence = config.MODEL_CONFIDENCE
        self.device = config.MODEL_DEVICE

    def detect(self, image: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Возвращает координаты найденных номеров."""
        results = self.model.predict(
            image,
            conf=self.confidence,
            device=self.device,
            verbose=False,
        )

        boxes = []

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                boxes.append((x1, y1, x2, y2))

        return boxes
