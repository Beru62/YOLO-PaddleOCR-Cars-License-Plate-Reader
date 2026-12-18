import numpy as np

from src.detector import PlateDetector
from src.ocr import PlateOCR


class RecognitionPipeline:
    """Объединяет YOLO-детектор и EasyOCR."""

    def __init__(
        self,
        detector: PlateDetector,
        ocr: PlateOCR,
    ) -> None:
        """Инициализирует компоненты распознавания."""
        self.detector = detector
        self.ocr = ocr

    def process(self, image: np.ndarray) -> list[dict[str, object]]:
        """Находит номера и распознаёт текст."""
        detections = self.detector.detect(image)
        results = []

        for x1, y1, x2, y2 in detections:
            plate = image[y1:y2, x1:x2]

            if plate.size == 0:
                continue

            text = self.ocr.recognize(plate)

            results.append({
                "bbox": (x1, y1, x2, y2),
                "text": text,
            })

        return results
