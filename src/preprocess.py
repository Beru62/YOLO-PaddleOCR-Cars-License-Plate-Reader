import cv2
import numpy as np


class ImagePreprocessor:
    """Преобразование изображения для улучшения распознавания."""

    @staticmethod
    def process(image: np.ndarray) -> np.ndarray:
        """Применяет CLAHE, повышение резкости и усиление тёмных пикселей."""
        grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8),
        )

        enhanced = clahe.apply(grayscale)

        blurred = cv2.GaussianBlur(
            enhanced,
            (0, 0),
            sigmaX=1.5,
        )

        amount = 1.5

        sharpened = cv2.addWeighted(
            enhanced,
            1 + amount,
            blurred,
            -amount,
            0,
        )

        # Избирательное усиление тёмных пикселей
        coeff = 120
        lookup = np.array([
            max(0, int(i - coeff * (1 - i / 255) ** 3))
            for i in range(256)
        ], dtype=np.uint8)

        result = cv2.LUT(sharpened, lookup)

        return result

