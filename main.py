import os

import cv2

import config

from src.detector import PlateDetector
from src.ocr import PlateOCR
from src.pipeline import RecognitionPipeline
from src.to_latin import to_latin


def main() -> None:
    detector = PlateDetector()
    ocr = PlateOCR()

    pipeline = RecognitionPipeline(detector, ocr)

    image = cv2.imread(config.INPUT_SOURCE)

    if image is None:
        raise ValueError(f"Не удалось загрузить изображение: {config.INPUT_SOURCE}")

    results = pipeline.process(image)

    for result in results:
        x1, y1, x2, y2 = result["bbox"]
        text = result["text"]

        print(f"Номер: {text}")

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)

        display_text = to_latin(text)

        # Основной красный текст
        cv2.putText(
            image,
            display_text,
            (x1, y1 - 3),
            cv2.FONT_HERSHEY_DUPLEX,
            0.8,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    if config.OUTPUT_SAVE:
        os.makedirs(config.OUTPUT_DIRECTORY, exist_ok=True)
        cv2.imwrite(f"{config.OUTPUT_DIRECTORY}/result.jpg", image)

    if config.OUTPUT_SHOW:
        cv2.imshow("License Plate Recognition", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
