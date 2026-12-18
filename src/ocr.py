
import os
import re

import cv2
import numpy as np
from paddleocr import PaddleOCR

import config
from src.preprocess import ImagePreprocessor


class PlateOCR:
    """Распознавание и форматирование российских автомобильных номеров."""

    RUS_LETTERS = "АВЕКМНОРСТУХ"
    DIGITS = "0123456789"

    DIGIT_TO_LETTER: dict[str, str] = {
        "0": "О",
        "1": "Т",
        "4": "А",
        "8": "В",
        "9": "Р",
    }

    LETTER_TO_DIGIT: dict[str, str] = {
        "О": "0",
        "З": "3",
        "Б": "6",
        "В": "8",
        "Р": "9",
        "Т": "7",
        "А": "4",
        "С": "0",
        "Е": "6",
        "У": "4",
    }

    LAT_TO_RUS: dict[str, str] = {
        "A": "А",
        "B": "В",
        "E": "Е",
        "K": "К",
        "M": "М",
        "H": "Н",
        "O": "О",
        "P": "Р",
        "C": "С",
        "T": "Т",
        "Y": "У",
        "X": "Х",
    }

    def __init__(self) -> None:
        """Инициализирует PaddleOCR и предобработку."""
        self.preprocessor = ImagePreprocessor()
        self.reader = PaddleOCR(
            lang="ru",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            enable_mkldnn=False,
        )

    @classmethod
    def normalize_to_cyrillic(cls, text: str) -> str:
        """Заменяет похожие латинские символы кириллическими."""
        return "".join(
            cls.LAT_TO_RUS.get(char.upper(), char.upper())
            for char in text
        )

    @classmethod
    def correct_main(cls, text: str) -> str:
        """Корректирует основную часть номера по позициям символов."""
        text = cls.normalize_to_cyrillic(text)
        clean = re.sub(r"[^А-Я0-9]", "", text)

        if len(clean) < 6:
            return ""

        clean = clean[:6]
        result: list[str] = []

        for index, char in enumerate(clean):
            if index in (0, 4, 5):
                if char in cls.RUS_LETTERS:
                    result.append(char)
                else:
                    result.append(cls.DIGIT_TO_LETTER.get(char, char))
            else:
                if char in cls.DIGITS:
                    result.append(char)
                else:
                    result.append(cls.LETTER_TO_DIGIT.get(char, char))

        return "".join(result)

    @classmethod
    def correct_region(cls, text: str) -> str:
        """Преобразует символы региона в цифры."""
        text = cls.normalize_to_cyrillic(text)
        clean = re.sub(r"[^А-Я0-9]", "", text)

        result: list[str] = []

        for char in clean:
            if char in cls.DIGITS:
                result.append(char)
            elif char in cls.LETTER_TO_DIGIT:
                result.append(cls.LETTER_TO_DIGIT[char])

        return "".join(result)[:3]

    @classmethod
    def format_plate(cls, text: str) -> str:
        """Формирует номер из основной части и кода региона."""
        normalized = cls.normalize_to_cyrillic(text)
        clean = re.sub(r"[^А-Я0-9]", "", normalized)

        main_text = cls.correct_main(clean)

        if not main_text:
            return ""

        region_text = cls.correct_region(clean[6:])

        return f"{main_text} {region_text}".strip()

    @staticmethod
    def resize(image: np.ndarray) -> np.ndarray:
        """Увеличивает высоту изображения до заданного значения."""
        height, width = image.shape[:2]

        new_width = int(
            width * (config.OCR_IMAGE_HEIGHT / height)
        )

        return cv2.resize(
            image,
            (new_width, config.OCR_IMAGE_HEIGHT),
            interpolation=cv2.INTER_CUBIC,
        )

    def save_processed_image(self, image: np.ndarray) -> None:
        """Сохраняет изображение под первым свободным номером."""
        output_dir = config.OUTPUT_DIRECTORY + "/plates"
        os.makedirs(output_dir, exist_ok=True)

        counter = 1

        while os.path.exists(
            os.path.join(output_dir, f"plate_{counter}.jpg")
        ):
            counter += 1

        filename = os.path.join(output_dir, f"plate_{counter}.jpg")
        cv2.imwrite(filename, image)

    def recognize(self, image: np.ndarray) -> str:
        """Распознаёт номер с помощью PaddleOCR."""
        if image is None or image.size == 0:
            return ""

        resized_image = self.resize(image)
        processed_image = self.preprocessor.process(resized_image)

        processed_image = self.preprocessor.process(resized_image)

        if processed_image.ndim == 2:
            processed_image = cv2.cvtColor(
                processed_image,
                cv2.COLOR_GRAY2BGR,
            )

        self.save_processed_image(processed_image)

        results = self.reader.predict(processed_image)

        if not results:
            return ""

        try:
            texts = results[0].get("rec_texts", [])
            raw_text = "".join(texts).replace(" ", "").upper()
        except (IndexError, AttributeError, TypeError):
            return ""

        print(f"Распознано PaddleOCR: {raw_text}")

        return self.format_plate(raw_text)
