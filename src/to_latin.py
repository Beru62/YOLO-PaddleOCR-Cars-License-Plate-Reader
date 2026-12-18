def to_latin(text: str) -> str:
    """Заменяет кириллические символы визуально похожими латинскими."""
    replacements = {
        "А": "A",
        "В": "B",
        "Е": "E",
        "К": "K",
        "М": "M",
        "Н": "H",
        "О": "O",
        "Р": "P",
        "С": "C",
        "Т": "T",
        "У": "Y",
        "Х": "X",
    }

    return "".join(replacements.get(char, char) for char in text)
