# Распознавание русских автомобильных номеров YOLO + PaddleOCR + OpenCV

## Датасет русских номеров

[Ссылка на датасет - Roboflow](https://universe.roboflow.com/ru-anrp/russian-license-plates-detector/dataset/3)

Yolo26
70 - 20 - 10
Train - 1951
Valid - 557
Test - 279

Обучен в [этом](https://github.com/Beru62/Universal-Yolo-Training-Template) проекте на 50 эпох


| Метрика | Результат |
|---|---:|
| Precision (P) | 99,2% |
| Recall (R) | 98,1% |
| mAP@50 | 98,8% |
| mAP@50-95 | 86,7% |
| Box Loss | 0,5388 |
| Class Loss | 0,1946 |
| L1 Loss | 0,004852 |

## Скриншоты

![1](./screenshots/1.jpg)
![1](./screenshots/1_plate.jpg)
```
Распознано PaddleOCR: 0831PK197RUS
Номер: О831РК 197
```
![2](./screenshots/2.jpg)
![2_plate](./screenshots/2_plate.jpg)
```
Распознано PaddleOCR: C0060095.RUS
Номер: С006ОО 95
```


## Используемые технологии

- **YOLO** — обнаружение автомобильных номеров.
- **PaddleOCR** — распознавание символов на номере.
- **OpenCV** — изменение изображения номера.

## Алгоритм работы

```mermaid
graph TD
    A[Исходное изображение] --> B[YOLO - поиск номера]
    B --> C[Вырезание номера]
    C --> D[Увеличение до 200 пикселей]
    D --> E[PaddleOCR - распознавание]
    E --> F[Коррекция и форматирование]
    F --> G[Готовый номер]
```

## Установка

```bash
python -m venv .venv
.venv/scripts/activate
pip install -r requirements.txt
```

## Запуск

```bash
python -m main
```
