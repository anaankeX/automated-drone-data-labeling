# Бенчмарк Foundation Models — авто-разметка дронов и птиц на видео

Практическая работа по сравнению двух Foundation Models — **YOLO-World** и **Grounding DINO** — в задаче авто-разметки видео с дронами и птицами. Дополнительно исследовал влияние **SAHI** (тайлового инференса) и **ансамблирования** предсказаний через Weighted Box Fusion.

## Что и зачем

Задача была такая: взять видео с дронами и птицами, вручную разметить несколько кадров, запустить на них Foundation Models в режиме zero-shot (без дообучения) и посмотреть, насколько хорошо они справляются с авто-разметкой. Потом сравнить метриками.

Главная сложность — объекты **очень маленькие**: дроны и птицы занимают менее 0.3% площади кадра (13–127 пикселей в ширину на видео 1920×1080). Модели по умолчанию сжимают изображение до 640×640, и мелкие объекты просто теряются.

Решение — **SAHI**: нарезаем изображение на перекрывающиеся тайлы и прогоняем модель отдельно по каждому тайлу. Тогда объект занимает нормальную долю площади тайла и модель его видит.

## Классы

| ID | Класс |
|----|-------|
| 1  | bird  |
| 2  | drone |

## Установка

```bash
# Всё сразу — клонирует GroundingDINO, ставит зависимости, патчит, скачивает веса
bash setup.sh
```

<details>
<summary>Вручную (если setup.sh не подошёл)</summary>

```bash
# Основные зависимости
pip install ultralytics tqdm supervision opencv-python labelme --break-system-packages

# CLIP (нужен для YOLO-World)
pip install "git+https://github.com/ultralytics/CLIP.git" --break-system-packages

# Grounding DINO — клонировать вручную (pip install не работает на Python 3.12+)
git clone https://github.com/IDEA-Research/GroundingDINO.git
cd GroundingDINO
pip install ninja --break-system-packages
pip install -e . --break-system-packages --no-build-isolation
cd ..

# Версия transformers должна быть именно 4.48.0, иначе GDINO падает
pip install "transformers==4.48.0" --break-system-packages

# Скачать веса Grounding DINO
mkdir GroundingDINO/weights
wget -O GroundingDINO/weights/groundingdino_swint_ogc.pth \
  "https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth"
```

> **Arch Linux / Python 3.12+:** GroundingDINO не компилирует CUDA-расширения на CPU,
> из-за чего падает с `_C is not defined`. `setup.sh` применяет патч автоматически.

</details>

## Быстрый старт

После `bash setup.sh` — одна команда чтобы запустить всё:

```bash
python -u pipeline.py
```

Скрипт последовательно:
1. Проверит что всё на месте (кадры, разметка, веса)
2. Запустит все 5 моделей на кадрах из `frames/`
3. Выведет таблицу метрик с результатами

Займёт ~1-2 минуты на CPU. Если модели уже запускались и нужно только пересчитать метрики:

```bash
python -u pipeline.py --skip-labeling
```

## Пайплайн

### 1. Нарезать кадры из видео

```bash
mkdir -p frames
ffmpeg -i video/your_video.mp4 -ss 00:00:01 -frames:v 1 frames/frame_001.jpg
ffmpeg -i video/your_video.mp4 -ss 00:00:05 -frames:v 1 frames/frame_002.jpg
# и так далее для нужных моментов
```

### 2. Разметить вручную в labelme

```bash
labelme
```

Открыть `frames/`, нарисовать прямоугольники вокруг объектов, указать класс `bird` или `drone`. Сохраняется как JSON в той же папке.

### 3. Конвертировать разметку в YOLO-формат

```bash
python convert.py
```

Читает `*.json` из `ground_truth/`, пишет `*.txt` в YOLO-формате (`class_id cx cy w h`).

### 4. Запустить полный бенчмарк

```bash
python -u pipeline.py
```

Это запустит все 5 моделей последовательно и выведет итоговую таблицу метрик.

Если модели уже запускались и хочется только пересчитать метрики:

```bash
python -u pipeline.py --skip-labeling
```

### Запуск по отдельности

```bash
# Авто-разметка
python label.py --model yolo-world --conf 0.05
python label.py --model grounding-dino --conf 0.30
python label.py --model yolo-world --sahi --conf 0.05
python label.py --model grounding-dino --sahi --conf 0.30
python label.py --model ensemble --conf 0.25

# Метрики
python benchmark.py

# Визуализация (зелёные пунктир — GT, жёлтые — bird, красные — drone)
python visualize.py --model yolo-world --output visualized/yolo_world
python visualize.py --model grounding-dino --output visualized/grounding_dino
```

## Результаты

Тестировал на 10 кадрах, 13 объектов вручную: 6 птиц и 7 дронов. Почти все объекты — tiny (<0.3% площади кадра).

| Модель | Precision | Recall | F1 | mAP@0.5 | TP | FP | FN | Tiny найдено |
|--------|-----------|--------|----|---------|----|----|-----|------------|
| YOLO-World | 0.50 | 0.23 | 0.32 | 0.52 | 3 | 3 | 10 | 2 |
| Grounding DINO | 0.41 | 0.54 | 0.47 | 0.62 | 7 | 10 | 6 | 6 |
| YOLO-World + SAHI | **0.56** | **0.69** | **0.62** | **0.73** | **9** | 7 | **4** | **8** |
| Grounding DINO + SAHI | 0.27 | 0.62 | 0.37 | 0.64 | 8 | 22 | 5 | 7 |
| Ensemble (WBF) | 0.27 | 0.62 | 0.37 | 0.64 | 8 | 22 | 5 | 7 |

### Выводы

**YOLO-World + SAHI** оказался лучшим по всем ключевым метрикам: mAP@0.5 = 0.73, recall = 0.69, нашёл 8 из 12 tiny-объектов.

SAHI кардинально изменил ситуацию для YOLO-World: recall вырос с 0.23 до 0.69, найденных tiny-объектов — с 2 до 8. Без тайлинга модель просто не видит мелкие объекты после ресайза изображения до 640×640.

Grounding DINO без SAHI держится лучше YOLO-World по recall (0.54 vs 0.23) — видимо, за счёт более крупного входного размера (800px). Но с SAHI у него вырастает precision из-за большого количества лишних срабатываний (FP: 22).

Ансамбль двух моделей не улучшил результат относительно лучшей отдельной модели — Grounding DINO генерирует много боксов и доминирует в слиянии через WBF, перетягивая характеристики ансамбля к своим.

## Трудности, с которыми столкнулся

- **labelImg падал при зуме** на Python 3.14 — переключился на `labelme`
- **GroundingDINO не ставился через pip** на Python 3.12+ — клонировал вручную с `--no-build-isolation`
- **transformers 5.x несовместим** с GroundingDINO (`BertModel` без метода `get_head_mask`) — пришлось откатиться на `transformers==4.48.0`
- **`_C is not defined`** — GroundingDINO не компилирует CUDA-расширения без GPU, пришлось патчить `ms_deform_attn.py`
- **mAP@0.5 = 0.00** поначалу — supervision требует confidence scores, которых изначально не сохранялось; добавил 6-й столбец в YOLO-файлы
- **SAHI через AutoDetectionModel не применял `set_classes`** — реализовал тайлинг вручную

## Структура проекта

```
drone-benchmark/
├── frames/              # кадры из видео (10 штук)
├── ground_truth/        # ручная разметка: .json (labelme) + .txt (YOLO)
├── predictions/
│   ├── yolo_world/
│   ├── grounding_dino/
│   ├── yolo_world_sahi/
│   ├── grounding_dino_sahi/
│   └── ensemble/
├── visualized/          # кадры с отрисованными боксами
├── GroundingDINO/       # клонированный репозиторий (не в git)
├── pipeline.py          # запустить всё сразу
├── label.py             # авто-разметка через модели
├── benchmark.py         # подсчёт метрик
├── visualize.py         # отрисовка боксов на кадрах
└── convert.py           # конвертация labelme JSON → YOLO txt
```
