# text-image-synthesis

Coursework for **«Проектирование и обучение нейронных сетей»**.

**Задача.** Получить картинку, на которой слово из промпта (например в
кавычках, как `a sign that says "rabbit"`) нарисовано побуквенно
правильно. Базовая Stable Diffusion 1.5 этого не умеет — пытались
дообучить через LoRA, упёрлись в архитектурный лимит CLIP-токенизатора,
в финале решили задачу через **ControlNet + PIL**.

## Хронология подходов

| Версия | Подход | Результат |
|---|---|---|
| **v1** | LoRA (rank 4) на разнообразном датасете (6 шрифтов, цветные/градиентные/шумовые фоны) | Текст рендерится, но с RGB-шумовыми артефактами от noise-фонов |
| **v2** | LoRA (rank 16, 12k шагов), убрали noise-фоны | Catastrophic overfit — задавили pretraining SD, картинки скатились в плоские градиенты |
| **v3** | LoRA (rank 8, 6k шагов), канонический датасет (один шрифт, белый фон, чёрный текст) | Не работает — CLIP кодирует слово как один токен, посимвольной информации нет, LoRA не может «вытащить» отсутствующее |
| **финал** | **ControlNet + PIL** — PIL рисует слово, `cv2.Canny` → edges, `sd-controlnet-canny` жёстко привязывает SD к контурам | 100% точность букв на 12/12 тестах |

Сравнительная сетка: `outputs/final/3way_grid.png` (4 слова × 3 seeds × 3 модели).

Подробный разбор — в презентации `docs/coursework_presentation.pptx`.

## Hardware

Разработка и тренировка: MacBook Pro M4 (16 GB unified memory, MPS backend).
Весь код device-agnostic (CUDA / MPS / CPU).

## Структура проекта

```
.
├── configs/
│   └── train_config.yaml             # v3 LoRA config (rank 8, 6000 шагов)
├── data/
│   ├── generators/                   # скрипты генерации датасетов
│   │   ├── fetch_fonts.py            # скачивает OFL Google Fonts
│   │   ├── generate_synthetic.py     # v1, v2 — варьируемый датасет
│   │   └── generate_canonical.py     # v3 — канонический датасет
│   ├── fonts/                        # TTF (gitignored)
│   └── datasets/                     # сгенерированные картинки (gitignored)
│       ├── v1/  # 5000 разнообразных
│       ├── v2/  # 5000 без noise-фонов
│       └── v3/  # 5000 канонических
├── src/
│   ├── dataset.py                    # PyTorch Dataset
│   ├── train.py                      # LoRA-тренировка
│   ├── inference.py                  # генерация чистым SD/LoRA
│   ├── validate.py                   # валидация
│   ├── utils.py
│   └── render_with_controlnet.py     # ★ финальный пайплайн ControlNet+PIL
├── scripts/
│   ├── multiseed_test.py             # 2-way: BASE vs LoRA
│   └── multiseed_3way.py             # ★ 3-way: BASE vs LoRA vs ControlNet+PIL
├── checkpoints/                      # LoRA веса (gitignored)
│   ├── v1/
│   ├── v2/
│   └── v3/
├── outputs/
│   ├── final/                        # ★ финальные артефакты
│   │   ├── 3way_grid.png             # главное сравнение
│   │   ├── 3way_individual/          # 36 индивидуальных PNG
│   │   └── controlnet/               # пример пайплайна (PIL→Canny→финал)
│   └── archive/                      # промежуточные результаты v1/v2 (gitignored)
├── docs/
│   ├── coursework_presentation.pptx  # презентация для защиты
│   ├── build_presentation.js         # источник презентации (pptxgenjs)
│   └── assets/                       # обрезки 3way_grid по словам
├── requirements.txt
└── README.md
```

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Шрифты для генерации датасета (v1/v2/v3 источники)
python data/generators/fetch_fonts.py
```

## Воспроизведение результатов

### 1. Сгенерировать датасет (v3, канонический)

```bash
python data/generators/generate_canonical.py \
    --n 5000 --output data/datasets/v3 --seed 42
```

### 2. Тренировка LoRA v3

```bash
python src/train.py --config configs/train_config.yaml
# Веса будут в checkpoints/v3/{step_*,final}/
```

### 3. Финальная генерация через ControlNet + PIL

```bash
python src/render_with_controlnet.py \
    --prompt 'a wooden sign that says "rabbit" hanging on a brick wall' \
    --seed 7 --out outputs/final/controlnet/rabbit.png --save-control
```

### 4. Сравнительная сетка (BASE / LoRA / ControlNet)

```bash
python scripts/multiseed_3way.py --lora checkpoints/v3/final
# Результат: outputs/final/3way_grid.png
```

## Стек

`torch` (MPS) · `diffusers` 0.31 · `peft` · `transformers` ·
`opencv-python-headless` · `Pillow` · `lllyasviel/sd-controlnet-canny`
