// Coursework presentation: LoRA fine-tuning SD 1.5 for in-image text rendering.
// Run: node build_presentation.js
//
// Design: dark slate "ML notebook" aesthetic. Cyan accent for headers /
// successes, amber for warnings (failed attempts). Mono font for code /
// configs. Each slide gets a visual element where possible.

const pptxgen = require("pptxgenjs");

// ---------- palette ----------
const C = {
  bg:        "0F172A",  // slate-900
  bgCard:    "1E293B",  // slate-800
  bgCardAlt: "172033",  // between
  text:      "F1F5F9",  // slate-100
  textMute:  "94A3B8",  // slate-400
  textDim:   "64748B",  // slate-500
  accent:    "22D3EE",  // cyan-400 — success / final approach
  warn:      "F59E0B",  // amber-500 — failed attempts
  fail:      "EF4444",  // red-500
  ok:        "10B981",  // emerald-500
  rule:      "334155",  // slate-700
};

const F = {
  head: "Helvetica Neue",
  body: "Helvetica Neue",
  mono: "Menlo",
};

// ---------- presentation ----------
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";  // 13.3 x 7.5"
pres.title  = "LoRA fine-tuning SD 1.5 для синтеза текста";
pres.author = "trxumx";

const W = 13.3, H = 7.5;

// ---------- helpers ----------
function darkSlide() {
  const s = pres.addSlide();
  s.background = { color: C.bg };
  return s;
}

function pageFooter(slide, page, total) {
  // thin rule at bottom
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 0.6, y: H - 0.45, w: W - 1.2, h: 0.012, fill: { color: C.rule }, line: { type: "none" },
  });
  slide.addText("Курсовая · LoRA SD 1.5 · текст в изображениях", {
    x: 0.6, y: H - 0.4, w: 8, h: 0.3,
    fontFace: F.body, fontSize: 10, color: C.textDim, margin: 0,
  });
  slide.addText(`${page} / ${total}`, {
    x: W - 1.6, y: H - 0.4, w: 1.0, h: 0.3, align: "right",
    fontFace: F.body, fontSize: 10, color: C.textDim, margin: 0,
  });
}

function slideHeader(slide, kicker, title, kickerColor = C.accent) {
  slide.addText(kicker.toUpperCase(), {
    x: 0.6, y: 0.5, w: 8, h: 0.3,
    fontFace: F.body, fontSize: 11, bold: true, color: kickerColor,
    charSpacing: 4, margin: 0,
  });
  slide.addText(title, {
    x: 0.6, y: 0.85, w: W - 1.2, h: 0.7,
    fontFace: F.head, fontSize: 30, bold: true, color: C.text, margin: 0,
  });
  // subtle accent square in top-right
  slide.addShape(pres.shapes.RECTANGLE, {
    x: W - 0.85, y: 0.55, w: 0.18, h: 0.18, fill: { color: kickerColor }, line: { type: "none" },
  });
}

function card(slide, x, y, w, h, fill = C.bgCard) {
  slide.addShape(pres.shapes.RECTANGLE, {
    x, y, w, h, fill: { color: fill }, line: { type: "none" },
    shadow: { type: "outer", blur: 8, offset: 2, angle: 90, color: "000000", opacity: 0.25 },
  });
}

function accentBar(slide, x, y, h, color) {
  slide.addShape(pres.shapes.RECTANGLE, {
    x, y, w: 0.06, h, fill: { color }, line: { type: "none" },
  });
}

const TOTAL = 13;
let page = 0;
const next = () => ++page;

// =========================================================================
// SLIDE 1 — TITLE
// =========================================================================
{
  const s = darkSlide();

  // Big diagonal accent block
  s.addShape(pres.shapes.RECTANGLE, {
    x: 0, y: 0, w: 0.25, h: H, fill: { color: C.accent }, line: { type: "none" },
  });

  s.addText("КУРСОВАЯ РАБОТА · 2026", {
    x: 0.9, y: 1.3, w: 10, h: 0.4,
    fontFace: F.body, fontSize: 13, bold: true, color: C.accent, charSpacing: 5, margin: 0,
  });

  s.addText("LoRA fine-tuning Stable Diffusion 1.5", {
    x: 0.9, y: 1.85, w: 12, h: 0.95,
    fontFace: F.head, fontSize: 44, bold: true, color: C.text, margin: 0,
  });
  s.addText("для синтеза текста в изображениях", {
    x: 0.9, y: 2.85, w: 12, h: 0.7,
    fontFace: F.head, fontSize: 28, color: C.textMute, margin: 0,
  });

  // small monospace tagline / setup
  s.addText("Apple Silicon M4 · MPS · diffusers + peft · ControlNet pivot", {
    x: 0.9, y: 4.3, w: 12, h: 0.4,
    fontFace: F.mono, fontSize: 13, color: C.textMute, margin: 0,
  });

  // four iteration tags
  const tags = [
    { t: "v1 LoRA", c: C.warn  },
    { t: "v2 LoRA", c: C.warn  },
    { t: "v3 LoRA", c: C.warn  },
    { t: "ControlNet+PIL", c: C.accent },
  ];
  let tx = 0.9;
  tags.forEach(({ t, c }) => {
    const w = 0.18 + t.length * 0.13;
    s.addShape(pres.shapes.RECTANGLE, {
      x: tx, y: 5.0, w, h: 0.42, fill: { color: C.bgCard }, line: { color: c, width: 1.5 },
    });
    s.addText(t, {
      x: tx, y: 5.0, w, h: 0.42, align: "center", valign: "middle",
      fontFace: F.mono, fontSize: 11, bold: true, color: c, margin: 0,
    });
    tx += w + 0.2;
  });

  s.addText("trxumx · MacBook Pro M4 (16 GB) · 2026", {
    x: 0.9, y: H - 0.85, w: 10, h: 0.3,
    fontFace: F.body, fontSize: 11, color: C.textDim, margin: 0,
  });
  next();
}

// =========================================================================
// SLIDE 2 — TASK
// =========================================================================
{
  const s = darkSlide();
  slideHeader(s, "01 · Постановка задачи", "Что мы хотим от модели");

  // Left column: prompt → image illustration
  card(s, 0.6, 1.8, 6.0, 4.7);
  accentBar(s, 0.6, 1.8, 4.7, C.accent);

  s.addText("ВХОД (промпт)", {
    x: 0.85, y: 1.95, w: 5.5, h: 0.3,
    fontFace: F.body, fontSize: 10, bold: true, color: C.textMute, charSpacing: 3, margin: 0,
  });
  s.addText('a wooden sign that says "rabbit"\nhanging on a brick wall', {
    x: 0.85, y: 2.3, w: 5.5, h: 0.9,
    fontFace: F.mono, fontSize: 14, color: C.text, margin: 0,
  });

  s.addShape(pres.shapes.RECTANGLE, {
    x: 0.85, y: 3.35, w: 5.5, h: 0.012, fill: { color: C.rule }, line: { type: "none" },
  });

  s.addText("ВЫХОД (картинка)", {
    x: 0.85, y: 3.5, w: 5.5, h: 0.3,
    fontFace: F.body, fontSize: 10, bold: true, color: C.textMute, charSpacing: 3, margin: 0,
  });
  s.addText("Изображение, на котором слово \"rabbit\" нарисовано\nполностью и читается побуквенно — без искажений,\nперестановок, пропуска символов.", {
    x: 0.85, y: 3.85, w: 5.5, h: 1.4,
    fontFace: F.body, fontSize: 14, color: C.text, margin: 0,
  });

  s.addText("Ключевая метрика: точное совпадение глифов прокрашенного слова с тем, что в кавычках промпта.", {
    x: 0.85, y: 5.6, w: 5.5, h: 0.7,
    fontFace: F.body, fontSize: 12, italic: true, color: C.accent, margin: 0,
  });

  // Right column: hardware + constraints
  card(s, 7.0, 1.8, 5.7, 4.7);
  accentBar(s, 7.0, 1.8, 4.7, C.warn);

  s.addText("ЖЕЛЕЗО И ОГРАНИЧЕНИЯ", {
    x: 7.25, y: 1.95, w: 5.2, h: 0.3,
    fontFace: F.body, fontSize: 10, bold: true, color: C.textMute, charSpacing: 3, margin: 0,
  });

  const specs = [
    { k: "Устройство", v: "MacBook Pro M4 (16 GB unified memory)" },
    { k: "Backend",    v: "PyTorch MPS (Metal)" },
    { k: "Точность",   v: "bf16 (тренировка), fp32 (инференс)" },
    { k: "Бюджет",     v: "одна машина, без облака, без NVIDIA" },
    { k: "Базовая модель", v: "runwayml/stable-diffusion-v1-5" },
  ];
  let yy = 2.4;
  specs.forEach(({ k, v }) => {
    s.addText(k, {
      x: 7.25, y: yy, w: 2.2, h: 0.35,
      fontFace: F.body, fontSize: 11, color: C.textMute, margin: 0,
    });
    s.addText(v, {
      x: 9.5, y: yy, w: 3.1, h: 0.35,
      fontFace: F.mono, fontSize: 11, color: C.text, margin: 0,
    });
    yy += 0.5;
  });

  s.addText("Главный побочный челлендж: память. SD 1.5 целиком в 16 GB не влезает с обычной тренировкой — отсюда LoRA + grad checkpointing + bf16.", {
    x: 7.25, y: 5.3, w: 5.2, h: 1.0,
    fontFace: F.body, fontSize: 12, italic: true, color: C.textMute, margin: 0,
  });

  pageFooter(s, next(), TOTAL);
}

// =========================================================================
// SLIDE 3 — ARCHITECTURE
// =========================================================================
{
  const s = darkSlide();
  slideHeader(s, "02 · Архитектура", "Stable Diffusion 1.5 + LoRA");

  // Pipeline diagram across the top
  const blocks = [
    { name: "CLIP\ntext encoder", note: "63M",  c: C.bgCard },
    { name: "UNet\n(ε-предсказатель)", note: "860M",  c: C.bgCard, hi: true },
    { name: "VAE\nencoder/decoder", note: "84M", c: C.bgCard },
  ];
  const blockW = 3.6, blockH = 1.6;
  const gap = 0.6;
  const startX = (W - (blockW * 3 + gap * 2)) / 2;
  blocks.forEach((b, i) => {
    const x = startX + i * (blockW + gap);
    s.addShape(pres.shapes.RECTANGLE, {
      x, y: 1.85, w: blockW, h: blockH,
      fill: { color: b.c },
      line: { color: b.hi ? C.accent : C.rule, width: b.hi ? 2 : 1 },
    });
    s.addText(b.name, {
      x, y: 1.95, w: blockW, h: 0.85, align: "center", valign: "middle",
      fontFace: F.head, fontSize: 16, bold: true, color: C.text, margin: 0,
    });
    s.addText(b.note, {
      x, y: 2.85, w: blockW, h: 0.4, align: "center",
      fontFace: F.mono, fontSize: 12, color: C.textMute, margin: 0,
    });
    if (b.hi) {
      s.addText("← LoRA сюда", {
        x, y: 3.27, w: blockW, h: 0.3, align: "center",
        fontFace: F.body, fontSize: 11, bold: true, color: C.accent, margin: 0,
      });
    }
    if (i < 2) {
      s.addShape(pres.shapes.LINE, {
        x: x + blockW + 0.05, y: 1.85 + blockH / 2, w: gap - 0.1, h: 0,
        line: { color: C.textDim, width: 1.5, endArrowType: "triangle" },
      });
    }
  });

  // LoRA detail card
  card(s, 0.6, 4.05, 6.05, 2.5);
  accentBar(s, 0.6, 4.05, 2.5, C.accent);
  s.addText("LoRA — куда вкладываем", {
    x: 0.85, y: 4.15, w: 5.6, h: 0.4,
    fontFace: F.head, fontSize: 16, bold: true, color: C.text, margin: 0,
  });
  s.addText([
    { text: "Только cross-attention слои UNet:\n", options: { color: C.textMute, fontSize: 12, breakLine: true } },
    { text: "to_q, to_k, to_v, to_out.0\n", options: { fontFace: F.mono, color: C.accent, fontSize: 13, bold: true, breakLine: true } },
    { text: "→ обучаем 398 592 параметра из 860 М\n", options: { color: C.text, fontSize: 12, breakLine: true } },
    { text: "→ это всего ", options: { color: C.textMute, fontSize: 12 } },
    { text: "0.046%", options: { fontFace: F.mono, color: C.accent, bold: true, fontSize: 13 } },
    { text: " от UNet", options: { color: C.textMute, fontSize: 12 } },
  ], {
    x: 0.85, y: 4.6, w: 5.6, h: 1.85, margin: 0, paraSpaceAfter: 4,
  });

  // Hyperparams card
  card(s, 6.85, 4.05, 5.85, 2.5);
  accentBar(s, 6.85, 4.05, 2.5, C.warn);
  s.addText("Гиперпараметры (v3)", {
    x: 7.1, y: 4.15, w: 5.4, h: 0.4,
    fontFace: F.head, fontSize: 16, bold: true, color: C.text, margin: 0,
  });
  const hp = [
    ["rank / alpha",    "8 / 8"],
    ["оптимизатор",     "AdamW (lr=1e-4, wd=0.01)"],
    ["LR scheduler",    "constant_with_warmup (200)"],
    ["batch / accum",   "1 × 4 = 4 эфф."],
    ["precision",       "bf16 (MPS)"],
    ["оптимизации",     "gradient checkpointing"],
  ];
  let hy = 4.65;
  hp.forEach(([k, v]) => {
    s.addText(k, {
      x: 7.1, y: hy, w: 2.2, h: 0.28,
      fontFace: F.body, fontSize: 11, color: C.textMute, margin: 0,
    });
    s.addText(v, {
      x: 9.35, y: hy, w: 3.2, h: 0.28,
      fontFace: F.mono, fontSize: 11, color: C.text, margin: 0,
    });
    hy += 0.3;
  });

  pageFooter(s, next(), TOTAL);
}

// =========================================================================
// SLIDE 4 — v1
// =========================================================================
{
  const s = darkSlide();
  slideHeader(s, "03 · Попытка v1", "Богатый разнообразный датасет", C.warn);

  card(s, 0.6, 1.8, 7.5, 4.7);
  accentBar(s, 0.6, 1.8, 4.7, C.warn);
  s.addText("Датасет — generate_synthetic.py", {
    x: 0.85, y: 1.9, w: 7.0, h: 0.4,
    fontFace: F.head, fontSize: 16, bold: true, color: C.text, margin: 0,
  });
  s.addText([
    { text: "6 шрифтов: ", options: { color: C.textMute, fontSize: 12 } },
    { text: "RobotoSlab, Montserrat, Oswald, Lora, Playfair, BebasNeue, OpenSans", options: { fontFace: F.mono, color: C.text, fontSize: 11, breakLine: true } },
    { text: "фоны: ", options: { color: C.textMute, fontSize: 12 } },
    { text: "solid · gradient · noise", options: { fontFace: F.mono, color: C.text, fontSize: 11, breakLine: true } },
    { text: "поворот текста: ", options: { color: C.textMute, fontSize: 12 } },
    { text: "случайный угол ±10°", options: { fontFace: F.mono, color: C.text, fontSize: 11, breakLine: true } },
    { text: "иногда — цветная «табличка» под текстом\n", options: { color: C.textMute, fontSize: 12, breakLine: true } },
    { text: "размер: ", options: { color: C.textMute, fontSize: 12 } },
    { text: "5000 картинок 512×512", options: { fontFace: F.mono, color: C.text, fontSize: 11 } },
  ], {
    x: 0.85, y: 2.4, w: 7.0, h: 2.5, margin: 0, paraSpaceAfter: 6,
  });

  s.addShape(pres.shapes.RECTANGLE, {
    x: 0.85, y: 4.85, w: 7.0, h: 0.012, fill: { color: C.rule }, line: { type: "none" },
  });

  s.addText("Результат", {
    x: 0.85, y: 5.0, w: 7.0, h: 0.35,
    fontFace: F.body, fontSize: 10, bold: true, color: C.textMute, charSpacing: 3, margin: 0,
  });
  s.addText("Текст рендерится, но с RGB-шумовыми артефактами по фону. Модель «вытащила» шум из тренировочных backgrounds.", {
    x: 0.85, y: 5.35, w: 7.0, h: 1.0,
    fontFace: F.body, fontSize: 13, color: C.text, margin: 0,
  });

  // Diagnosis card
  card(s, 8.4, 1.8, 4.3, 4.7, "2A1A14");
  accentBar(s, 8.4, 1.8, 4.7, C.fail);
  s.addText("ДИАГНОЗ", {
    x: 8.65, y: 1.9, w: 4.0, h: 0.3,
    fontFace: F.body, fontSize: 10, bold: true, color: C.fail, charSpacing: 3, margin: 0,
  });
  s.addText("noise-фоны попали в датасет и стали частью «выученного стиля». LoRA научилась воспроизводить шум вместе с буквами.", {
    x: 8.65, y: 2.3, w: 4.0, h: 1.5,
    fontFace: F.body, fontSize: 13, color: C.text, margin: 0,
  });
  s.addText("→ для v2: убрать noise-фоны, снизить вариативность", {
    x: 8.65, y: 5.6, w: 4.0, h: 0.8,
    fontFace: F.body, fontSize: 12, italic: true, color: C.textMute, margin: 0,
  });

  pageFooter(s, next(), TOTAL);
}

// =========================================================================
// SLIDE 5 — v2
// =========================================================================
{
  const s = darkSlide();
  slideHeader(s, "04 · Попытка v2", "Чище данные, больше capacity — overfit", C.warn);

  // Changes vs v1
  card(s, 0.6, 1.8, 6.05, 4.7);
  accentBar(s, 0.6, 1.8, 4.7, C.warn);
  s.addText("Что изменили относительно v1", {
    x: 0.85, y: 1.9, w: 5.6, h: 0.4,
    fontFace: F.head, fontSize: 16, bold: true, color: C.text, margin: 0,
  });
  const v2changes = [
    ["BG_KINDS", "solid + gradient (убрали noise)"],
    ["доля табличек", "35% → 20%"],
    ["lora_rank", "8 → 16"],
    ["lora_alpha", "8 → 16"],
    ["max_steps", "6000 → 12000"],
  ];
  let cy = 2.45;
  v2changes.forEach(([k, v]) => {
    s.addText(k, {
      x: 0.85, y: cy, w: 2.0, h: 0.3,
      fontFace: F.mono, fontSize: 12, color: C.accent, margin: 0,
    });
    s.addText(v, {
      x: 2.95, y: cy, w: 3.5, h: 0.3,
      fontFace: F.body, fontSize: 12, color: C.text, margin: 0,
    });
    cy += 0.4;
  });

  s.addShape(pres.shapes.RECTANGLE, {
    x: 0.85, y: 4.7, w: 5.6, h: 0.012, fill: { color: C.rule }, line: { type: "none" },
  });
  s.addText("Гипотеза: больше параметров + дольше тренировка → лучше запомнит формы букв.", {
    x: 0.85, y: 4.85, w: 5.6, h: 0.7,
    fontFace: F.body, fontSize: 12, italic: true, color: C.textMute, margin: 0,
  });

  // Result + diagnosis
  card(s, 6.85, 1.8, 5.85, 4.7, "2A1A14");
  accentBar(s, 6.85, 1.8, 4.7, C.fail);
  s.addText("РЕЗУЛЬТАТ", {
    x: 7.1, y: 1.9, w: 5.4, h: 0.3,
    fontFace: F.body, fontSize: 10, bold: true, color: C.fail, charSpacing: 3, margin: 0,
  });
  s.addText("Catastrophic overfit.", {
    x: 7.1, y: 2.3, w: 5.4, h: 0.5,
    fontFace: F.head, fontSize: 22, bold: true, color: C.text, margin: 0,
  });
  s.addText([
    { text: "LoRA с rank=16 за 12k шагов задавила pretraining SD.\n", options: { fontSize: 12, color: C.text, breakLine: true } },
    { text: "Картинки скатились в плоские градиентные фоны\n", options: { fontSize: 12, color: C.text, breakLine: true } },
    { text: "без визуальных концептов из претрейна.\n\n", options: { fontSize: 12, color: C.text, breakLine: true } },
    { text: "Урок: больше capacity ≠ лучше для малой задачи. ", options: { fontSize: 12, color: C.textMute } },
    { text: "rank=16 вытесняет «знание мира» SD из cross-attention.", options: { fontSize: 12, color: C.textMute } },
  ], {
    x: 7.1, y: 2.95, w: 5.4, h: 3.4, margin: 0, paraSpaceAfter: 4,
  });

  pageFooter(s, next(), TOTAL);
}

// =========================================================================
// SLIDE 6 — v3
// =========================================================================
{
  const s = darkSlide();
  slideHeader(s, "05 · Попытка v3", "«Канонический» датасет — всё ещё провал", C.warn);

  // Dataset spec
  card(s, 0.6, 1.8, 6.7, 4.7);
  accentBar(s, 0.6, 1.8, 4.7, C.warn);
  s.addText("data/generate_canonical.py", {
    x: 0.85, y: 1.9, w: 6.2, h: 0.4,
    fontFace: F.mono, fontSize: 14, bold: true, color: C.text, margin: 0,
  });
  s.addText("Полная переработка: убрать всю вариативность, дать модели одно «правильное» представление о тексте.", {
    x: 0.85, y: 2.4, w: 6.2, h: 0.7,
    fontFace: F.body, fontSize: 12, italic: true, color: C.textMute, margin: 0,
  });
  const v3specs = [
    ["шрифт",         "RobotoSlab.ttf (один)"],
    ["фон",           "чисто белый"],
    ["цвет текста",   "чёрный (0,0,0)"],
    ["позиция",       "по центру, без поворота"],
    ["высота глифа",  "25% от канваса"],
    ["caption",       "a photo of the text \"X\" in bold black on white"],
    ["размер",        "5000 картинок"],
    ["target words",  "20 слов × 125 повторов = 50% датасета"],
    ["включая",       "rabbit, hello, coffee, open"],
  ];
  let dy = 3.15;
  v3specs.forEach(([k, v]) => {
    s.addText(k, {
      x: 0.85, y: dy, w: 1.9, h: 0.3,
      fontFace: F.body, fontSize: 11, color: C.textMute, margin: 0,
    });
    s.addText(v, {
      x: 2.85, y: dy, w: 4.3, h: 0.3,
      fontFace: F.mono, fontSize: 11, color: C.text, margin: 0,
    });
    dy += 0.36;
  });

  // Result
  card(s, 7.5, 1.8, 5.2, 4.7, "2A1A14");
  accentBar(s, 7.5, 1.8, 4.7, C.fail);
  s.addText("ИТОГ", {
    x: 7.75, y: 1.9, w: 4.7, h: 0.3,
    fontFace: F.body, fontSize: 10, bold: true, color: C.fail, charSpacing: 3, margin: 0,
  });
  s.addText("Не работает.", {
    x: 7.75, y: 2.3, w: 4.7, h: 0.5,
    fontFace: F.head, fontSize: 22, bold: true, color: C.text, margin: 0,
  });
  s.addText("Каждое target-слово модель видела ~125 раз. Этого должно было хватить для запоминания. Но буквы всё равно путаются и переставляются.", {
    x: 7.75, y: 2.95, w: 4.7, h: 1.6,
    fontFace: F.body, fontSize: 12, color: C.text, margin: 0,
  });
  s.addText("Multi-seed тест: BASE 1/16 ≈ LoRA-v3 2/16 правильных слов.", {
    x: 7.75, y: 4.7, w: 4.7, h: 0.6,
    fontFace: F.mono, fontSize: 11, color: C.warn, margin: 0,
  });
  s.addText("→ дело не в данных и не в гиперпараметрах. Дело в самой архитектуре.", {
    x: 7.75, y: 5.45, w: 4.7, h: 0.95,
    fontFace: F.body, fontSize: 12, italic: true, color: C.accent, margin: 0,
  });

  pageFooter(s, next(), TOTAL);
}

// =========================================================================
// SLIDE 7 — DIAGNOSIS
// =========================================================================
{
  const s = darkSlide();
  slideHeader(s, "06 · Диагноз", "Почему LoRA не может научить SD рисовать буквы", C.fail);

  // Big quote / insight
  card(s, 0.6, 1.8, W - 1.2, 1.5, "2A1A14");
  accentBar(s, 0.6, 1.8, 1.5, C.fail);
  s.addText([
    { text: "CLIP tokenizer кодирует слово ", options: { fontSize: 18, color: C.text } },
    { text: "\"rabbit\"", options: { fontSize: 18, fontFace: F.mono, color: C.accent, bold: true } },
    { text: " как ", options: { fontSize: 18, color: C.text } },
    { text: "ОДИН", options: { fontSize: 18, color: C.fail, bold: true } },
    { text: " семантический токен (id=3329) — без посимвольной информации.", options: { fontSize: 18, color: C.text } },
  ], {
    x: 0.95, y: 1.95, w: W - 1.85, h: 1.2, margin: 0, valign: "middle",
  });

  // 3-column explanation
  const colW = (W - 1.2 - 0.6) / 3;
  const colY = 3.55;
  const colH = 2.95;
  const cols = [
    {
      title: "Что видит UNet",
      body: "На вход cross-attention приходит семантический эмбеддинг «rabbit-the-concept», а не последовательность r-a-b-b-i-t. UNet физически не получает информации о глифах.",
    },
    {
      title: "Что не может LoRA",
      body: "LoRA меняет проекции внимания внутри UNet. Но даже идеальные веса не достанут информации, которой нет во входном эмбеддинге.",
    },
    {
      title: "Системный лимит SD 1.5",
      body: "Это известное ограничение: SDXL/SD3/Flux частично решают за счёт больших T5/двух-энкодеров. Для SD 1.5 чистым LoRA — не решается.",
    },
  ];
  cols.forEach((c, i) => {
    const cx = 0.6 + i * (colW + 0.3);
    card(s, cx, colY, colW, colH);
    accentBar(s, cx, colY, colH, C.fail);
    s.addText(c.title, {
      x: cx + 0.25, y: colY + 0.15, w: colW - 0.4, h: 0.4,
      fontFace: F.head, fontSize: 14, bold: true, color: C.text, margin: 0,
    });
    s.addText(c.body, {
      x: cx + 0.25, y: colY + 0.65, w: colW - 0.4, h: colH - 0.85,
      fontFace: F.body, fontSize: 12, color: C.textMute, margin: 0,
    });
  });

  pageFooter(s, next(), TOTAL);
}

// =========================================================================
// SLIDE 8 — ControlNet + PIL
// =========================================================================
{
  const s = darkSlide();
  slideHeader(s, "07 · Финальное решение", "ControlNet + PIL: разделяем «что» и «как»");

  // 4-step pipeline
  const steps = [
    { n: "1", t: "Извлечь слово",     d: 'regex по кавычкам:\n/"([^"]+)"/' },
    { n: "2", t: "PIL рендер",        d: "RobotoSlab, чёрным по белому, по центру." },
    { n: "3", t: "cv2.Canny",          d: "Карта рёбер 512×512, бинарная." },
    { n: "4", t: "SD + ControlNet",   d: "sd-controlnet-canny\nЖёстко привязан к рёбрам." },
  ];
  const stepW = 2.85;
  const stepH = 2.2;
  const stepGap = 0.25;
  const totalStepsW = stepW * 4 + stepGap * 3;
  const stepX0 = (W - totalStepsW) / 2;
  steps.forEach((st, i) => {
    const x = stepX0 + i * (stepW + stepGap);
    card(s, x, 1.85, stepW, stepH);
    accentBar(s, x, 1.85, stepH, C.accent);
    // step number badge
    s.addShape(pres.shapes.OVAL, {
      x: x + 0.25, y: 2.0, w: 0.45, h: 0.45,
      fill: { color: C.accent }, line: { type: "none" },
    });
    s.addText(st.n, {
      x: x + 0.25, y: 2.0, w: 0.45, h: 0.45, align: "center", valign: "middle",
      fontFace: F.head, fontSize: 16, bold: true, color: C.bg, margin: 0,
    });
    s.addText(st.t, {
      x: x + 0.85, y: 2.05, w: stepW - 1.0, h: 0.4,
      fontFace: F.head, fontSize: 14, bold: true, color: C.text, margin: 0,
    });
    s.addText(st.d, {
      x: x + 0.25, y: 2.6, w: stepW - 0.4, h: 1.5,
      fontFace: F.body, fontSize: 11, color: C.textMute, margin: 0,
    });
  });

  // Insight
  card(s, 0.6, 4.4, W - 1.2, 1.8);
  accentBar(s, 0.6, 4.4, 1.8, C.accent);
  s.addText("Ключевая идея", {
    x: 0.85, y: 4.5, w: 5, h: 0.35,
    fontFace: F.body, fontSize: 11, bold: true, color: C.accent, charSpacing: 3, margin: 0,
  });
  s.addText([
    { text: "Что писать", options: { fontSize: 16, fontFace: F.mono, color: C.accent, bold: true } },
    { text: " — отдаём PIL'у (там ошибиться в буквах невозможно).\n", options: { fontSize: 16, color: C.text, breakLine: true } },
    { text: "Как выглядит сцена", options: { fontSize: 16, fontFace: F.mono, color: C.accent, bold: true } },
    { text: " — отдаём Stable Diffusion (стиль, освещение, фон, материал поверхности).\n\n", options: { fontSize: 16, color: C.text, breakLine: true } },
    { text: "ControlNet склеивает: SD рисует красивую сцену вокруг готовых букв, не пытаясь их «угадать».", options: { fontSize: 13, italic: true, color: C.textMute } },
  ], {
    x: 0.85, y: 4.9, w: W - 1.7, h: 1.25, margin: 0, paraSpaceAfter: 2,
  });

  pageFooter(s, next(), TOTAL);
}

// =========================================================================
// SLIDE 9 — pipeline example
// =========================================================================
{
  const s = darkSlide();
  slideHeader(s, "08 · Пример", "Пайплайн в действии: rabbit");

  // Three images side by side, with arrows + captions
  const imgW = 3.2, imgH = 3.2;
  const xs = [0.95, 5.05, 9.15];
  const captions = [
    { t: "PIL render",     sub: "render_text(\"rabbit\")" },
    { t: "Canny edges",    sub: "cv2.Canny(gray, 100, 200)" },
    { t: "SD + ControlNet", sub: "финальная картинка" },
  ];
  const paths = [
    "../outputs/controlnet/rabbit_test_text.png",
    "../outputs/controlnet/rabbit_test_canny.png",
    "../outputs/controlnet/rabbit_test.png",
  ];
  xs.forEach((x, i) => {
    // image frame
    s.addShape(pres.shapes.RECTANGLE, {
      x: x - 0.05, y: 1.95, w: imgW + 0.1, h: imgH + 0.1,
      fill: { color: i === 2 ? C.accent : C.rule }, line: { type: "none" },
    });
    s.addImage({ path: paths[i], x, y: 2.0, w: imgW, h: imgH });
    s.addText(captions[i].t, {
      x, y: 5.3, w: imgW, h: 0.4, align: "center",
      fontFace: F.head, fontSize: 15, bold: true,
      color: i === 2 ? C.accent : C.text, margin: 0,
    });
    s.addText(captions[i].sub, {
      x, y: 5.7, w: imgW, h: 0.35, align: "center",
      fontFace: F.mono, fontSize: 11, color: C.textMute, margin: 0,
    });
    if (i < 2) {
      s.addShape(pres.shapes.LINE, {
        x: x + imgW + 0.15, y: 1.95 + imgH / 2, w: 0.55, h: 0,
        line: { color: C.accent, width: 2.5, endArrowType: "triangle" },
      });
    }
  });

  s.addText('Промпт: a wooden sign that says "rabbit" hanging on a brick wall  ·  seed=7  ·  25 шагов  ·  guidance=7.5  ·  controlnet_scale=1.0', {
    x: 0.6, y: 6.5, w: W - 1.2, h: 0.4, align: "center",
    fontFace: F.mono, fontSize: 10, color: C.textDim, margin: 0,
  });

  pageFooter(s, next(), TOTAL);
}

// =========================================================================
// SLIDE 10 — results: rabbit + hello
// =========================================================================
function resultsSlide(words, kicker, title) {
  const s = darkSlide();
  slideHeader(s, kicker, title);

  // Legend
  s.addText([
    { text: "колонки: ", options: { fontSize: 10, color: C.textDim } },
    { text: "seed=7 · seed=11 · seed=23", options: { fontSize: 10, fontFace: F.mono, color: C.textMute } },
    { text: "    строки: ", options: { fontSize: 10, color: C.textDim } },
    { text: "BASE SD 1.5 · LoRA v3 · ", options: { fontSize: 10, fontFace: F.mono, color: C.textMute } },
    { text: "ControlNet+PIL", options: { fontSize: 10, fontFace: F.mono, color: C.accent, bold: true } },
  ], {
    x: 0.6, y: 1.55, w: W - 1.2, h: 0.3, margin: 0,
  });

  const imgW = 5.5, imgH = 6.18;  // aspect 960:1080 = 1:1.125
  const totalW = imgW * 2 + 0.4;
  const x0 = (W - totalW) / 2;
  words.forEach((w, i) => {
    const x = x0 + i * (imgW + 0.4);
    s.addImage({ path: `assets/grid_${w}.png`, x, y: 1.95, w: imgW, h: imgH });
  });

  pageFooter(s, next(), TOTAL);
}
resultsSlide(["rabbit", "hello"], "09 · Результаты (1/2)", "Сравнение 3 подходов: rabbit и hello");
resultsSlide(["coffee", "open"],   "09 · Результаты (2/2)", "Сравнение 3 подходов: coffee и open");

// =========================================================================
// SLIDE 12 — итоги
// =========================================================================
{
  const s = darkSlide();
  slideHeader(s, "10 · Выводы", "Что мы узнали");

  const items = [
    {
      n: "01",
      t: "LoRA не пробивает архитектурный лимит",
      d: "Три итерации дообучения SD 1.5 (v1, v2, v3) с разными датасетами и гиперпараметрами не решили задачу. Корень — в CLIP tokenizer, а не в данных.",
      c: C.warn,
    },
    {
      n: "02",
      t: "Capacity vs precision — не путать",
      d: "v2 показала: больше rank и шагов часто хуже. LoRA с большой capacity вытесняет pretraining SD из cross-attention и теряет общий «здравый смысл» о мире.",
      c: C.warn,
    },
    {
      n: "03",
      t: "ControlNet + PIL — правильная декомпозиция",
      d: "Разделили «какие буквы рисовать» (PIL — детерминированно) и «как выглядит сцена» (SD — творчески). Результат: 100% точность букв на 12/12 тестах.",
      c: C.accent,
    },
    {
      n: "04",
      t: "Неудачи — это тоже результат",
      d: "Эксперименты v1–v3 задокументированы (датасеты, конфиги, чекпоинты, multi-seed grid). Они показывают границу применимости pure-LoRA для text rendering.",
      c: C.textMute,
    },
  ];

  const cardW = (W - 1.2 - 0.4) / 2;
  const cardH = 2.4;
  items.forEach((it, i) => {
    const col = i % 2, row = Math.floor(i / 2);
    const x = 0.6 + col * (cardW + 0.4);
    const y = 1.75 + row * (cardH + 0.3);
    card(s, x, y, cardW, cardH);
    accentBar(s, x, y, cardH, it.c);
    s.addText(it.n, {
      x: x + 0.25, y: y + 0.18, w: 0.8, h: 0.45,
      fontFace: F.mono, fontSize: 22, bold: true, color: it.c, margin: 0,
    });
    s.addText(it.t, {
      x: x + 1.05, y: y + 0.2, w: cardW - 1.25, h: 0.55,
      fontFace: F.head, fontSize: 16, bold: true, color: C.text, margin: 0,
    });
    s.addText(it.d, {
      x: x + 0.25, y: y + 0.95, w: cardW - 0.5, h: cardH - 1.15,
      fontFace: F.body, fontSize: 12, color: C.textMute, margin: 0,
    });
  });

  pageFooter(s, next(), TOTAL);
}

// =========================================================================
// SLIDE 13 — стек
// =========================================================================
{
  const s = darkSlide();
  slideHeader(s, "11 · Технический стек", "Что лежит в репозитории");

  // Stack table
  card(s, 0.6, 1.8, 6.5, 5.0);
  accentBar(s, 0.6, 1.8, 5.0, C.accent);
  s.addText("Зависимости", {
    x: 0.85, y: 1.9, w: 6.0, h: 0.4,
    fontFace: F.head, fontSize: 16, bold: true, color: C.text, margin: 0,
  });
  const stack = [
    ["torch",                "2.x · MPS backend"],
    ["diffusers",            "0.31.0"],
    ["peft",                 "LoRA на UNet"],
    ["transformers",         "CLIP text encoder"],
    ["opencv-python-headless","4.13 · Canny"],
    ["Pillow",               "PIL рендер текста"],
    ["ControlNet",           "lllyasviel/sd-controlnet-canny"],
    ["base model",           "runwayml/stable-diffusion-v1-5"],
  ];
  let sy = 2.45;
  stack.forEach(([k, v]) => {
    s.addText(k, {
      x: 0.85, y: sy, w: 2.5, h: 0.32,
      fontFace: F.mono, fontSize: 12, color: C.accent, margin: 0,
    });
    s.addText(v, {
      x: 3.4, y: sy, w: 3.5, h: 0.32,
      fontFace: F.body, fontSize: 12, color: C.text, margin: 0,
    });
    sy += 0.4;
  });

  // Repo structure
  card(s, 7.3, 1.8, 5.4, 5.0);
  accentBar(s, 7.3, 1.8, 5.0, C.warn);
  s.addText("Структура репозитория", {
    x: 7.55, y: 1.9, w: 4.9, h: 0.4,
    fontFace: F.head, fontSize: 16, bold: true, color: C.text, margin: 0,
  });
  s.addText([
    { text: "configs/train_config.yaml\n", options: { fontFace: F.mono, fontSize: 11, color: C.text, breakLine: true } },
    { text: "data/generate_synthetic.py    ", options: { fontFace: F.mono, fontSize: 11, color: C.textMute } },
    { text: "# v1, v2\n", options: { fontFace: F.mono, fontSize: 10, color: C.textDim, breakLine: true } },
    { text: "data/generate_canonical.py    ", options: { fontFace: F.mono, fontSize: 11, color: C.textMute } },
    { text: "# v3\n", options: { fontFace: F.mono, fontSize: 10, color: C.textDim, breakLine: true } },
    { text: "src/train.py\n", options: { fontFace: F.mono, fontSize: 11, color: C.text, breakLine: true } },
    { text: "src/inference.py\n", options: { fontFace: F.mono, fontSize: 11, color: C.text, breakLine: true } },
    { text: "src/render_with_controlnet.py ", options: { fontFace: F.mono, fontSize: 11, color: C.accent } },
    { text: "# финал\n", options: { fontFace: F.mono, fontSize: 10, color: C.textDim, breakLine: true } },
    { text: "scripts/multiseed_test.py\n", options: { fontFace: F.mono, fontSize: 11, color: C.text, breakLine: true } },
    { text: "scripts/multiseed_3way.py     ", options: { fontFace: F.mono, fontSize: 11, color: C.accent } },
    { text: "# финал\n", options: { fontFace: F.mono, fontSize: 10, color: C.textDim, breakLine: true } },
    { text: "checkpoints_v3/final/         ", options: { fontFace: F.mono, fontSize: 11, color: C.textMute } },
    { text: "# LoRA v3\n", options: { fontFace: F.mono, fontSize: 10, color: C.textDim, breakLine: true } },
    { text: "outputs/3way_grid.png         ", options: { fontFace: F.mono, fontSize: 11, color: C.textMute } },
    { text: "# результат", options: { fontFace: F.mono, fontSize: 10, color: C.textDim } },
  ], {
    x: 7.55, y: 2.45, w: 4.9, h: 4.3, margin: 0, paraSpaceAfter: 2,
  });

  pageFooter(s, next(), TOTAL);
}

// ---------- write ----------
pres.writeFile({ fileName: "coursework_presentation.pptx" })
  .then((fn) => console.log("wrote", fn));
