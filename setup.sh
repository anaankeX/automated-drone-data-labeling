#!/usr/bin/env bash
# Установка всех зависимостей для drone-benchmark.
# Запуск: bash setup.sh

set -e  # остановиться при первой ошибке

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

ok()   { echo -e "${GREEN}  ✓ $1${NC}"; }
warn() { echo -e "${YELLOW}  ! $1${NC}"; }
fail() { echo -e "${RED}  ✗ $1${NC}"; exit 1; }
step() { echo -e "\n── $1"; }

echo "╔════════════════════════════════════════════════════════════════╗"
echo "║              drone-benchmark  —  setup                        ║"
echo "╚════════════════════════════════════════════════════════════════╝"

# ── определяем pip-флаг ───────────────────────────────────────────────────────
# На Arch Linux / системном Python нужен --break-system-packages
PIP_FLAGS=""
if python -c "import sys; sys.exit(0 if sys.prefix == sys.base_prefix else 1)" 2>/dev/null; then
    # не внутри venv — пробуем добавить флаг
    if pip install --help 2>&1 | grep -q "break-system-packages"; then
        PIP_FLAGS="--break-system-packages"
        warn "Используем pip с --break-system-packages (системный Python)"
    fi
fi

# ── 1. Основные зависимости ───────────────────────────────────────────────────
step "1/5  Основные зависимости"
pip install -q ultralytics tqdm supervision opencv-python $PIP_FLAGS
pip install -q "transformers==4.48.0" $PIP_FLAGS
ok "ultralytics, supervision, transformers==4.48.0"

# ── 2. CLIP для YOLO-World ────────────────────────────────────────────────────
step "2/5  CLIP (YOLO-World)"
if python -c "import clip" 2>/dev/null; then
    ok "CLIP уже установлен"
else
    pip install -q "git+https://github.com/ultralytics/CLIP.git" $PIP_FLAGS
    ok "CLIP установлен"
fi

# ── 3. Grounding DINO ─────────────────────────────────────────────────────────
step "3/5  Grounding DINO"
if [ -d "GroundingDINO" ]; then
    ok "GroundingDINO/ уже есть — пропускаем клонирование"
else
    echo "  Клонирование репозитория..."
    git clone -q https://github.com/IDEA-Research/GroundingDINO.git
    ok "Склонировано"
fi

if python -c "import groundingdino" 2>/dev/null; then
    ok "groundingdino уже установлен"
else
    echo "  Установка (может занять минуту)..."
    pip install -q ninja $PIP_FLAGS
    pip install -q -e ./GroundingDINO --no-build-isolation $PIP_FLAGS
    ok "groundingdino установлен"
fi

# ── 4. Патч ms_deform_attn.py для работы без GPU ─────────────────────────────
step "4/5  Патч GroundingDINO для CPU-режима"
PATCH_TARGET="GroundingDINO/groundingdino/models/GroundingDINO/ms_deform_attn.py"

if [ ! -f "$PATCH_TARGET" ]; then
    fail "Файл $PATCH_TARGET не найден"
fi

# проверяем — наш патч уже применён (ищем именно нашу строку с and _C_AVAILABLE)
if grep -q "value.is_cuda and _C_AVAILABLE" "$PATCH_TARGET"; then
    ok "Патч уже применён"
else
    python - <<'PYEOF'
from pathlib import Path

path = Path("GroundingDINO/groundingdino/models/GroundingDINO/ms_deform_attn.py")
text = path.read_text()

# Откатываем файл к чистому состоянию если патч был применён частично
# (на случай если _C_AVAILABLE уже есть но без нашей логики)
import subprocess, sys
result = subprocess.run(
    ["git", "show", "HEAD:groundingdino/models/GroundingDINO/ms_deform_attn.py"],
    cwd="GroundingDINO", capture_output=True, text=True
)
if result.returncode == 0:
    text = result.stdout

# 1. Ищем импорт _C в любом виде и заменяем весь блок
import re
# убираем существующий try/except вокруг _C если есть
text = re.sub(
    r'try:\s*\n\s*from groundingdino import _C.*?(?=\n\S)',
    'from groundingdino import _C',
    text, flags=re.DOTALL
)

# 2. Вставляем наш патч
old = "from groundingdino import _C"
new = (
    "try:\n"
    "    from groundingdino import _C\n"
    "    _C_AVAILABLE = True\n"
    "except Exception:\n"
    "    _C_AVAILABLE = False\n"
    '    warnings.warn("Failed to load custom C++ ops. Running on CPU mode Only!")'
)
if old not in text:
    print("  WARN: импорт _C не найден, патч пропущен")
    sys.exit(0)

text = text.replace(old, new)

# 3. Добавляем проверку _C_AVAILABLE в условие CUDA
old2 = "if torch.cuda.is_available() and value.is_cuda:"
new2 = "if torch.cuda.is_available() and value.is_cuda and _C_AVAILABLE:"
text = text.replace(old2, new2)

path.write_text(text)
print("  Патч применён")
PYEOF
    ok "Патч применён"
fi

# ── 5. Веса Grounding DINO ────────────────────────────────────────────────────
step "5/5  Веса Grounding DINO"
WEIGHTS_DIR="GroundingDINO/weights"
WEIGHTS_FILE="$WEIGHTS_DIR/groundingdino_swint_ogc.pth"

mkdir -p "$WEIGHTS_DIR"

if [ -f "$WEIGHTS_FILE" ]; then
    ok "Веса уже скачаны ($WEIGHTS_FILE)"
else
    echo "  Скачивание весов (~900 МБ)..."
    wget -q --show-progress \
        -O "$WEIGHTS_FILE" \
        "https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth"
    ok "Веса скачаны"
fi

# ── Готово ────────────────────────────────────────────────────────────────────
echo ""
echo "╔════════════════════════════════════════════════════════════════╗"
echo "║  Установка завершена. Запуск:                                  ║"
echo "║                                                                ║"
echo "║    python -u pipeline.py                                       ║"
echo "║                                                                ║"
echo "╚════════════════════════════════════════════════════════════════╝"
echo ""
