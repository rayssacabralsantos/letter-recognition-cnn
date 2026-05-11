# ─────────────────────────────────────────────────────────────────────────────
# config.py
# Parâmetros globais do projeto. Altere aqui para ajustar o comportamento
# de todos os módulos sem precisar editar cada arquivo.
# ─────────────────────────────────────────────────────────────────────────────

import string

# ── Imagem ────────────────────────────────────────────────────────────────────
IMG_SIZE = 28           # largura e altura das imagens (pixels)
IMG_CHANNELS = 1        # 1 = escala de cinza

# ── Dataset ───────────────────────────────────────────────────────────────────
N_POR_CLASSE = 150      # imagens geradas por letra (150 × 52 = 7.800 total)
TEST_SPLIT   = 0.10     # 10% para teste
VAL_SPLIT    = 0.11     # ~10% do total para validação (11% dos 90% restantes)
RANDOM_SEED  = 42

# ── Classes ───────────────────────────────────────────────────────────────────
# 26 maiúsculas (A–Z) + 26 minúsculas (a–z) = 52 classes
CLASSES   = list(string.ascii_uppercase) + list(string.ascii_lowercase)
N_CLASSES = len(CLASSES)   # 52

# ── Treinamento ───────────────────────────────────────────────────────────────
EPOCHS     = 30
BATCH_SIZE = 64
PATIENCE_EARLY_STOP = 5    # épocas sem melhora antes de parar
PATIENCE_LR         = 3    # épocas sem melhora antes de reduzir LR

# ── Arquivos ──────────────────────────────────────────────────────────────────
MODEL_PATH = "src/model.keras"
