# ─────────────────────────────────────────────────────────────────────────────
# src/model.py
# Definição da arquitetura CNN para reconhecimento de letras.
#
# Este arquivo estava VAZIO no projeto original (letter-recognition.rar).
# Implementação completa baseada nos fundamentos da aula de 30/Abr:
#   - Bloco 7: filtros/kernels → aqui aprendidos automaticamente pelas Conv2D
#   - Bloco 8: detecção de bordas → equivalente às primeiras camadas Conv2D
#   - Bloco 9: segmentação/decisão → equivalente ao Softmax final
# ─────────────────────────────────────────────────────────────────────────────

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from tensorflow import keras
from tensorflow.keras import layers

from config import IMG_SIZE, IMG_CHANNELS, N_CLASSES


def criar_modelo(n_classes: int = N_CLASSES) -> keras.Model:
    """
    Cria e compila a CNN para reconhecimento de 52 letras (A–Z e a–z).

    Arquitetura
    -----------
    Entrada: 28 × 28 × 1  (imagem em escala de cinza)
        │
        ├─ Conv2D(32, 3×3) + ReLU  → detecta bordas e traços simples
        ├─ BatchNorm + MaxPool(2×2) → 28×28 → 14×14
        │
        ├─ Conv2D(64, 3×3) + ReLU  → combina padrões de traços
        ├─ BatchNorm + MaxPool(2×2) → 14×14 → 7×7
        │
        ├─ Conv2D(128, 3×3) + ReLU → reconhece formas completas de letras
        ├─ BatchNorm
        │
        ├─ Flatten
        ├─ Dense(256) + ReLU + Dropout(0.4)
        └─ Dense(52) + Softmax     → probabilidade para cada letra

    Retorno
    -------
    Modelo Keras compilado, pronto para model.fit().
    """
    modelo = keras.Sequential([

        # ── Bloco Convolucional 1 ─────────────────────────────────────────
        # 32 filtros 3×3: aprendem bordas horizontais, verticais e diagonais
        # (análogo ao kernel_nitidez do Bloco 7 da aula, mas aprendido)
        layers.Conv2D(
            32, (3, 3),
            activation="relu",
            padding="same",
            input_shape=(IMG_SIZE, IMG_SIZE, IMG_CHANNELS),
            name="conv1"
        ),
        layers.BatchNormalization(name="bn1"),
        layers.MaxPooling2D((2, 2), name="pool1"),   # 28×28 → 14×14

        # ── Bloco Convolucional 2 ─────────────────────────────────────────
        # 64 filtros: combinam as bordas do bloco anterior em padrões
        # (curvas, ângulos, serifs — partes de letras)
        layers.Conv2D(64, (3, 3), activation="relu", padding="same", name="conv2"),
        layers.BatchNormalization(name="bn2"),
        layers.MaxPooling2D((2, 2), name="pool2"),   # 14×14 → 7×7

        # ── Bloco Convolucional 3 ─────────────────────────────────────────
        # 128 filtros: reconhecem formas completas de letras
        layers.Conv2D(128, (3, 3), activation="relu", padding="same", name="conv3"),
        layers.BatchNormalization(name="bn3"),

        # ── Classificador ────────────────────────────────────────────────
        layers.Flatten(name="flatten"),

        # Camada densa: combina todas as características extraídas
        layers.Dense(256, activation="relu", name="dense1"),

        # Dropout: desativa 40% dos neurônios aleatoriamente no treino
        # → evita overfitting (memorização em vez de generalização)
        layers.Dropout(0.4, name="dropout"),

        # Saída: 52 probabilidades (uma por letra), soma = 1.0
        layers.Dense(n_classes, activation="softmax", name="saida"),

    ], name="CNN_Reconhecimento_Letras")

    modelo.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return modelo
