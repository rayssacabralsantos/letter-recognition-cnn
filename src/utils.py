# ─────────────────────────────────────────────────────────────────────────────
# src/utils.py
# Geração sintética do dataset e pré-processamento.
#
# Contexto (aula 30/Abr):
#   - Bloco 1: imagem como matriz numérica
#   - Bloco 4: conversão para escala de cinza
#   - Bloco 5: normalização (÷255 → [0, 1])
# ─────────────────────────────────────────────────────────────────────────────

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.model_selection import train_test_split
from tensorflow import keras

from config import (
    IMG_SIZE, IMG_CHANNELS, N_POR_CLASSE,
    CLASSES, N_CLASSES,
    TEST_SPLIT, VAL_SPLIT, RANDOM_SEED
)


# ─── Fonte padrão ─────────────────────────────────────────────────────────────
_FONTES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
]


def _obter_fonte(tamanho: int) -> ImageFont.ImageFont:
    """Tenta carregar uma fonte TrueType; usa a fonte padrão como fallback."""
    for caminho in _FONTES:
        if os.path.exists(caminho):
            return ImageFont.truetype(caminho, tamanho)
    return ImageFont.load_default()


# ─── Geração de uma única imagem ──────────────────────────────────────────────
def gerar_imagem_letra(
    letra: str,
    tamanho_fonte: int = 18,
    offset_x: int = 0,
    offset_y: int = 0,
    ruido: float = 0.0
) -> np.ndarray:
    """
    Gera um array 28×28 (float32, valores em [0,1]) com a letra desenhada.

    Parâmetros
    ----------
    letra        : caractere a desenhar
    tamanho_fonte: tamanho da fonte em pontos
    offset_x/y   : deslocamento em pixels do centro
    ruido        : desvio padrão do ruído gaussiano adicionado

    Retorno
    -------
    Array shape (28, 28) com valores normalizados [0, 1].
    """
    img  = Image.new("L", (IMG_SIZE, IMG_SIZE), color=255)   # fundo branco
    draw = ImageDraw.Draw(img)
    fonte = _obter_fonte(tamanho_fonte)

    # Centraliza a letra na imagem
    bbox = draw.textbbox((0, 0), letra, font=fonte)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    x = (IMG_SIZE - w) // 2 + offset_x
    y = (IMG_SIZE - h) // 2 + offset_y

    draw.text((x, y), letra, fill=0, font=fonte)   # letra preta

    arr = np.array(img, dtype=np.float32) / 255.0  # normaliza [0, 1]

    if ruido > 0:
        arr += np.random.normal(0, ruido, arr.shape)
        arr = np.clip(arr, 0.0, 1.0)

    return arr


# ─── Geração do dataset completo ──────────────────────────────────────────────
def gerar_dataset(n_por_classe: int = N_POR_CLASSE, verbose: bool = True):
    """
    Gera o dataset sintético completo (52 classes × n_por_classe imagens).

    Retorno
    -------
    X : ndarray shape (N, 28, 28, 1), float32
    y : ndarray shape (N,), int32
    """
    np.random.seed(RANDOM_SEED)
    X, y = [], []

    for idx, letra in enumerate(CLASSES):
        for _ in range(n_por_classe):
            tam   = np.random.randint(14, 22)
            ox    = np.random.randint(-3, 4)
            oy    = np.random.randint(-3, 4)
            ruido = np.random.uniform(0.0, 0.08)

            img = gerar_imagem_letra(letra, tamanho_fonte=tam,
                                     offset_x=ox, offset_y=oy, ruido=ruido)
            X.append(img)
            y.append(idx)

    X = np.array(X, dtype=np.float32).reshape(-1, IMG_SIZE, IMG_SIZE, IMG_CHANNELS)
    y = np.array(y, dtype=np.int32)

    if verbose:
        print(f"Dataset gerado: {X.shape[0]} imagens | {N_CLASSES} classes")

    return X, y


# ─── Divisão treino / validação / teste ───────────────────────────────────────
def carregar_dados(n_por_classe: int = N_POR_CLASSE, verbose: bool = True):
    """
    Gera o dataset e divide em treino, validação e teste.
    Os labels são convertidos para one-hot encoding.

    Retorno
    -------
    (X_treino, X_val, X_teste, y_treino_oh, y_val_oh, y_teste_oh, y_teste)
    """
    X, y = gerar_dataset(n_por_classe, verbose=verbose)

    # 1ª divisão: separa o conjunto de teste
    X_tv, X_teste, y_tv, y_teste = train_test_split(
        X, y, test_size=TEST_SPLIT, random_state=RANDOM_SEED, stratify=y
    )

    # 2ª divisão: separa validação do treino
    X_treino, X_val, y_treino, y_val = train_test_split(
        X_tv, y_tv, test_size=VAL_SPLIT, random_state=RANDOM_SEED, stratify=y_tv
    )

    # One-hot encoding
    y_treino_oh = keras.utils.to_categorical(y_treino, N_CLASSES)
    y_val_oh    = keras.utils.to_categorical(y_val,    N_CLASSES)
    y_teste_oh  = keras.utils.to_categorical(y_teste,  N_CLASSES)

    if verbose:
        print(f"  Treino    : {X_treino.shape[0]} amostras")
        print(f"  Validação : {X_val.shape[0]} amostras")
        print(f"  Teste     : {X_teste.shape[0]} amostras")

    return X_treino, X_val, X_teste, y_treino_oh, y_val_oh, y_teste_oh, y_teste


# ─── Geração de inputs aleatórios para predição ───────────────────────────────
def gerar_inputs_aleatorios(n: int = 20):
    """
    Gera n imagens aleatórias com variações extremas (caso difícil para o modelo).

    Retorno
    -------
    X_rand : ndarray shape (n, 28, 28, 1)
    y_rand : ndarray shape (n,)  — índices das classes reais
    nomes  : list[str]           — letra correspondente a cada índice
    """
    np.random.seed(None)   # seed diferente a cada chamada
    X_rand, y_rand, nomes = [], [], []

    for _ in range(n):
        idx   = np.random.randint(0, N_CLASSES)
        letra = CLASSES[idx]

        tam   = np.random.randint(12, 24)
        ox    = np.random.randint(-4, 5)
        oy    = np.random.randint(-4, 5)
        ruido = np.random.uniform(0.0, 0.15)

        img = gerar_imagem_letra(letra, tamanho_fonte=tam,
                                 offset_x=ox, offset_y=oy, ruido=ruido)
        X_rand.append(img)
        y_rand.append(idx)
        nomes.append(letra)

    X_rand = np.array(X_rand, dtype=np.float32).reshape(-1, IMG_SIZE, IMG_SIZE, IMG_CHANNELS)
    return X_rand, np.array(y_rand), nomes
