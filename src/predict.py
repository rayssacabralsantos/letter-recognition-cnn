# ─────────────────────────────────────────────────────────────────────────────
# src/predict.py
# Predição sobre inputs aleatórios com visualização e métricas.
#
# Lógica de predição (aula 30/Abr):
#   imagem[28×28] → filtros Conv2D → MaxPool → Dense → Softmax(52) → argmax
#   Equivalente ao Bloco 9 da aula: a decisão final é feita pelo "limiar"
#   mais provável — aqui representado pelo argmax das 52 probabilidades.
# ─────────────────────────────────────────────────────────────────────────────

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

from config import MODEL_PATH, CLASSES, N_CLASSES
from src.utils import gerar_inputs_aleatorios


def prever(n_amostras: int = 20, modelo=None):
    """
    Gera inputs aleatórios, aplica o modelo e exibe os resultados.

    Parâmetros
    ----------
    n_amostras : quantidade de imagens aleatórias a gerar
    modelo     : modelo já carregado (opcional; se None, carrega de MODEL_PATH)

    Retorno
    -------
    resultados : lista de dicts com letra_real, letra_pred, confianca
    """
    # ── Carrega modelo ────────────────────────────────────────────────────────
    if modelo is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Modelo não encontrado em '{MODEL_PATH}'.\n"
                "Execute primeiro: python main.py --modo treinar"
            )
        modelo = load_model(MODEL_PATH)
        print(f"Modelo carregado de: {MODEL_PATH}")

    # ── Gera inputs aleatórios ────────────────────────────────────────────────
    print(f"\nGerando {n_amostras} inputs aleatórios...")
    X_rand, y_rand, nomes_rand = gerar_inputs_aleatorios(n_amostras)

    # ── Predição ──────────────────────────────────────────────────────────────
    # modelo.predict() retorna shape (n, 52) — uma probabilidade por classe
    probs     = modelo.predict(X_rand, verbose=0)
    preds_idx = np.argmax(probs, axis=1)          # índice da classe mais provável
    preds_let = [CLASSES[i] for i in preds_idx]   # letra correspondente
    confianca = np.max(probs, axis=1) * 100        # confiança em %

    # ── Exibe grade de resultados ─────────────────────────────────────────────
    cols = min(10, n_amostras)
    rows = int(np.ceil(n_amostras / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(cols * 1.9, rows * 2.5))
    axs = np.array(axs).flatten()

    for i in range(n_amostras):
        axs[i].imshow(X_rand[i].squeeze(), cmap="gray", vmin=0, vmax=1)
        correto = (preds_let[i] == nomes_rand[i])
        cor = "#27ae60" if correto else "#e74c3c"
        axs[i].set_title(
            f"Real: {nomes_rand[i]}\nPred: {preds_let[i]} ({confianca[i]:.0f}%)",
            color=cor, fontsize=8
        )
        axs[i].axis("off")

    for i in range(n_amostras, len(axs)):
        axs[i].axis("off")

    plt.suptitle("Predições — verde=correto | vermelho=erro", fontsize=12)
    plt.tight_layout()
    plt.savefig("predicoes_aleatorias.png", dpi=120)
    plt.show()

    # ── Top-5 de um exemplo ───────────────────────────────────────────────────
    _plotar_top5(X_rand[0], probs[0], nomes_rand[0])

    # ── Resumo no terminal ────────────────────────────────────────────────────
    acertos = sum(p == r for p, r in zip(preds_let, nomes_rand))
    print(f"\nAcertos: {acertos}/{n_amostras} ({acertos/n_amostras*100:.1f}%)")

    resultados = [
        {"letra_real": r, "letra_pred": p, "confianca": float(c)}
        for r, p, c in zip(nomes_rand, preds_let, confianca)
    ]
    return resultados


def _plotar_top5(imagem, probs, letra_real):
    """Plota a imagem e o gráfico de barras das 5 maiores probabilidades."""
    top5_idx  = np.argsort(probs)[::-1][:5]
    top5_let  = [CLASSES[i] for i in top5_idx]
    top5_prob = probs[top5_idx] * 100

    fig, axs = plt.subplots(1, 2, figsize=(11, 4))

    axs[0].imshow(imagem.squeeze(), cmap="gray")
    axs[0].set_title(f"Imagem de entrada\n(Letra real: '{letra_real}')", fontsize=12)
    axs[0].axis("off")

    cores = ["#2ecc71" if l == letra_real else "#3498db" for l in top5_let]
    axs[1].barh(top5_let[::-1], top5_prob[::-1], color=cores[::-1])
    axs[1].set_xlabel("Probabilidade (%)")
    axs[1].set_title("Top-5 probabilidades (Softmax)")
    axs[1].set_xlim(0, 110)
    for j, (val, lab) in enumerate(zip(top5_prob[::-1], top5_let[::-1])):
        axs[1].text(val + 1, j, f"{val:.1f}%", va="center", fontsize=10)

    plt.tight_layout()
    plt.savefig("top5_probabilidades.png", dpi=120)
    plt.show()


if __name__ == "__main__":
    prever()
