# ─────────────────────────────────────────────────────────────────────────────
# src/evaluate.py
# Métricas de desempenho: acurácia, precisão, recall, F1 e matriz de confusão.
# ─────────────────────────────────────────────────────────────────────────────

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from config import CLASSES, N_CLASSES


def avaliar(modelo, X_teste, y_teste_oh, y_teste):
    """
    Calcula e exibe todas as métricas de desempenho no conjunto de teste.

    Parâmetros
    ----------
    modelo      : modelo Keras treinado
    X_teste     : imagens de teste, shape (N, 28, 28, 1)
    y_teste_oh  : labels one-hot, shape (N, 52)
    y_teste     : labels inteiros, shape (N,)
    """
    print("\n" + "=" * 55)
    print("  MÉTRICAS DE DESEMPENHO — Conjunto de Teste")
    print("=" * 55)

    # ── Acurácia e Loss globais ────────────────────────────────────────────────
    loss, acc = modelo.evaluate(X_teste, y_teste_oh, verbose=0)
    print(f"\nLoss no Teste    : {loss:.4f}")
    print(f"Acurácia no Teste: {acc * 100:.2f}%\n")

    # ── Predições ─────────────────────────────────────────────────────────────
    y_pred_prob = modelo.predict(X_teste, verbose=0)
    y_pred      = np.argmax(y_pred_prob, axis=1)

    # ── Relatório por classe (Precisão / Recall / F1) ─────────────────────────
    print("Relatório por Classe:")
    print("-" * 55)
    print(classification_report(y_teste, y_pred, target_names=CLASSES, digits=3))

    # ── Acurácia por grupo ────────────────────────────────────────────────────
    _plotar_acuracia_por_grupo(y_pred, y_teste, acc)

    # ── Matriz de Confusão ────────────────────────────────────────────────────
    _plotar_matriz_confusao(y_pred, y_teste)

    # ── Pares com maior confusão ──────────────────────────────────────────────
    _exibir_maiores_confusoes(y_pred, y_teste)


def _plotar_acuracia_por_grupo(y_pred, y_teste, acc_geral):
    """Plota barra comparando acurácia em maiúsculas, minúsculas e geral."""
    mask_mai = y_teste < 26
    mask_min = y_teste >= 26

    acc_mai = np.mean(y_pred[mask_mai] == y_teste[mask_mai]) * 100
    acc_min = np.mean(y_pred[mask_min] == y_teste[mask_min]) * 100

    fig, ax = plt.subplots(figsize=(7, 4))
    grupos  = ["Maiúsculas (A–Z)", "Minúsculas (a–z)", "Geral"]
    valores = [acc_mai, acc_min, acc_geral * 100]
    cores   = ["#3498db", "#e74c3c", "#2ecc71"]

    bars = ax.bar(grupos, valores, color=cores, width=0.5)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Acurácia (%)")
    ax.set_title("Acurácia por Grupo de Letras")
    for bar, val in zip(bars, valores):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{val:.1f}%", ha="center", va="bottom",
                fontsize=12, fontweight="bold")

    plt.tight_layout()
    plt.savefig("acuracia_por_grupo.png", dpi=120)
    plt.show()

    print(f"Acurácia Maiúsculas : {acc_mai:.2f}%")
    print(f"Acurácia Minúsculas : {acc_min:.2f}%")
    print(f"Acurácia Geral      : {acc_geral * 100:.2f}%")


def _plotar_matriz_confusao(y_pred, y_teste):
    """Plota a matriz de confusão 52×52."""
    cm   = confusion_matrix(y_teste, y_pred)
    fig, ax = plt.subplots(figsize=(20, 18))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASSES)
    disp.plot(ax=ax, colorbar=True, xticks_rotation=45, values_format="d")
    ax.set_title("Matriz de Confusão — 52 Classes (A–Z e a–z)", fontsize=14, pad=15)
    plt.tight_layout()
    plt.savefig("matriz_confusao.png", dpi=100)
    plt.show()
    print("\nMatriz de confusão salva em: matriz_confusao.png")
    return cm


def _exibir_maiores_confusoes(y_pred, y_teste, top_n: int = 8):
    """Imprime os pares de letras com maior taxa de confusão."""
    cm = confusion_matrix(y_teste, y_pred)
    cm_sem_diag = cm.copy()
    np.fill_diagonal(cm_sem_diag, 0)

    idx_flat = np.argsort(cm_sem_diag, axis=None)[::-1][:top_n * 2]
    top = np.unravel_index(idx_flat, cm.shape)

    print(f"\nTop-{top_n} pares com maior confusão:")
    print("-" * 40)
    count = 0
    for i, j in zip(top[0], top[1]):
        if cm_sem_diag[i, j] > 0 and count < top_n:
            print(f"  Real '{CLASSES[i]}' → Pred '{CLASSES[j]}' : {cm_sem_diag[i, j]} vez(es)")
            count += 1


if __name__ == "__main__":
    # Uso direto: python src/evaluate.py (requer modelo treinado)
    from tensorflow.keras.models import load_model
    from src.utils import carregar_dados
    from config import MODEL_PATH

    _, _, X_teste, _, _, y_teste_oh, y_teste = carregar_dados(verbose=True)
    modelo = load_model(MODEL_PATH)
    avaliar(modelo, X_teste, y_teste_oh, y_teste)
