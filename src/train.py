# ─────────────────────────────────────────────────────────────────────────────
# src/train.py
# Pipeline de treinamento do modelo CNN.
# ─────────────────────────────────────────────────────────────────────────────

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import matplotlib.pyplot as plt
from tensorflow import keras

from config import EPOCHS, BATCH_SIZE, PATIENCE_EARLY_STOP, PATIENCE_LR, MODEL_PATH
from src.model import criar_modelo
from src.utils import carregar_dados


def treinar(salvar_graficos: bool = True):
    """
    Executa o pipeline completo de treinamento.

    Etapas
    ------
    1. Carrega/gera os dados
    2. Cria o modelo CNN
    3. Define callbacks (EarlyStopping + ReduceLROnPlateau)
    4. Treina com model.fit()
    5. Salva o modelo em MODEL_PATH
    6. Plota curvas de loss e acurácia

    Retorno
    -------
    modelo    : modelo treinado
    historico : objeto History do Keras
    dados     : tupla com os conjuntos de dados
    """
    print("=" * 55)
    print("  ETAPA 1 — Carregando dados")
    print("=" * 55)
    X_treino, X_val, X_teste, y_treino_oh, y_val_oh, y_teste_oh, y_teste = carregar_dados()

    print("\n" + "=" * 55)
    print("  ETAPA 2 — Criando modelo")
    print("=" * 55)
    modelo = criar_modelo()
    modelo.summary()

    print("\n" + "=" * 55)
    print("  ETAPA 3 — Treinando")
    print("=" * 55)

    callbacks = [
        # Para o treinamento se val_accuracy não melhorar por PATIENCE_EARLY_STOP épocas
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=PATIENCE_EARLY_STOP,
            restore_best_weights=True,
            verbose=1
        ),
        # Reduz o learning rate à metade se val_loss estagnar
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=PATIENCE_LR,
            min_lr=1e-6,
            verbose=1
        ),
    ]

    historico = modelo.fit(
        X_treino, y_treino_oh,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_val, y_val_oh),
        callbacks=callbacks,
        verbose=1
    )

    print("\n" + "=" * 55)
    print("  ETAPA 4 — Salvando modelo")
    print("=" * 55)
    modelo.save(MODEL_PATH)
    print(f"Modelo salvo em: {MODEL_PATH}")

    # ── Curvas de treinamento ─────────────────────────────────────────────────
    if salvar_graficos:
        _plotar_historico(historico)

    dados = (X_treino, X_val, X_teste, y_treino_oh, y_val_oh, y_teste_oh, y_teste)
    return modelo, historico, dados


def _plotar_historico(historico):
    """Plota e salva as curvas de loss e acurácia."""
    fig, axs = plt.subplots(1, 2, figsize=(14, 4))

    axs[0].plot(historico.history["accuracy"],     label="Treino")
    axs[0].plot(historico.history["val_accuracy"], label="Validação")
    axs[0].set_title("Acurácia por época")
    axs[0].set_xlabel("Época")
    axs[0].set_ylabel("Acurácia")
    axs[0].legend()
    axs[0].grid(True)

    axs[1].plot(historico.history["loss"],     label="Treino")
    axs[1].plot(historico.history["val_loss"], label="Validação")
    axs[1].set_title("Loss por época")
    axs[1].set_xlabel("Época")
    axs[1].set_ylabel("Loss")
    axs[1].legend()
    axs[1].grid(True)

    plt.tight_layout()
    plt.savefig("curvas_treinamento.png", dpi=120)
    plt.show()
    print("Gráfico salvo em: curvas_treinamento.png")


if __name__ == "__main__":
    treinar()
