# ─────────────────────────────────────────────────────────────────────────────
# main.py  —  Ponto de entrada do projeto
#
# Uso:
#   python main.py --modo treinar     → treina e salva o modelo
#   python main.py --modo prever      → gera inputs aleatórios e prediz
#   python main.py --modo avaliar     → exibe métricas no conjunto de teste
#   python main.py --modo completo    → executa tudo (padrão)
#
# VS Code: use as configurações em .vscode/launch.json para rodar via F5.
# ─────────────────────────────────────────────────────────────────────────────

import argparse
import os
import sys

# Garante que o diretório raiz esteja no path
sys.path.insert(0, os.path.dirname(__file__))


def main():
    parser = argparse.ArgumentParser(
        description="Reconhecimento de Letras (A–Z e a–z) com CNN"
    )
    parser.add_argument(
        "--modo",
        choices=["treinar", "prever", "avaliar", "completo"],
        default="completo",
        help="Modo de execução (padrão: completo)"
    )
    parser.add_argument(
        "--amostras",
        type=int,
        default=20,
        help="Número de inputs aleatórios para predição (padrão: 20)"
    )
    args = parser.parse_args()

    from config import MODEL_PATH

    # ── MODO: treinar ─────────────────────────────────────────────────────────
    if args.modo in ("treinar", "completo"):
        from src.train import treinar
        modelo, historico, dados = treinar()

    # ── MODO: avaliar ─────────────────────────────────────────────────────────
    if args.modo in ("avaliar", "completo"):
        from tensorflow.keras.models import load_model
        from src.utils import carregar_dados
        from src.evaluate import avaliar

        if args.modo == "avaliar":
            # Carrega modelo salvo e regera dados de teste
            modelo = load_model(MODEL_PATH)
            _, _, X_teste, _, _, y_teste_oh, y_teste = carregar_dados(verbose=True)
        else:
            # Usa modelo e dados já em memória do treino
            _, _, X_teste, _, _, y_teste_oh, y_teste = dados

        avaliar(modelo, X_teste, y_teste_oh, y_teste)

    # ── MODO: prever ──────────────────────────────────────────────────────────
    if args.modo in ("prever", "completo"):
        from src.predict import prever

        if args.modo == "prever":
            # Carrega modelo salvo
            prever(n_amostras=args.amostras)
        else:
            prever(n_amostras=args.amostras, modelo=modelo)

    print("\nConcluído.")


if __name__ == "__main__":
    main()
