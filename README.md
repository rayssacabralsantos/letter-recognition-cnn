# Reconhecimento de Letras com CNN

Projeto da disciplina de Inteligencia Artificial.
Identifica letras **maiúsculas (A–Z)** e **minúsculas (a–z)** usando uma Rede Neural Convolucional.

---

## Integrantes do Grupo

| Nome                            | RA         |
| ------------------------------- | ---------- |
| Carlos Eduardo M. M. M. Benigin | RA-G030BI5 |
| Isabella Bonjani Gonçalves      | RA-R091HF0 |
| Rayssa Cabral Santos            | RA-F3581G3 |

---

## Estrutura do Projeto

```
letter-recognition/
├── config.py              # parâmetros globais (tamanho, épocas, etc.)
├── main.py                # ponto de entrada (--modo treinar/prever/avaliar/completo)
├── requirements.txt
├── .vscode/
│   ├── launch.json        # configurações de execução no VS Code
│   └── settings.json
└── src/
    ├── __init__.py
    ├── model.py           # arquitetura CNN
    ├── utils.py           # geração sintética de dados
    ├── train.py           # pipeline de treinamento
    ├── predict.py         # predição com visualização
    └── evaluate.py        # métricas de desempenho
```

---

## Como Rodar

### 1. Instale as dependências

```bash
pip install -r requirements.txt
```

### 2. Execute

**Via terminal:**

```bash
# Pipeline completo (treinar + avaliar + prever)
python main.py --modo completo

# Apenas treinar
python main.py --modo treinar

# Apenas avaliar (requer modelo treinado)
python main.py --modo avaliar

# Apenas prever com inputs aleatórios
python main.py --modo prever --amostras 20
```

---

## Pipeline

```
Geração Sintética → Pré-processamento → CNN → Treinamento → Métricas → Predição
     (utils.py)        (utils.py)      (model.py)  (train.py)  (evaluate.py)  (predict.py)
```

### Arquitetura CNN

```
Entrada 28×28×1
    ↓
Conv2D(32) + BatchNorm + MaxPool   → detecta bordas e traços
    ↓
Conv2D(64) + BatchNorm + MaxPool   → combina padrões
    ↓
Conv2D(128) + BatchNorm            → formas de letras
    ↓
Flatten → Dense(256) → Dropout(0.4)
    ↓
Dense(52) + Softmax                → probabilidade por letra
```

### Conexão com a Aula (30/Abr)

| Conceito da Aula              | Uso no Projeto                  |
| ----------------------------- | ------------------------------- |
| Imagem como matriz (Bloco 1)  | Cada imagem = array `28×28×1`   |
| Escala de cinza (Bloco 4)     | Dataset gerado em modo `L`      |
| Normalização ÷255 (Bloco 5)   | Valores em `[0, 1]`             |
| Filtros/Kernels (Bloco 7)     | Aprendidos pelas camadas Conv2D |
| Detecção de bordas (Bloco 8)  | Primeira camada Conv2D          |
| Segmentação/Decisão (Bloco 9) | Softmax + argmax                |

---

## Saídas Geradas

| Arquivo                    | Conteúdo                                |
| -------------------------- | --------------------------------------- |
| `src/model.keras`          | Modelo treinado                         |
| `curvas_treinamento.png`   | Loss e acurácia por época               |
| `predicoes_aleatorias.png` | Grade com inputs aleatórios e predições |
| `top5_probabilidades.png`  | Distribuição Softmax de um exemplo      |
| `acuracia_por_grupo.png`   | Maiúsculas vs Minúsculas vs Geral       |
| `matriz_confusao.png`      | Matriz 52×52                            |

---

## Configurações (`config.py`)

| Parâmetro      | Valor padrão | Descrição                                         |
| -------------- | ------------ | ------------------------------------------------- |
| `IMG_SIZE`     | 28           | Dimensão das imagens (px)                         |
| `N_POR_CLASSE` | 150          | Imagens geradas por letra                         |
| `EPOCHS`       | 30           | Máximo de épocas (EarlyStopping pode parar antes) |
| `BATCH_SIZE`   | 64           | Tamanho do mini-batch                             |

---

## Práticas de Código (Git)

Commits seguem a convenção `feat:` / `fix:` / `docs:`:

```
feat: add data generation pipeline
feat: implement CNN model architecture
feat: add training with early stopping
feat: add evaluation metrics and confusion matrix
docs: update README with results
```

---

Manual de Execução — Letter Recognition CNN

PRÉ-REQUISITOS (fazer uma vez só)

1. Instalar o Python 3.11

Baixe em: https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe
Na instalação, marque "Add Python to PATH"

2. Liberar execução de scripts no PowerShell (fazer uma vez só)
   powershellSet-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
   Digite S quando pedir confirmação.

TODA VEZ QUE FOR USAR O PROJETO 3. Abrir o PowerShell e navegar até a pasta do projeto
powershellcd 4. Criar o ambiente virtual (fazer uma vez só, na primeira vez)
powershellC:python.exe -m venv venv 5. Ativar o ambiente virtual (fazer toda vez que abrir o PowerShell)
powershell.\venv\Scripts\Activate.ps1
O terminal vai mostrar (venv) no início — sinal que está ativo. 6. Instalar as dependências (fazer uma vez só, na primeira vez)
powershell.\venv\Scripts\python.exe -m pip install -r requirements.txt
Aguarde terminar.

RODANDO O PROJETO
Pipeline completo (treinar + avaliar + prever) — use sempre esse:
powershell.\venv\Scripts\python.exe main.py --modo completo
Ou separado, se quiser rodar cada etapa individualmente:
powershell# Só treinar e salvar o modelo
.\venv\Scripts\python.exe main.py --modo treinar

# Só ver as métricas (precisa ter treinado antes)

.\venv\Scripts\python.exe main.py --modo avaliar

# Só prever com inputs aleatórios (precisa ter treinado antes)

.\venv\Scripts\python.exe main.py --modo prever --amostras 20
