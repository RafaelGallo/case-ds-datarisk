# Datarisk Case — Predição de Inadimplência de Crédito

![Python](https://img.shields.io/badge/Python-3.11-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3.2-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0.3-red)
![LightGBM](https://img.shields.io/badge/LightGBM-4.1.0-green)
![pandas](https://img.shields.io/badge/pandas-2.1.4-150458)
![Status](https://img.shields.io/badge/status-concluído-brightgreen)

## Visão Geral

Solução completa de predição de inadimplência de crédito para pessoa física, desenvolvida como case técnico para a Datarisk. O projeto cobre desde a definição da variável target até a geração das previsões para novos contratos, passando por análise exploratória, feature engineering, tratamento de outliers, balanceamento de classes e comparação de modelos.

## Problema de Negócio

Um banco de grande porte busca reduzir seus índices de inadimplência na concessão de empréstimos para pessoa física. O objetivo é desenvolver um modelo preditivo capaz de estimar, em tempo real, a probabilidade de inadimplência de contratos de crédito no momento da solicitação.

## Definição do Target

Foi adotada a definição **EVER15MOB03** — cliente que apresentou atraso superior a 15 dias em qualquer parcela dentro dos primeiros 3 meses do contrato. Essa definição foi escolhida por:

- Capturar inadimplência precoce, relevante para decisão de concessão em tempo real
- Gerar uma taxa de inadimplência de 2.27% — mais representativa que o FPD (0.42%) e mais sensível que o OVER60MOB06
- Ser construída exclusivamente com dados disponíveis antes da concessão, evitando data leakage

## Estrutura do Projeto

```
datarisk-case-ds-master/
├── data/                          # bases brutas (não versionadas)
│   ├── base_cadastral.parquet
│   ├── base_submissao.parquet
│   ├── historico_emprestimos.parquet
│   ├── historico_parcelas.parquet
│   └── dicionario_dados.csv
├── output/                        # arquivos gerados (não versionados)
│   ├── base_modelagem.parquet
│   ├── base_submissao_etl.parquet
│   ├── feature_columns.csv
│   ├── resumo_etl.csv
│   └── submissao_case.csv
├── models/                        # modelos treinados (não versionados)
│   └── logistic_regression.pkl
├── src/
│   ├── etl.py                     # pipeline de ETL e feature engineering
│   ├── modelagem.py               # treinamento e avaliação dos modelos
│   ├── submissao.py               # geração do arquivo de submissão
│   └── main.py                    # orquestrador do pipeline completo
├── notebooks/
│   ├── etl.ipynb                  # exploração e ETL interativo
│   ├── modelagem.ipynb            # modelagem interativa
│   └── eda.ipynb                  # análise exploratória de dados
├── requirements.txt
└── README.md
```

## Bases de Dados

| Base | Descrição | Linhas | Chave |
|---|---|---|---|
| `base_cadastral.parquet` | Dados demográficos e socioeconômicos dos clientes | 40.000 | `id_cliente` |
| `base_submissao.parquet` | Contratos para previsão | 40.000 | `id_cliente` |
| `historico_emprestimos.parquet` | Histórico de contratos anteriores | 186.890 | `id_contrato` |
| `historico_parcelas.parquet` | Histórico de pagamentos por parcela | 1.390.978 | `id_contrato` |

## Pipeline

### 1. ETL (`src/etl.py`)

- Carregamento e validação das 4 bases
- Conversão de colunas de data
- Construção do target EVER15MOB03
- Feature engineering do histórico de empréstimos por contrato
- Feature engineering do histórico de pagamentos por contrato
- Join com dados cadastrais
- Tratamento consistente de nulos entre treino e submissão
- Salvamento das bases processadas em `output/`

### 2. Análise Exploratória (`notebooks/eda.ipynb`)

- Distribuição das variáveis numéricas e categóricas
- Matriz de correlação
- 8 perguntas de negócio respondidas com visualizações
- Análise de indicadores de fraude
- Análise de scores comportamentais

### 3. Modelagem (`notebooks/modelagem.ipynb`)

- Tratamento de outliers via Z-score com capping
- Balanceamento de classes com SMOTE (treino apenas)
- Busca do melhor K para KNN
- Busca da melhor profundidade para Decision Tree
- Busca do melhor n_estimators para Random Forest
- Otimização de hiperparâmetros da Logistic Regression
- Treinamento de 8 modelos com barra de progresso
- Avaliação com ROC-AUC, Average Precision, Acurácia, F1, Precision e Recall
- Calibração dos top 3 modelos (isotonic e sigmoid)
- Verificação de overfitting e data leakage
- Feature importance dos modelos baseados em árvore

### 4. Submissão (`src/submissao.py`)

- Carregamento do modelo final (Logistic Regression)
- Aplicação do pipeline de pré-processamento na base de submissão
- Geração do `submissao_case.csv` com 40.000 clientes

## Modelos Avaliados

| Modelo | ROC-AUC | Recall Inadimplente | F1 Inadimplente |
|---|---|---|---|
| **Logistic Regression** | **0.6581** | **0.7668** | **0.0652** |
| XGBoost | 0.6425 | 0.4286 | 0.0685 |
| LightGBM | 0.6416 | 0.0189 | 0.0274 |
| Random Forest | 0.6184 | 0.0105 | 0.0162 |
| Gradient Boosting | 0.6176 | 0.0525 | 0.0427 |
| Decision Tree | 0.6016 | 0.2773 | 0.0607 |
| KNN | 0.5710 | 0.3971 | 0.0549 |

O modelo escolhido foi a **Logistic Regression** por apresentar o melhor ROC-AUC e o maior recall para a classe inadimplente — métrica prioritária para o banco, que busca identificar o maior número possível de inadimplentes antes da concessão.

## Política de Crédito

Com base nas probabilidades geradas pelo modelo, é proposta a seguinte política de crédito:

| Faixa de Probabilidade | Classificação | Decisão Sugerida |
|---|---|---|
| < 20% | Baixo risco | Aprovar |
| 20% a 40% | Médio risco | Aprovar com análise adicional |
| 40% a 60% | Alto risco | Solicitar garantias ou reduzir valor |
| > 60% | Crítico | Recusar |

## Como Executar

### Pré-requisitos

```bash
conda create -n datarisk python=3.11
conda activate datarisk
pip install -r requirements.txt
```

### Rodar o pipeline completo

```bash
python src/main.py
```

### Rodar etapas individualmente

```bash
python src/etl.py
python src/modelagem.py
python src/submissao.py
```

## Entregáveis

- `output/submissao_case.csv` — previsões para os 40.000 clientes da base de submissão
- `src/etl.py` — pipeline reprodutível de ETL
- `notebooks/` — notebooks com toda a análise e modelagem documentada
- `requirements.txt` — dependências do projeto

## Requisitos

```
pandas==2.1.4
numpy==1.26.2
matplotlib==3.8.2
seaborn==0.13.1
scikit-learn==1.3.2
xgboost==2.0.3
lightgbm==4.1.0
imbalanced-learn==0.11.0
scipy==1.11.4
joblib==1.3.2
pyarrow==14.0.1
tqdm==4.66.1
```

**Python:** 3.11