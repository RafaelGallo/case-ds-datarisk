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

## Resultado Análise de dados

**Taxa de Inadimplência por Faixa de Valor de Crédito**

![descricao](https://raw.githubusercontent.com/RafaelGallo/case-ds-datarisk/main/img/10.png)

O gráfico revela uma relação inversa clara entre o valor do crédito e a taxa de inadimplência — quanto maior o crédito concedido, menor a probabilidade de inadimplência.

Principais observações: Clientes na faixa mais baixa (até R$27.247) apresentam a maior taxa de inadimplência, acima de 3.4% — significativamente acima da taxa média geral de 2.27% representada pela linha tracejada azul. Isso sugere que contratos de menor valor estão associados a perfis de maior risco, possivelmente clientes com menor renda ou histórico de crédito mais fraco.
Entre R$27.247 e R$99.441 a taxa cai progressivamente, convergindo para a média geral por volta da faixa de R$76.410 a R$99.441. Esse é o ponto de equilíbrio onde o risco do cliente se aproxima do comportamento médio da carteira.
A partir de R$176.485 a taxa cai abruptamente, chegando a apenas 0.6% na faixa acima de R$481.185. Clientes que acessam créditos de alto valor tendem a ter perfil financeiro mais sólido — maior renda, histórico de crédito mais limpo e maior comprometimento com o pagamento.

Implicação para a política de crédito: O valor do crédito é um bom preditor de risco e deve ser considerado na definição de thresholds de aprovação. Contratos de baixo valor merecem análise mais criteriosa, enquanto contratos de alto valor podem receber condições mais favoráveis dado o menor risco histórico observado.

**Quantidade de Contratos por Alerta Antifraude**

![](https://github.com/RafaelGallo/case-ds-datarisk/blob/main/img/11.png?raw=true)

O gráfico mostra a distribuição dos alertas antifraude identificados na base, revelando os principais padrões de risco comportamental e financeiro da carteira.
Principais observações: alerta_comprometimento_alto é o alerta mais frequente com aproximadamente 75.000 contratos — indica clientes cujo valor da parcela representa uma parcela elevada da renda declarada. É o principal sinal de risco de inadimplência por sobrecarga financeira. alerta_comprometimento_extremo aparece em segundo lugar com cerca de 55.000 contratos — casos ainda mais críticos onde o comprometimento de renda é severo, colocando o cliente em situação de risco financeiro imediato.
Juntos, esses dois alertas de comprometimento de renda representam a grande maioria dos casos sinalizados, reforçando que a relação entre renda e valor da parcela é o principal fator de risco na carteira.
alerta_ocupacao_ausente com ~34.000 contratos indica clientes sem ocupação declarada — dado faltante que dificulta a avaliação do perfil de risco e pode mascarar situações de desemprego ou renda informal.
alerta_regiao_baixa com ~10.000 contratos aponta clientes em regiões com nota de risco baixa — variável regional com impacto moderado na inadimplência conforme visto na análise da questão 5.
Os alertas de menor frequência como alerta_madrugada, alerta_idade_jovem e alerta_renda_baixa_credito_alto representam casos pontuais mas de alto risco individual — especialmente alerta_renda_baixa_credito_alto que combina dois fatores críticos simultaneamente.
Implicação para a política de crédito: Contratos com alerta_comprometimento_extremo combinado com alerta_renda_baixa_credito_alto devem receber tratamento prioritário na análise de crédito, sendo candidatos diretos à recusa ou exigência de garantias adicionais.

**Exposição Financeira Ponderada por Score de Fraude**

![](https://github.com/RafaelGallo/case-ds-datarisk/blob/main/img/12.png?raw=true)

A faixa de score médio concentra a maior exposição financeira com R$4.0 bilhões — o maior risco absoluto da carteira. Isso acontece porque essa faixa agrupa o maior volume de contratos, sendo a região de maior atenção para o banco mesmo que individualmente cada contrato não apresente score crítico. A faixa baixo apresenta R$2.4 bilhões de exposição — segunda maior. Contratos classificados como baixo risco de fraude ainda representam exposição significativa pelo volume, o que reforça a importância de monitoramento contínuo mesmo em perfis aparentemente seguros. A faixa alto expõe R$2.0 bilhões — terceira maior. Aqui o risco individual por contrato é elevado e o volume ainda é expressivo, tornando essa faixa prioritária para ações de mitigação. As faixas muito baixo e muito alto apresentam exposição de apenas R$0.3 bilhões cada. O muito alto tem pouco volume porque esses contratos já são bloqueados ou recusados na maioria dos casos. O muito baixo tem pouco volume simplesmente por ser a faixa de menor risco. 
Implicação para a política de crédito: A maior exposição financeira não está nos scores extremos mas na faixa médio — o que representa o maior desafio operacional para o banco. Estratégias de mitigação devem focar especialmente nessa faixa, com revisão periódica dos contratos ativos e alertas de comportamento de pagamento nos primeiros meses do contrato.

**Top 5 Contratos com Maior Exposição Ponderada por Fraude**

![](https://github.com/RafaelGallo/case-ds-datarisk/blob/main/img/13.png?raw=true)

O gráfico identifica os 5 contratos mais críticos da carteira, combinando score de fraude máximo (100) com valores de crédito elevados — representando os casos de maior risco individual para o banco. Todos os 5 contratos apresentam score de fraude 100 — o máximo possível — indicando que esses clientes ativaram múltiplos alertas antifraude simultaneamente. Não se trata de risco moderado mas de casos que concentram todos os sinais de alerta identificados no modelo. O contrato de maior exposição é o Contrato 1267786 do Cliente 185395 com crédito de R$2.095.916 — uma exposição individual superior a R$2 milhões com score máximo de fraude. Esse contrato sozinho representa um risco financeiro expressivo para o banco. O Contrato 1485862 do Cliente 184988 apresenta crédito de R$1.755.423 — segundo maior risco individual, também com score 100.Os três contratos restantes (Clientes 378770, 189287 e 240706) têm valores próximos entre R$1.338.494 e R$1.350.000 com score 100, formando um grupo homogêneo de alto risco.
Implicação para a política de crédito esses 5 contratos deveriam ser submetidos a revisão manual imediata por uma equipe especializada em prevenção a fraudes. A combinação de score máximo com valores milionários representa o cenário de maior perda potencial para o banco. Uma política de crédito robusta deve estabelecer um limite automático de revisão humana para qualquer contrato com score acima de 80 e valor acima de R$500.000.

## Resultado modelo machine learning

**Ranking Final dos Modelos de Machine Learning**

![](https://github.com/RafaelGallo/case-ds-datarisk/blob/main/img/9.png?raw=true)

O quadro apresenta a comparação completa dos 7 modelos avaliados com 6 métricas no conjunto de teste com distribuição real de inadimplência de 2.27%. Modelo escolhido: Logistic Regression. Destacado em verde, foi selecionado como modelo final pelos seguintes motivos: Obteve o melhor ROC-AUC de 0.6581 — métrica prioritária em crédito pois avalia a capacidade discriminativa do modelo em todos os thresholds possíveis, independente do ponto de corte adotado pelo banco. Apresentou o maior recall de 0.7668 para a classe inadimplente — o modelo identifica corretamente 76.68% dos inadimplentes reais. Em concessão de crédito o custo de aprovar um inadimplente é muito maior que o custo de recusar um bom pagador, tornando o recall a métrica mais crítica para o negócio. A acurácia de 50.18% pode parecer baixa mas é esperada — o modelo foi configurado com class_weight="balanced" para priorizar a detecção de inadimplentes, sacrificando acurácia geral em favor do recall.
Por que os outros modelos foram descartados: XGBoost e LightGBM apresentam acurácia próxima de 97% mas recall de apenas 42.86% e 1.89% respectivamente — estão prevendo quase todos os clientes como adimplentes, comportamento inadequado para o objetivo do banco. Random Forest tem recall de apenas 1.05% — praticamente inútil para detectar inadimplentes apesar da alta acurácia de 97.16%. Gradient Boosting e Decision Tree têm recall intermediário mas ROC-AUC inferior à Logistic Regression. KNN apresenta o pior ROC-AUC de 0.5710 — desempenho próximo ao aleatório. Conclusão: a Logistic Regression com balanceamento de classes é o modelo mais adequado para esse problema de negócio, priorizando a identificação de inadimplentes em tempo real no momento da concessão de crédito.

**Matriz de Confusão dos 8 Modelos**

![](https://github.com/RafaelGallo/case-ds-datarisk/blob/main/img/8.png?raw=true)

As matrizes revelam o comportamento de cada modelo na prática, mostrando quantos inadimplentes foram corretamente identificados versus quantos passaram despercebidos. 

Logistic Regression: modelo escolhido Acertou 365 inadimplentes reais (verdadeiros positivos) mas também classificou incorretamente 10.352 adimplentes como inadimplentes (falsos positivos). É o modelo com maior recall captura mais inadimplentes ao custo de mais falsos alarmes. Para o banco esse tradeoff é aceitável pois o custo de deixar passar um inadimplente supera o custo de revisar manualmente um bom cliente. 
Random Forest e LightGBM  Ambos acertaram apenas 5 e 9 inadimplentes respectivamente praticamente inúteis para o objetivo do banco apesar da alta acurácia. Estão classificando quase tudo como adimplente, ignorando o risco real da carteira. 
Gradient Boosting Acertou 25 inadimplentes com 451 falsos negativos desempenho muito abaixo do necessário. O modelo não aprendeu a distinguir os inadimplentes de forma eficaz.
KNN e XGBoost Apresentaram comportamento mais equilibrado entre as classes KNN acertou 189 inadimplentes e XGBoost 204 — mas com muitos falsos positivos (6.225 e 5.277 respectivamente), gerando excesso de alertas para revisão manual.
Decision Tree Acertou 132 inadimplentes com 344 falsos negativos. Desempenho intermediário mas inferior à Logistic Regression em recall absoluto. Conclusão geral A Logistic Regression é o único modelo que captura um volume expressivo de inadimplentes reais (365), justificando sua escolha como modelo final. Os demais modelos privilegiam acurácia geral em detrimento da detecção da classe minoritária, que é exatamente o objetivo do negócio.

**Feature Importance dos Modelos**

![](https://github.com/RafaelGallo/case-ds-datarisk/blob/main/img/6.png?raw=true)

Os gráficos revelam quais variáveis cada modelo considerou mais relevantes para prever inadimplência, permitindo identificar padrões consistentes entre os algoritmos.

**Features consistentemente importantes em todos os modelos:** qtd_membros_familia aparece como a feature mais importante no Random Forest, Gradient Boosting, XGBoost e LightGBM. Famílias maiores tendem a ter maior comprometimento de renda per capita, aumentando o risco de inadimplência. Essa consistência entre 4 modelos diferentes reforça que essa variável tem poder preditivo real.

**tipo_renda** é a segunda feature mais importante na maioria dos modelos — o tipo de fonte de renda do cliente (trabalho formal, pensão, aposentadoria) é um forte indicador do risco de interrupção de renda e consequente inadimplência.

**tipo_organizacao** aparece com relevância alta no Random Forest, Gradient Boosting, XGBoost e LightGBM — o setor onde o cliente trabalha impacta diretamente na estabilidade de renda.

**ocupacao** tem peso expressivo no LightGBM e Random Forest — profissões com maior volatilidade de renda concentram mais risco.

**Features de comportamento histórico:** razao_pago_previsto_previo — razão entre o valor pago e o valor previsto nas parcelas anteriores — aparece com relevância na Decision Tree e Random Forest, capturando o padrão de pagamento histórico do cliente.
qtd_atrasos_previos e qtd_atrasos_15_previos aparecem com importância moderada no XGBoost e LightGBM, confirmando que o histórico de atrasos é um sinal preditivo relevante.
qtd_parcelas_planejadas_max_hist tem peso significativo na Decision Tree — contratos com mais parcelas planejadas indicam maior exposição temporal ao risco.

**Features demográficas e patrimoniais:** possui_imovel e possui_carro aparecem como moderadamente importantes no XGBoost — patrimônio do cliente serve como proxy de estabilidade financeira. nota_regiao_cliente tem relevância no XGBoost — a nota da região de residência captura risco socioeconômico regional. renda_anual aparece com importância moderada no LightGBM — a renda absoluta complementa o tipo de renda na avaliação do risco.

**Conclusão:** O perfil socioeconômico do cliente — representado por qtd_membros_familia, tipo_renda, tipo_organizacao e ocupacao — é o principal determinante do risco de inadimplência nessa carteira, superando inclusive o histórico de atrasos. Isso sugere que clientes sem histórico de crédito podem ter seu risco estimado com razoável precisão apenas pelo perfil cadastral.

**Curva ROC dos 8 Modelos**

![](https://github.com/RafaelGallo/case-ds-datarisk/blob/main/img/7.png?raw=true)

O gráfico apresenta a curva ROC de todos os modelos comparados à linha de referência aleatória (linha tracejada cinza), permitindo avaliar a capacidade discriminativa de cada algoritmo em todos os thresholds possíveis. A Logistic Regression (linha azul) domina consistentemente todas as demais curvas ao longo de praticamente todo o espaço ROC, com AUC de 0.6581. Sua curva se afasta da diagonal de forma mais expressiva e sustentada, especialmente na faixa de false positive rate entre 0.2 e 0.7 — exatamente onde o banco opera na prática ao definir um threshold de aprovação. XGBoost (linha marrom, AUC 0.6425) e LightGBM (linha rosa, AUC 0.6416) ficam muito próximos entre si e são os segundos melhores modelos. Suas curvas se sobrepõem quase completamente ao longo de todo o gráfico. Random Forest (verde, 0.6184) e Gradient Boosting (vermelho, 0.6176) também apresentam desempenho similar entre si, ficando abaixo do XGBoost e LightGBM. Decision Tree (laranja, 0.6016) apresenta uma curva com comportamento menos suave — característica típica de modelos com alta variância — com alguns picos e quedas ao longo do percurso. KNN (roxo, 0.5710) é o único modelo cuja curva fica próxima da diagonal aleatória em boa parte do percurso, especialmente na faixa central, confirmando seu baixo poder discriminativo para esse problema. Todos os modelos superam a linha aleatória — nenhum modelo tem AUC abaixo de 0.5, o que confirma que todos aprenderam algum padrão real da base, com graus distintos de eficácia.

**Implicação para a política de crédito:** A curva ROC da Logistic Regression permite ao banco escolher o threshold operacional com precisão — por exemplo, aceitar um false positive rate de 40% para capturar aproximadamente 80% dos inadimplentes reais, ajustando esse ponto conforme o apetite de risco da instituição.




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
