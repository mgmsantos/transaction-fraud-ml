# Detecção de Fraudes em Transações Financeiras

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data_Analysis-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Pipelines_%E2%80%A2_LogReg_%E2%80%A2_RF-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Champion_Model-02569B)](https://lightgbm.readthedocs.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Benchmark-EB5424)](https://xgboost.readthedocs.io/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib_%26_Seaborn-Visualization-11557C)](https://matplotlib.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)

Este projeto desenvolve um pipeline completo de Machine Learning para detecção de fraudes em transações financeiras, partindo da análise exploratória até a geração de previsões em lote e uma política operacional de risco.

A base histórica de 2025 reúne 523.525 transações rotuladas e é utilizada para modelagem, validação temporal e teste. Já a base de janeiro de 2026 contém 44.451 transações sem rótulo e representa o cenário real de inferência em produção.

---

## Principais Resultados

Na validação temporal (outubro e novembro de 2025), o modelo campeão alcançou `PR-AUC = 0.6630`, `ROC-AUC = 0.9846` e `Recall = 49,74%` mantendo `Precision >= 70%` — um salto expressivo em relação ao baseline inicial, que não conseguia atingir 70% de precisão em nenhum ponto de corte.

| Etapa / Modelo (Validação: Out–Nov/2025) | PR-AUC | ROC-AUC | Gap (Treino − Val) | Recall @ Prec ≥ 70% |
|---|---:|---:|---:|---:|
| Regressão Logística (Baseline) | 0.4584 | 0.9635 | +0.0184 | 0.00% |
| Regressão Logística + Feature Eng. (FE) | 0.6581 | 0.9841 | +0.0266 | 47.97% |
| Random Forest (base) | 0.6350 | 0.9826 | +0.1105 | 45.43% |
| XGBoost (base) | 0.6499 | 0.9839 | +0.0966 | 44.94% |
| LightGBM (FE) | 0.6635 | 0.9845 | +0.0527 | 49.59% |
| **LightGBM Regularizado (FE)** | **0.6630** | **0.9846** | **+0.0306** | **49.74%** |

Em termos de negócio, a combinação do modelo com uma política de risco em duas faixas protegeu 60,2% das fraudes na validação (`R$ 60,2k`), aplicando bloqueio automático em apenas 2,29% das transações (com 72,0% de precisão) e confirmação leve no app em 1,16%.

Além disso, a avaliação fora do tempo no conjunto de teste (dezembro de 2025) revelou um caso real de *Concept Drift*: o surgimento de ataques em `E-commerce` entre 20h e 21h (taxa de 57,25% em dezembro contra 0% nos onze meses anteriores). Essa descoberta orientou a criação de uma salvaguarda operacional na inferência de janeiro de 2026.

---

## 1. Contexto dos Dados e Estratégia de Validação

Os dados de 2025 não apresentam valores nulos nem linhas duplicadas e possuem taxa global de fraude de 3,91%. Ao acompanhar a série mês a mês, observamos estabilidade entre janeiro e novembro (taxas entre 3,67% e 3,99%) seguida por um aumento acentuado em dezembro (5,42%).

Como o arquivo de janeiro de 2026 não contém a coluna `flag_fraude`, ele atua como lote de produção e não pode ser usado para calcular métricas de teste. Para simular honestamente a previsão de um mês futuro e evitar vazamento temporal, dividimos o ano de 2025 estritamente em ordem cronológica:

- Treino (Jan–Set/2025): 391.566 transações (3,78% de fraude).
- Validação (Out–Nov/2025): 87.508 transações (3,74% de fraude), usada para selecionar features, comparar modelos e calibrar thresholds.
- Teste (Dez/2025): 44.451 transações (5,42% de fraude), mantido intocado até o fechamento do modelo campeão e usado como teste de estresse sazonal.

Para avaliação, descartamos a acurácia — em uma base com menos de 4% de fraudes, classificar tudo como legítimo já produziria mais de 96% de acurácia sem utilidade prática. Adotamos o `PR-AUC` como métrica principal de ranking, complementado pelo `ROC-AUC`.

Sob a ótica de negócio, a mediana das fraudes gira em torno de `R$ 27`. Bloquear um cliente legítimo em compras cotidianas desse porte gera atrito elevado e risco de cancelamento de conta (*churn*), o que torna os falsos positivos especialmente custosos. Por esse motivo, também acompanhamos o `Recall @ Precision >= 70%` ao longo de todos os experimentos.

---

## 2. Análise Exploratória e Engenharia de Features

A análise exploratória (`notebooks/01_eda.ipynb`) mostrou que o risco de fraude não depende de variáveis isoladas, mas de combinações específicas entre horário, geografia, setor e valor.

Em relação ao tempo e localização, o horário das fraudes varia radicalmente conforme a região: há concentração expressiva às 22h e 23h em todo o país, um pico adicional entre 12h e 14h no Sul e no Sudeste, e ausência quase completa de fraudes em faixas como 9h–11h e 15h–19h.

![Mapa de Calor: Taxa de Fraude por Região e Hora](reports/figures/01_regiao_hora_heatmap.png)

No valor das transações, o comportamento é fortemente não linear. Em escala logarítmica, compras legítimas apresentam distribuição ampla com um segundo pico entre `R$ 300` e `R$ 700` que é praticamente 100% legítimo. Já as fraudes se concentram em uma faixa estreita centrada em torno de `R$ 27`, com 95% abaixo de `R$ 62,38` e taxa de apenas 0,28% acima de `R$ 100`.

![Distribuição e Densidade de valor_transacao por Classe](reports/figures/02_valor_transacao_densidade.png)

Também identificamos sinais importantes em dispositivos (aparelhos novos multiplicam o risco em cerca de 6 vezes em todas as plataformas, chegando a 15,93% em `mobile`) e em combinações de cidade com setor de atividade (como postos de combustível no Sudeste).

### Variáveis descartadas com evidência

Parte importante da exploração foi testar hipóteses que pareciam promissoras e descartá-las quando não resistiram a testes de controle.

Variáveis como `score_interno` (distribuição uniforme idêntica entre fraudes e legítimas), `codigo_postal` (quase um identificador único por linha) e `nome_estabelecimento` (taxas equivalentes dentro de cada setor) foram descartadas por não adicionarem sinal.

Outras três variáveis se mostraram casos clássicos de confundimento: `temperatura_celsius` perdeu qualquer diferença ao ser controlada por `cidade`; `desvio_horario_pessoal` (calculado sem vazamento temporal) achatou em torno de 30% em todos os grupos ao ser controlado pelo horário de pico (22h–23h); e o desvio do ticket médio histórico do cliente (`razao_valor_hist`) achatou em cerca de 6,1% ao ser controlado por uma faixa fixa de `valor_transacao`. Hipóteses de dormência, idade da conta, frequência em 24 horas e mudança de cidade também apresentaram taxas constantes (~3,8%) e foram removidas.

### Estudo de ablação (*leave-one-out*)

No notebook `03_feature_engineering.ipynb`, criamos seis variáveis candidatas inspiradas na EDA e avaliamos o impacto real de cada uma removendo uma por vez da Regressão Logística (modelo completo com `PR-AUC = 0.6557` na validação):

| Feature removida | PR-AUC (Val) | Impacto (`delta`) | Decisão |
|---|---:|---:|---|
| `setor_hora` | 0.5339 | -0.1218 | Mantida |
| `valor_faixa` | 0.5966 | -0.0591 | Mantida |
| `regiao_hora` | 0.6322 | -0.0236 | Mantida |
| `cidade_setor` | 0.6444 | -0.0113 | Mantida |
| `fds_hora` | 0.6555 | -0.0002 | Removida (efeito nulo) |
| `device_novo` | 0.6565 | +0.0008 | Removida (redundante) |

A remoção de `device_novo` faz sentido matemático: como `is_new_device` multiplica as chances de fraude por cerca de 6x de forma consistente em desktop, mobile e tablet, o efeito já era capturado de maneira aditiva no espaço de *log-odds*. Removendo `device_novo` e `fds_hora`, o modelo ficou mais enxuto e atingiu `PR-AUC = 0.6581`.

---

## 3. Modelagem, Overfitting e Política de Risco

No baseline (`02_baseline.ipynb`), a Regressão Logística padrão entregou `PR-AUC = 0.4584` na validação e `0.4768` no treino — um cenário claro de *underfitting*, pois o modelo generalizava bem, mas não possuía flexibilidade para capturar a curva não linear de valor nem interações entre atributos.

Na mesma etapa (e novamente após o *Feature Engineering*), testamos `class_weight="balanced"`. Em ambos os casos o balanceamento piorou o `PR-AUC` (`0.4584 → 0.3778` no baseline e `0.6581 → 0.6353` pós-FE) e distorceu as probabilidades previstas. Ao penalizar falsos negativos em cerca de 25 vezes, o otimizador sacrifica a pureza no topo do ranking, prejudicando justamente os cenários de alta precisão. Optamos, portanto, por treinar na distribuição real e calibrar a decisão via threshold.

Na etapa de árvores (`04_modeling.ipynb`), `RandomForest` e `XGBoost` com configurações iniciais apresentaram overfitting acentuado: altos scores no treino (`PR-AUC ~ 0.746`) seguidos por quedas fortes na validação (`0.6350` e `0.6499`).

O `LightGBM` foi o único modelo de árvore a superar a Regressão Logística na validação (`0.6593` nas features base e `0.6635` com as features engenheiradas, que ajudam árvores rasas a economizar cortes em interações fortes). Como a versão padrão ainda exibia um gap de `+0.0527` entre treino e validação, aplicamos regularização voltada a conter a complexidade das folhas e suavizar o aprendizado (detalhes em `04_modeling.ipynb` e `src/train.py`). O resultado cortou o gap de overfitting quase pela metade (`+0.0306`), preservando o melhor desempenho de validação (`PR-AUC = 0.6630`, `ROC-AUC = 0.9846` e `Recall @ Prec >= 70% = 49,74%`).

### Política de risco em duas faixas

Em vez de operar com um único corte binário, analisamos o impacto financeiro em reais (valor de fraudes evitadas versus valor de compras legítimas afetadas) e o `F1-Score` ao longo de diferentes thresholds na validação:

![Escolha do Ponto Ótimo: Saldo Financeiro vs. F1-Score](reports/figures/03_threshold_saldo_f1.png)

A faixa entre `0.40` e `0.50` concentrou simultaneamente o maior equilíbrio técnico (`F1 = 62,6%` em `0.40`) e o melhor saldo financeiro direto (`+R$ 27,8k` em `0.50`). A partir dessa leitura, estruturamos uma política em duas faixas baseada na probabilidade prevista de fraude pelo modelo (`proba_fraude`):

- Aprovação direta (`proba_fraude < 0.40`): 96,55% das transações seguem sem qualquer atrito.
- Confirmação leve no app (`0.40 <= proba_fraude < 0.60`): 1,16% das transações recebem push ou biometria de confirmação, capturando 525 fraudes extras (`R$ 16,4k`) sem bloqueio duro.
- Bloqueio automático (`proba_fraude >= 0.60`): 2,29% das transações são barradas preventivamente com 72,0% de precisão, evitando 1.444 fraudes (`R$ 43,8k`).

---

## 4. Teste em Dezembro e Descoberta de *Concept Drift*

Com o modelo campeão e os cortes congelados, avaliamos o conjunto de teste (dezembro de 2025) uma única vez. Os resultados trouxeram um achado importante:

- `PR-AUC`: `0.6079` (contra `0.6630` em Out–Nov)
- `ROC-AUC`: `0.9093` (contra `0.9846` em Out–Nov)
- `Precision (0.50)`: `76,42%` | `Recall (0.50)`: `40,61%`

Enquanto a precisão no padrão conhecido subiu para 76,42%, a queda acentuada do `ROC-AUC` — uma métrica matematicamente invariante à proporção de classes — provou que dezembro não teve apenas mais volume dos mesmos golpes, mas uma mudança real no comportamento fraudulento (*Concept Drift*).

Ao inspecionar os 460 falsos negativos que o modelo considerou quase certamente legítimos (`proba < 0.05`), descobrimos que 450 deles (97,8%) concentravam-se em um único recorte: compras de `E-commerce` entre 20h e 21h. Essa fatia teve 0% de fraude de janeiro a novembro e saltou para 57,25% de forma contínua do dia 1 ao dia 31 de dezembro.

![Concept Drift em Dezembro — E-commerce 20h–21h](reports/figures/04_concept_drift_dezembro.png)

---

## 5. Inferência em Produção (`jan/2026`) e Saídas

Antes de pontuar janeiro de 2026 (`notebooks/05_inference_jan2026.ipynb`), verificamos a estabilidade das variáveis de entrada (*Covariate Shift*) entre 2025 e janeiro de 2026. As distribuições de valor e de todas as variáveis categóricas se mantiveram estáveis, com diferença máxima de 0,26 ponto percentual entre os dois períodos.

Em seguida, realizamos o retreino final (*Final Refit*) da receita congelada utilizando 100% do histórico de 2025 e salvamos o pipeline completo em `models/fraud_lgbm_pipeline.joblib`. Na inferência das 44.451 transações de janeiro de 2026, a probabilidade média prevista foi de 3,93% — alinhada à taxa histórica de 3,91% em 2025, confirmando a calibração do pipeline.

Contudo, os testes de sanidade revelaram um efeito esperado da diluição temporal: como 11 meses de 2025 tiveram 0% de fraude em `E-commerce` às 20h–21h, o modelo retreinado atribuiu média de apenas 3,69% às 750 transações dessa fatia em janeiro de 2026, enviando todas para aprovação direta.

Para não ficar vulnerável caso o ataque de dezembro persista em janeiro — sem recorrer a bloqueios indevidos caso tenha sido sazonal —, adicionamos uma camada de regras de negócio (*Policy Engine*) com a flag `monitorar_drift_ecom_20_21`, promovendo essas 750 transações de `aprovar` para `confirmar_app` até que os primeiros estornos de janeiro indiquem se o modelo deve ser retreinado com maior peso para meses recentes.

| Ação Final (`acao_final`) | Transações (`jan/2026`) | % da Base | Valor Total |
|---|---:|---:|---:|
| `aprovar` | 42.130 | 94.78% | `R$ 1.876.404,02` |
| `confirmar_app` (536 modelo + 750 drift) | 1.286 | 2.89% | `R$ 53.961,03` |
| `bloquear` | 1.035 | 2.33% | `R$ 31.251,36` |

As previsões completas são exportadas para `data/processed/predicoes_jan2026.csv`, contendo os dados principais da transação, a probabilidade prevista (`proba_fraude`), a decisão pura do modelo (`acao_risco`), a flag de monitoramento de drift (`monitorar_drift_ecom_20_21`) e a decisão operacional consolidada (`acao_final`).

---

## 6. Estrutura do Projeto e Como Reproduzir

Os dados brutos já estão versionados em formato compactado (`.csv.gz`, lidos diretamente pelo `pandas`) e o pipeline final treinado acompanha o repositório, permitindo reprodução imediata após o clone.

```text
├── data/
│   ├── raw/                  # transacoes_historico_2025.csv.gz e transacoes_jan2026.csv.gz
│   └── processed/            # predicoes_jan2026.csv (gerado pela inferência)
├── models/                   # fraud_lgbm_pipeline.joblib
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_baseline.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_modeling.ipynb
│   └── 05_inference_jan2026.ipynb
├── reports/figures/          # gráficos principais usados na documentação
├── src/
│   ├── features.py           # engenharia de features e política de decisão
│   ├── train.py              # validação temporal, teste (Dez) e retreino final
│   └── predict.py            # inferência em lote, sanity checks e exportação
├── requirements.txt
└── README.md
```

Para executar o pipeline completo pelo terminal a partir da raiz do repositório:

```bash
# 1. Instalar dependências
pip install -r requirements.txt

# 2. Reproduzir validação temporal, teste em dezembro e retreino final
python -m src.train

# 3. Gerar as previsões de janeiro/2026
python -m src.predict
```

---

## 7. Limitações e Cuidados de Interpretação

Ao interpretar os resultados ou adaptar este pipeline para um ambiente real de pagamentos, vale considerar alguns pontos importantes:

- Natureza específica da base: o conjunto de dados não apresenta ruídos operacionais comuns em sistemas financeiros reais, como campos faltantes, atraso no registro de estornos (*chargeback delay*) ou ataques em rajada no mesmo minuto por conta. O descarte de variáveis comportamentais por cliente (como dormência, frequência em 24h e mudança de cidade) é válido para esta base específica e não deve ser generalizado para outros contextos de fraude.

- Ausência de gabarito em janeiro de 2026: como o lote de produção não possui `flag_fraude`, a verificação de qualidade nesse mês é indireta — baseada em estabilidade de entradas (*Covariate Shift*), calibração da probabilidade média prevista e proporção de alertas — e não substitui uma avaliação supervisionada após a chegada dos estornos reais.

- Incerteza sobre a continuidade do *Concept Drift*: com apenas um ano de histórico (`2025`), não é possível afirmar se o ataque em `E-commerce` (20h–21h) em dezembro foi um fenômeno sazonal de fim de ano ou uma mudança permanente. A regra de monitoramento em `acao_final` mitiga o risco imediato por meio de confirmação leve, mas depende de revisão operacional nas primeiras semanas de janeiro para decidir entre desativá-la ou retreinar o modelo com maior peso para dados recentes.

- Proxy financeira simplificada: o cálculo de saldo financeiro direto (valor de fraudes evitadas menos valor de compras legítimas afetadas) oferece uma régua transparente para comparar thresholds, mas em produção uma matriz de custo completa inclui variáveis adicionais, como custo de revisão manual, taxa de aprovação no fluxo de confirmação do app e impacto de falsos positivos no valor de longo prazo (*LTV*) do cliente.

---

## Conecte-se Comigo

*Siga os links abaixo para saber mais sobre minha trajetória profissional e me contatar:*

<div>
  <a href="mailto:miguel.gms31@gmail.com"><img src="https://img.shields.io/badge/-Gmail-%23333?style=for-the-badge&logo=gmail&logoColor=white" target="_blank"></a>
  <a href="https://www.linkedin.com/in/miguelgms31/" target="_blank"><img src="https://img.shields.io/badge/-LinkedIn-%230077B5?style=for-the-badge&logo=linkedin&logoColor=white" target="_blank"></a>
  <a href="http://lattes.cnpq.br/2943203054995050" target="_blank"><img src="https://img.shields.io/badge/-Lattes-%230077B5?style=for-the-badge&logo=google-scholar&logoColor=white" target="_blank"></a>
</div>
