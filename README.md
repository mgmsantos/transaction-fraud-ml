# Detecção de Fraudes em Transações Financeiras

Projeto de Machine Learning ponta a ponta para detecção de fraudes em pagamentos (`523.525` transações rotuladas em 2025 + inferência em `44.451` transações sem rótulo de janeiro/2026), com validação estritamente temporal (*out-of-time*), estudo de ablação, política de risco em 2 faixas e detecção de *Concept Drift*.

---

## Principais Resultados

| Etapa / Modelo (Validação: Out–Nov/2025) | PR-AUC | ROC-AUC | Gap (Treino − Val) | Recall @ Prec ≥ 70% |
|---|---:|---:|---:|---:|
| Regressão Logística (Baseline) | 0.4584 | 0.9635 | +0.0184 | 0.00% |
| Regressão Logística + Feature Eng. (enxuto) | 0.6581 | 0.9841 | +0.0266 | 47.97% |
| Random Forest (`max_depth=12`, base) | 0.6350 | 0.9826 | +0.1105 | 45.43% |
| XGBoost (default, base) | 0.6499 | 0.9839 | +0.0966 | 44.94% |
| LightGBM (default, + FE) | 0.6635 | 0.9845 | +0.0527 | 49.59% |
| **LightGBM Regularizado (`4_Reg_Forte`, + FE)** | **0.6630** | **0.9846** | **+0.0306** | **49.74%** |

### Destaques de Negócio e Engenharia
- **Salto de performance guiado pela EDA:** o *Feature Engineering* elevou o `PR-AUC` de `0.4584` para `0.6630` (`+44,6%` relativo) e o `Recall @ Precision ≥ 70%` de `0%` para **`49,74%`**.
- **Controle de *overfitting*:** a regularização do LightGBM reduziu o gap Treino–Validação quase pela metade (`0.0527 → 0.0306`) mantendo o melhor `ROC-AUC` (`0.9846`) e `Recall @ Prec ≥ 70%`.
- **Política em 2 faixas (`Out–Nov/2025`):** protege **`60,2%` das fraudes (`R$ 60,2k`)** aplicando bloqueio automático em apenas `2,29%` da base (`72,0%` de Precision) e confirmação leve no app em `1,16%`.
- **Descoberta de *Concept Drift* em Dezembro:** a avaliação *out-of-time* em Dezembro revelou um ataque inédito em **`E-commerce` às `20h–21h` (`57,25%` de fraude vs. `0%` em Jan–Nov)**, tratado com salvaguarda de *Policy Engine* na inferência de `jan/2026`.

---

## 1. Problema, Dados e Validação Temporal

- **Treino/Avaliação (`transacoes_historico_2025.csv.gz`):** `523.525` transações (`0` nulos, `0` duplicadas), taxa global de fraude de **`3,91%`** (`3,67%–3,99%` de Jan a Nov; salto para **`5,42%`** em Dezembro).
- **Produção (`transacoes_jan2026.csv.gz`):** `44.451` transações **sem `flag_fraude`**, `100%` clientes recorrentes (`21.290/21.290`), nenhuma categoria inédita e **zero *Covariate Shift*** (`|diff| ≤ 0,26 p.p.` nas categóricas).
- **Split temporal (*out-of-time*):** `Jan–Set` (Treino: `391.566` | `3,78%`) → `Out–Nov` (Validação: `87.508` | `3,74%`) → `Dez` (Teste intocado: `44.451` | `5,42%`).
- **Métricas:** como acurácia engana em bases desbalanceadas (e `ROC-AUC` superestima modelos com muitos falsos positivos), usamos **`PR-AUC`** como métrica principal e **`Recall @ Precision ≥ 70%`** como métrica operacional (dado o ticket mediano baixo da fraude, ~`R$ 27`, falsos positivos geram alto atrito e risco de *churn*).

---

## 2. Descobertas da EDA e Feature Engineering

A exploração revelou interações geotemporais fortes (`região × hora`, `setor × hora`, `cidade × setor`) e uma relação **não linear em forma de sino** em `valor_transacao` (`95%` das fraudes ficam abaixo de `R$ 62,38`, enquanto o segundo pico entre `R$ 300–700` é 100% legítimo):

![Mapa de Calor: Taxa de Fraude por Região e Hora](reports/figures/01_regiao_hora_heatmap.png)

![Distribuição e Densidade de valor_transacao por Classe](reports/figures/02_valor_transacao_densidade.png)

### Variáveis descartadas com evidência (ruído e confundimento)
- **Ruído puro:** `score_interno` (distribuição uniforme idêntica entre classes), `codigo_postal` (cardinalidade quase 100%) e `nome_estabelecimento` (taxas idênticas dentro do mesmo setor).
- **Confundimento comprovado:** `temperatura_celsius` (diferença zerou ao controlar por `cidade`), `desvio_horario_pessoal` (achatou em ~`30%` ao controlar pelas `22h–23h`) e `razao_valor_hist` (achatou em ~`6,1%` ao controlar por `valor_transacao`). Hipóteses de dormência, *tenure*, frequência 24h e mudança de cidade também não apresentaram sinal.

### Estudo de ablação (*leave-one-out* na Validação — completo = `0.6557`)
| Feature removida | PR-AUC | Impacto (`delta`) | Decisão |
|---|---:|---:|---|
| `setor_hora` | 0.5339 | **-0.1218** | Mantida |
| `valor_faixa` | 0.5966 | **-0.0591** | Mantida |
| `regiao_hora` | 0.6322 | **-0.0236** | Mantida |
| `cidade_setor` | 0.6444 | **-0.0113** | Mantida |
| `fds_hora` | 0.6555 | -0.0002 | Removida *(efeito nulo / alta cardinalidade)* |
| `device_novo` | 0.6565 | +0.0008 | Removida *(efeito ~6× já era aditivo em log-odds)* |

---

## 3. Modelagem, Tuning e Política de Risco

- **Baseline (`02_baseline.ipynb`):** a `LogisticRegression` simples apresentou *underfitting* (`0.4768` treino vs `0.4584` val) e `class_weight="balanced"` piorou o `PR-AUC` (`0.4584 → 0.3778` no baseline; `0.6581 → 0.6353` pós-FE) ao distorcer a ordenação no topo do ranking.
- **Modelos de Árvore (`04_modeling.ipynb`):** `RandomForest` (`gap +0.1105`) e `XGBoost` default (`gap +0.0966`) sofreram overfitting. No `LightGBM + FE`, a regularização (`max_depth=4`, `num_leaves=10`, `min_child_samples=300`, `reg_lambda=20.0`, `learning_rate=0.03`, `n_estimators=500`) cortou o gap para `+0.0306` e garantiu a melhor generalização.

![Escolha do Ponto Ótimo: Saldo Financeiro vs. F1-Score](reports/figures/03_threshold_saldo_f1.png)

Com base no trade-off financeiro na validação (`Out–Nov/2025`), congelamos uma **política de 2 faixas (3 ações)**:
- **`score < 0.40` → `aprovar`:** `96,55%` da base aprovada sem atrito.
- **`0.40 ≤ score < 0.60` → `confirmar_app`:** `1,16%` da base recebe push/biometria (+`525` fraudes / +`R$ 16,4k` evitados com atrito leve).
- **`score ≥ 0.60` → `bloquear`:** `2,29%` da base bloqueada com `72,0%` de Precision (`1.444` fraudes / `R$ 43,8k` barrados).

---

## 4. Teste em Dezembro e Descoberta de *Concept Drift*

Ao abrir o conjunto de **Teste (`Dezembro/2025`)** com o modelo e política congelados:
- **`PR-AUC`: `0.6079`** | **`ROC-AUC`: `0.9093`** *(queda frente a `0.9846` em Out–Nov)* | **`Precision (0.50)`: `76,42%`** | **`Recall (0.50)`: `40,61%`**.

Como `ROC-AUC` é invariante à taxa base, a queda denunciou **mudança de regra ($P(y \mid X)$)**. A análise forense dos `460` Falsos Negativos com `proba < 0.05` revelou que **`97,8%` (`450/460`) eram compras de `E-commerce` às `20h–21h`** — fatia com `0%` de fraude de Jan a Nov que saltou para **`57,25%`** de forma persistente do dia 1 ao dia 31 de dezembro:

![Concept Drift em Dezembro — E-commerce 20h–21h](reports/figures/04_concept_drift_dezembro.png)

---

## 5. Inferência em Produção (`jan/2026`) e Saídas

Após o *Final Refit* da receita congelada em `100%` de 2025 (`models/fraud_lgbm_pipeline.joblib`), a pontuação de `transacoes_jan2026.csv.gz` (`44.451` transações) apresentou probabilidade média prevista de **`3,93%`** (calibrada com os `3,91%` de 2025).

Como os 11 meses anteriores sem fraude diluíram Dezembro na fatia `E-commerce 20h–21h` (`750` transações pontuadas com média de `3,69%`), adicionamos a camada de *Policy Engine* (`monitorar_drift_ecom_20_21`) promovendo essa fatia de `aprovar` para `confirmar_app` até os primeiros *chargebacks* confirmarem se o ataque persistiu:

| Ação (`acao_final`) | Transações (`jan/2026`) | % da Base | Valor Total (`R$`) |
|---|---:|---:|---:|
| `aprovar` | 42.130 | 94.78% | `R$ 1.876.404,02` |
| `confirmar_app` *(536 modelo + 750 drift)* | 1.286 | 2.89% | `R$ 53.961,03` |
| `bloquear` | 1.035 | 2.33% | `R$ 31.251,36` |

Saída exportada em `data/processed/predicoes_jan2026.csv` com `proba_fraude`, `acao_risco`, `monitorar_drift_ecom_20_21` e `acao_final`.

---

## 6. Estrutura e Como Reproduzir

```text
Fraud Detection/
├── data/
│   ├── raw/                  # transacoes_historico_2025.csv.gz e transacoes_jan2026.csv.gz
│   └── processed/            # predicoes_jan2026.csv (gerado pelo pipeline)
├── models/                   # fraud_lgbm_pipeline.joblib (0,6 MB)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_baseline.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_modeling.ipynb
│   └── 05_inference_jan2026.ipynb
├── reports/figures/          # gráficos principais do projeto
├── src/
│   ├── features.py           # criar_features() + aplicar_politica_risco()
│   ├── train.py              # validação temporal + Final Refit + salva .joblib
│   └── predict.py            # inferência batch + sanity checks + exporta CSV
├── requirements.txt
└── README.md
```

```bash
# 1. Instalar dependências
pip install -r requirements.txt

# 2. Reproduzir validação temporal, teste (Dez) e retreino final
python -m src.train

# 3. Gerar previsões para jan/2026
python -m src.predict
```
