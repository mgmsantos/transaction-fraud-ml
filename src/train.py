"""Treinamento, avaliação temporal e retreino final do modelo antifraude.

Execução recomendada a partir da raiz do projeto:
    python -m src.train
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.features import BIN_COLS, CAT_COLS, FEATURES, NUM_COLS, TARGET, criar_features

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = ROOT_DIR / "data" / "raw" / "transacoes_historico_2025.csv.gz"
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "fraud_lgbm_pipeline.joblib"

# Hiperparâmetros congelados na Etapa 5 (perfil 4_Reg_Forte — menor overfitting)
LGBM_PARAMS = {
    "learning_rate": 0.03,
    "n_estimators": 500,
    "num_leaves": 10,
    "max_depth": 4,
    "min_child_samples": 300,
    "reg_lambda": 20.0,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.7,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}


def build_pipeline() -> Pipeline:
    """Monta o Pipeline completo (pré-processamento + LightGBM regularizado)."""
    preprocessor = ColumnTransformer(
        [
            ("num", "passthrough", NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
            ("bin", "passthrough", BIN_COLS),
        ]
    )
    return Pipeline(
        [
            ("prep", preprocessor),
            ("model", LGBMClassifier(**LGBM_PARAMS)),
        ]
    )


def avaliar_modelo(
    y_true: pd.Series,
    y_proba: np.ndarray,
    nome: str,
    threshold: float = 0.50,
    min_precision: float = 0.70,
) -> dict[str, float]:
    """Calcula e imprime métricas principais para classificação desbalanceada."""
    y_pred = (y_proba >= threshold).astype(int)
    pr_auc = average_precision_score(y_true, y_proba)
    roc_auc = roc_auc_score(y_true, y_proba)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    mask = precisions[:-1] >= min_precision
    if mask.any():
        idx = int(np.argmax(recalls[:-1][mask]))
        rec_at_p = float(recalls[:-1][mask][idx])
        thr_at_p = float(thresholds[mask][idx])
        msg_p = f"Recall @ Prec>={int(min_precision * 100)}%: {rec_at_p:.4f} (threshold={thr_at_p:.4f})"
    else:
        rec_at_p, thr_at_p = 0.0, float("nan")
        msg_p = f"Nenhum threshold atingiu Precision >= {int(min_precision * 100)}%"

    print(f"=== {nome} (threshold={threshold:.2f}) ===")
    print(f"PR-AUC:    {pr_auc:.4f} | ROC-AUC: {roc_auc:.4f}")
    print(f"Precision: {prec:.4f} | Recall:  {rec:.4f} | F1: {f1:.4f}")
    print(f"{msg_p}\n")

    return {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "recall_at_min_prec": rec_at_p,
        "threshold_at_min_prec": thr_at_p,
    }


def main(data_path: Path, model_path: Path) -> None:
    print(f"Carregando dados históricos: {data_path}")
    df_raw = pd.read_csv(data_path)
    df = criar_features(df_raw)

    # Fase 1: Split temporal (Jan–Set treino | Out–Nov validação | Dez teste)
    treino = df[df["mes"] <= 9]
    validacao = df[df["mes"].isin([10, 11])]
    teste = df[df["mes"] == 12]

    print(
        f"Split temporal -> Treino: {len(treino):,} ({treino[TARGET].mean() * 100:.2f}%) | "
        f"Validação: {len(validacao):,} ({validacao[TARGET].mean() * 100:.2f}%) | "
        f"Teste: {len(teste):,} ({teste[TARGET].mean() * 100:.2f}%)\n"
    )

    pipe_eval = build_pipeline()
    pipe_eval.fit(treino[FEATURES], treino[TARGET])

    avaliar_modelo(treino[TARGET], pipe_eval.predict_proba(treino[FEATURES])[:, 1], "LGBM Reg Forte — Treino (Jan–Set)")
    avaliar_modelo(validacao[TARGET], pipe_eval.predict_proba(validacao[FEATURES])[:, 1], "LGBM Reg Forte — Validação (Out–Nov)")
    avaliar_modelo(teste[TARGET], pipe_eval.predict_proba(teste[FEATURES])[:, 1], "LGBM Reg Forte — Teste (Dez)")

    # Fase 2: Final Refit em 100% de 2025 com receita congelada
    print("Executando Final Refit em 100% de 2025 (Jan–Dez)...")
    pipe_final = build_pipeline()
    pipe_final.fit(df[FEATURES], df[TARGET])

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe_final, model_path)
    print(f"Modelo final salvo com sucesso em: {model_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Treina e salva o pipeline antifraude.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Caminho do CSV histórico 2025.")
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_PATH, help="Caminho de saída do modelo .joblib.")
    args = parser.parse_args()
    main(args.data, args.model_out)
