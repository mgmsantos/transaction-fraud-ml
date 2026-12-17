"""Inferência em lote (batch) para novas transações usando o pipeline treinado.

Execução recomendada a partir da raiz do projeto:
    python -m src.predict
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.features import FEATURES, aplicar_politica_risco, criar_features

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_PATH = ROOT_DIR / "data" / "raw" / "transacoes_jan2026.csv.gz"
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "fraud_lgbm_pipeline.joblib"
DEFAULT_OUTPUT_PATH = ROOT_DIR / "data" / "processed" / "predicoes_jan2026.csv"


def main(input_path: Path, model_path: Path, output_path: Path) -> None:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Modelo não encontrado em {model_path}. Execute primeiro: python -m src.train"
        )

    print(f"Carregando modelo: {model_path}")
    pipe = joblib.load(model_path)

    print(f"Carregando transações para inferência: {input_path}")
    df_raw = pd.read_csv(input_path)
    df_fe = criar_features(df_raw)

    proba = pipe.predict_proba(df_fe[FEATURES])[:, 1]
    pred = aplicar_politica_risco(df_fe, proba)

    # Sanity checks de produção (Prediction Drift + salvaguarda de Concept Drift)
    print(f"\nTotal de transações pontuadas: {len(pred):,}")
    print(f"Probabilidade média geral prevista: {pred['proba_fraude'].mean() * 100:.2f}%\n")

    for col_acao, titulo in [
        ("acao_risco", "Resumo — Modelo puro (acao_risco)"),
        ("acao_final", "Resumo — Política final com salvaguarda de drift (acao_final)"),
    ]:
        resumo = pred.groupby(col_acao).agg(
            qtd_tx=("proba_fraude", "count"),
            valor_total_RS=("valor_transacao", "sum"),
            proba_media=("proba_fraude", "mean"),
        )
        resumo["pct_base_%"] = (resumo["qtd_tx"] / len(pred) * 100).round(2)
        resumo["valor_total_RS"] = resumo["valor_total_RS"].round(2)
        resumo["proba_media"] = resumo["proba_media"].round(4)
        print(f"=== {titulo} ===")
        print(resumo.reindex(["aprovar", "confirmar_app", "bloquear"]))
        print()

    drift_slice = pred[pred["monitorar_drift_ecom_20_21"]]
    print(
        f"Fatia monitorada (E-commerce 20h–21h): {len(drift_slice):,} transações "
        f"({len(drift_slice) / len(pred) * 100:.2f}% da base) | "
        f"proba média modelo: {drift_slice['proba_fraude'].mean() * 100:.2f}%"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(output_path, index=False)
    print(f"\nPrevisões salvas com sucesso em: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gera previsões antifraude para um lote de transações.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH, help="CSV de entrada sem rótulo.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Caminho do modelo .joblib.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="CSV de saída com previsões.")
    args = parser.parse_args()
    main(args.input, args.model, args.output)
