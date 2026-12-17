"""Engenharia de features e política de decisão de risco.

Mantém uma fonte única da verdade (Single Source of Truth) para garantir que
treino, validação, teste e inferência apliquem exatamente as mesmas regras.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "flag_fraude"

NUM_COLS = ["valor_transacao", "hora", "dia_week"]
CAT_COLS = [
    "tipo_estabelecimento",
    "cidade",
    "cidade_regiao",
    "device_type",
    "setor_hora",
    "regiao_hora",
    "cidade_setor",
    "valor_faixa",
]
BIN_COLS = ["is_new_device"]
FEATURES = NUM_COLS + CAT_COLS + BIN_COLS

# Bordas fixas (determinísticas) baseadas nos quantis de valor_transacao no treino
BINS_VALOR = [0, 5, 10, 15, 20, 30, 40, 50, 65, 85, 100, 150, np.inf]

# Política de 2 faixas congelada na validação (Out–Nov/2025)
THRESHOLD_CONFIRMAR = 0.40
THRESHOLD_BLOQUEAR = 0.60


def criar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cria as features temporais, de interação e faixas de valor validadas na ablação."""
    out = df.copy()

    dt = pd.to_datetime(out["datahora_transacao"])
    out["hora"] = dt.dt.hour
    out["dia_week"] = dt.dt.dayofweek
    out["mes"] = dt.dt.month  # usado apenas para o split temporal (não entra no modelo)

    # Interações validadas no estudo de ablação (leave-one-out)
    out["regiao_hora"] = out["cidade_regiao"] + "_" + out["hora"].astype(str)
    out["cidade_setor"] = out["cidade"] + "_" + out["tipo_estabelecimento"]
    out["setor_hora"] = out["tipo_estabelecimento"] + "_" + out["hora"].astype(str)

    # Discretização fixa para capturar a curva não linear do valor da fraude
    out["valor_faixa"] = pd.cut(out["valor_transacao"], bins=BINS_VALOR).astype(str)

    return out


def aplicar_politica_risco(
    df_features: pd.DataFrame,
    proba_fraude: np.ndarray,
    t_confirmar: float = THRESHOLD_CONFIRMAR,
    t_bloquear: float = THRESHOLD_BLOQUEAR,
) -> pd.DataFrame:
    """Aplica a política de 2 faixas + salvaguarda de Concept Drift (E-commerce 20h–21h)."""
    cols_saida = [
        "datahora_transacao",
        "nome_cliente",
        "valor_transacao",
        "cidade",
        "tipo_estabelecimento",
        "device_type",
        "is_new_device",
        "hora",
    ]
    resultado = df_features[cols_saida].copy()
    resultado["proba_fraude"] = proba_fraude

    # Política do modelo em 2 faixas (3 ações)
    resultado["acao_risco"] = np.select(
        [proba_fraude >= t_bloquear, proba_fraude >= t_confirmar],
        ["bloquear", "confirmar_app"],
        default="aprovar",
    )

    # Flag de monitoramento para o Concept Drift detectado em Dez/2025 (57.25% de fraude)
    resultado["monitorar_drift_ecom_20_21"] = (
        (resultado["tipo_estabelecimento"] == "E-commerce")
        & (resultado["hora"].isin([20, 21]))
    )

    # Camada de regras de negócio (Policy Engine): protege a fatia de drift com 2FA leve
    resultado["acao_final"] = np.where(
        (resultado["acao_risco"] == "aprovar") & (resultado["monitorar_drift_ecom_20_21"]),
        "confirmar_app",
        resultado["acao_risco"],
    )

    return resultado
