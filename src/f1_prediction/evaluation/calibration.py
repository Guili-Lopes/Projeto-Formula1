"""
src/f1_prediction/evaluation/calibration.py
===========================================
Responsabilidade única: comparar a chance dita com o que aconteceu.

Uma previsão é calibrada quando aquilo que ela diz ter 20% de chance acontece
em cerca de 20% das vezes.
"""

from __future__ import annotations

import pandas as pd

# O limite pertence à faixa de cima: 5% conta em "5% a 10%".
FAIXAS = ((0.00, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 0.30), (0.30, 0.50), (0.50, 1.00))
SEM_FAIXA = (0.0, 1.0)


def calibrar(por_piloto: pd.DataFrame) -> pd.DataFrame:
    """Casos, chance média dita e frequência real de cada previsão, por evento e faixa de chance."""
    linhas = []
    for (cenario, referencia), grupo in por_piloto.groupby(["cenario", "referencia"], sort=False):
        posicao = pd.to_numeric(grupo["posicao_oficial"], errors="coerce")  # S vira vazio
        venceu = posicao == 1
        favorito = grupo["posicao_prevista"].eq(1).fillna(False).astype(bool)
        medidas = [
            *(("vitoria", grupo["p_vitoria"], venceu, faixa) for faixa in FAIXAS),
            ("vitoria_do_favorito", grupo.loc[favorito, "p_vitoria"], venceu[favorito], SEM_FAIXA),
            *(("podio", grupo["p_podio"], posicao <= 3, faixa) for faixa in FAIXAS),
            *(("sem_posicao", grupo["p_s"], posicao.isna(), faixa) for faixa in FAIXAS),
        ]
        for evento, dita, aconteceu, (de, ate) in medidas:
            dentro = (dita >= de) & ((dita < ate) | (ate == 1))
            if dentro.any():
                linhas.append({
                    "cenario": cenario, "referencia": referencia, "evento": evento, "faixa_de": de, "faixa_ate": ate,
                    "casos": int(dentro.sum()), "previsto": dita[dentro].mean(), "observado": aconteceu[dentro].mean(),
                })
    return pd.DataFrame(linhas)
