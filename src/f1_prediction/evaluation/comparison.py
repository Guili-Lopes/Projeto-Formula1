"""
src/f1_prediction/evaluation/comparison.py
==========================================
Responsabilidade única: dizer se um modelo vence um adversário.

Os dois são comparados nos mesmos GPs, com os mesmos candidatos. O ganho é
positivo quando o modelo é melhor. A decisão segue docs/protocolo.md, seção 6:
o RPS decide, o Brier de vitória desempata e o de pódio pode vetar. O Kendall
mede a ordem prevista e só informa.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd

from src.f1_prediction.evaluation.backtest import MODELOS, SIMPLES

# O RPS e os Briers são erros: quanto menor, melhor. No Kendall, quanto maior, melhor.
SENTIDO = {"rps": -1, "brier_vitoria": -1, "brier_podio": -1, "kendall_tau_b": 1}
GANHO_MINIMO = 0.001

BLOCO = 5
SORTEIOS = 1_000_000
SEMENTE = 20261224


class Ganho(NamedTuple):
    """Ganho médio por GP e os limites do intervalo de 95%."""

    media: float
    inferior: float
    superior: float


def intervalos(ganhos: np.ndarray, anos: np.ndarray, sorteios: int = SORTEIOS) -> list[Ganho]:
    """Intervalo de cada linha de ``ganhos``, reamostrando GPs seguidos dentro de cada temporada.

    Corridas próximas se parecem, então são sorteadas em blocos. O bloco que passa
    do fim continua no começo da mesma temporada, e o último é cortado para manter
    o número de GPs do ano. Todas as linhas usam os mesmos sorteios.
    """
    rng = np.random.default_rng(SEMENTE)
    soma = np.zeros((len(ganhos), sorteios))
    for ano in np.unique(anos):
        do_ano = ganhos[:, anos == ano]
        gps = do_ano.shape[1]
        volta = np.concatenate([do_ano, do_ano], axis=1)
        for inicio in range(0, gps, BLOCO):
            tamanho = min(BLOCO, gps - inicio)
            blocos = np.stack([volta[:, i:i + tamanho].sum(axis=1) for i in range(gps)], axis=1)
            soma += blocos[:, rng.integers(0, gps, sorteios)]
    limites = np.quantile(soma / ganhos.shape[1], [0.025, 0.975], axis=1)
    return [Ganho(*map(float, valores)) for valores in zip(ganhos.mean(axis=1), *limites)]


def decidir(rps: Ganho, vitoria: Ganho, podio: Ganho) -> str:
    """Regra de adoção, com os valores antes do arredondamento."""
    if rps.media >= GANHO_MINIMO and rps.inferior > 0:
        return "vence_rps"
    if rps.inferior > -GANHO_MINIMO and vitoria.inferior > 0 and podio.superior >= 0:
        return "vence_vitoria"
    return "nao_vence"


def comparar(
    por_gp: pd.DataFrame, cenario: str, modelo: str, adversario: str, sorteios: int = SORTEIOS,
) -> pd.DataFrame:
    """Uma linha por métrica, com o ganho do modelo. A decisão é uma só e se repete nas linhas."""
    do_cenario = por_gp[por_gp["cenario"] == cenario].set_index(["ano", "rodada"]).sort_index()
    m, a = (do_cenario[do_cenario["referencia"] == nome] for nome in (modelo, adversario))
    if m.empty or not m["candidatos"].equals(a["candidatos"]):
        raise ValueError(f"{modelo} e {adversario} não têm os mesmos GPs e candidatos em {cenario}")

    metricas = [c for c in SENTIDO if a[c].notna().all()]  # "todos iguais" não prevê ordem: fica sem Kendall
    ganhos = np.array([SENTIDO[c] * (m[c] - a[c]).to_numpy() for c in metricas])
    anos = m.index.get_level_values("ano").to_numpy()
    resultado = dict(zip(metricas, intervalos(ganhos, anos, sorteios)))
    decisao = decidir(resultado["rps"], resultado["brier_vitoria"], resultado["brier_podio"])
    return pd.DataFrame([
        {
            "cenario": cenario, "modelo": modelo, "adversario": adversario, "metrica": metrica,
            "valor_modelo": m[metrica].mean(), "valor_adversario": a[metrica].mean(),
            "ganho": resultado[metrica].media,
            "ganho_inferior": resultado[metrica].inferior, "ganho_superior": resultado[metrica].superior,
            "gps_melhores": int((ganho > 0).sum()), "gps": len(ganho),
            **{f"ganho_{ano}": ganho[anos == ano].mean() for ano in np.unique(anos)},
            "decisao": decisao,
        }
        for metrica, ganho in zip(metricas, ganhos)
    ])


def disputar(por_gp: pd.DataFrame, sorteios: int = SORTEIOS) -> pd.DataFrame:
    """Cada modelo contra cada previsão simples, uma por uma, nos dois momentos.

    ``oficial`` marca o momento em que o modelo disputa. No outro, os números só informam.
    """
    return pd.concat([
        comparar(por_gp, cenario, modelo, adversario, sorteios).assign(oficial=cenario == momento)
        for cenario, simples in SIMPLES.items() for modelo, momento in MODELOS.items() for adversario in simples
    ], ignore_index=True)
