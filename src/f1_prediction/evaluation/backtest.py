"""
src/f1_prediction/evaluation/backtest.py
========================================
Responsabilidade única: prever e medir cada GP, em ordem cronológica.

Cada previsão usa só as provas anteriores. Os pesos da posição e a taxa de S são
atualizados a cada GP por uma regra fixa. A meia-vida e o multiplicador do PL
global são escolhidos uma vez por temporada, com provas de temporadas anteriores.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from src.f1_prediction.data.race_table import ANTES, DEPOIS, Prova, listar_provas
from src.f1_prediction.evaluation import metrics
from src.f1_prediction.models import baselines, plackett_luce

ANOS_AVALIADOS = (2021, 2022, 2023, 2024)

# As previsões simples são o adversário dos modelos. O grid só existe depois de publicado.
SIMPLES = {ANTES: ("uniforme", "media_5"), DEPOIS: ("uniforme", "media_5", "grid")}
# Cada modelo disputa só no momento da informação que usa: sem grid, antes da classificação.
MODELOS = {"pl_global": ANTES}
DISPONIVEIS = {cenario: (*simples, *MODELOS) for cenario, simples in SIMPLES.items()}
NOMES = {
    "uniforme": "todos iguais",
    "media_5": "média das cinco últimas",
    "grid": "grid",
    "pl_global": "Plackett–Luce",
}
_VARIAVEIS = {"media_5": baselines.x_media_5, "grid": baselines.x_grid}


def prever_referencia(
    provas: list[Prova], referencia: str, anos: Iterable[int] = ANOS_AVALIADOS, ajuste: str = "C",
) -> dict[int, plackett_luce.Previsao]:
    """Devolve a previsão de cada prova dos anos pedidos, pela posição na lista."""
    alvos = [i for i, p in enumerate(provas) if p.entrada.ano in set(anos)]
    if referencia == "uniforme":
        return {i: baselines.prever_uniforme(provas[i].entrada, provas[:i]) for i in alvos}
    if referencia == "pl_global":
        pl = plackett_luce.PLGlobal(provas, ajuste)
        return {i: pl.prever(i) for i in alvos}

    posicoes = [_VARIAVEIS[referencia](p.entrada, provas[:i]) for i, p in enumerate(provas)]
    xs = [None if x is None else baselines.colunas_da_posicao(x) for x in posicoes]
    linhas = [None if x is None else x[plackett_luce.ordem_do_ajuste(p, ajuste)] for x, p in zip(xs, provas)]
    return {
        i: baselines.prever_pela_posicao(
            referencia, provas[i].entrada, xs[i], provas[:i], [l for l in linhas[:i] if l is not None],
        )
        for i in alvos
    }


def medir(prova: Prova, previsao: plackett_luce.Previsao) -> tuple[dict, pd.DataFrame]:
    """Mede uma previsão. Devolve a linha do GP e a tabela por piloto."""
    entrada, posicao = prova.entrada, prova.resultado.posicao
    n = len(entrada.pilotos)
    rps = metrics.rps_por_piloto(previsao.acumulada, posicao)
    baixo, alto = previsao.faixa_se_classificado()
    com_posicao = posicao > 0
    chave = {"cenario": entrada.cenario, "referencia": previsao.referencia,
             "ano": entrada.ano, "rodada": entrada.rodada, "gp": entrada.gp}

    ordem = dict.fromkeys(("kendall_tau_b", "top3", "top5", "erro_medio_posicao"), float("nan"))
    prevista = np.zeros(n, dtype=int)
    if previsao.tem_ordem:
        prevista = previsao.posicao_prevista()
        ordem = {
            "kendall_tau_b": metrics.kendall_tau_b(prevista, posicao),
            "top3": metrics.acerto_top(prevista, posicao, 3),
            "top5": metrics.acerto_top(prevista, posicao, 5),
            "erro_medio_posicao": metrics.erro_medio_de_posicao(prevista, posicao),
        }
    dentro = (posicao >= baixo) & (posicao <= alto)
    linha = chave | {
        "candidatos": n,
        "sem_posicao": int((~com_posicao).sum()),
        "rps": float(rps.mean()),
        "brier_vitoria": metrics.brier_vitoria(previsao.acumulada, posicao),
        "brier_podio": metrics.brier_podio(previsao.acumulada, posicao),
        "brier_s": metrics.brier_s(previsao.p_s, posicao),
        **ordem,
        "cobertura_erro_posicao": float(com_posicao.mean()),
        "cobertura_faixa_80": float(dentro[com_posicao].mean()),
        **previsao.parametros,
    }
    por_piloto = pd.DataFrame({
        **chave,
        "piloto": entrada.pilotos,
        "posicao_prevista": pd.array([int(p) or None for p in prevista], dtype="Int64"),
        "posicao_oficial": [str(p) if p else "S" for p in posicao],
        "posicao_esperada": previsao.posicao_esperada(),
        "p_vitoria": previsao.acumulada[:, 0],
        "p_podio": previsao.acumulada[:, 2],
        "p_s": previsao.p_s,
        "faixa_se_classificado_10": baixo,
        "faixa_se_classificado_90": alto,
        "rps": rps,
    })
    probabilidades = previsao.probabilidades
    por_piloto = pd.concat([por_piloto, pd.DataFrame(
        {f"p{k + 1}": probabilidades[:, k] for k in range(n)}, index=por_piloto.index)], axis=1)
    return linha, por_piloto


def avaliar(
    tabela: pd.DataFrame, cenario: str, referencias: Iterable[str] | None = None,
    anos: Iterable[int] = ANOS_AVALIADOS, ajuste: str = "C",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Avalia as previsões de um cenário. Devolve tabelas por GP e por piloto."""
    anos = tuple(anos)
    referencias = DISPONIVEIS[cenario] if referencias is None else tuple(referencias)
    indisponiveis = set(referencias) - set(DISPONIVEIS[cenario])
    if indisponiveis:
        raise ValueError(f"{sorted(indisponiveis)} não existe no cenário {cenario}")

    provas = listar_provas(tabela, cenario)
    linhas, pilotos = [], []
    for referencia in referencias:
        for i, previsao in prever_referencia(provas, referencia, anos, ajuste).items():
            linha, por_piloto = medir(provas[i], previsao)
            linhas.append(linha)
            pilotos.append(por_piloto)
    por_piloto = pd.concat(pilotos, ignore_index=True)
    extras = tabela[["ano", "rodada", "piloto", "equipe", "grid", "largada_boxes", "status"]]
    por_piloto = por_piloto.merge(extras, on=["ano", "rodada", "piloto"], how="left", validate="many_to_one")
    return pd.DataFrame(linhas), por_piloto


METRICAS = ["rps", "brier_vitoria", "brier_podio", "brier_s", "kendall_tau_b", "top3", "top5",
            "erro_medio_posicao", "cobertura_erro_posicao", "cobertura_faixa_80"]


def resumir(por_gp: pd.DataFrame) -> pd.DataFrame:
    """Média entre GPs, com o mesmo peso para cada um, por temporada e no total."""
    chaves = ["cenario", "referencia"]
    por_ano = por_gp.groupby([*chaves, "ano"], sort=False)[METRICAS].mean().reset_index()
    total = por_gp.groupby(chaves, sort=False)[METRICAS].mean().reset_index()
    contagem = lambda t, k: t.merge(por_gp.groupby(k, sort=False).size().rename("gps").reset_index(), on=k)
    por_ano = contagem(por_ano, [*chaves, "ano"]).astype({"ano": str})
    total = contagem(total, chaves).assign(ano="2021–2024" if por_gp["ano"].nunique() > 1 else str(por_gp["ano"].iloc[0]))
    return pd.concat([por_ano, total], ignore_index=True)[[*chaves, "ano", "gps", *METRICAS]]
