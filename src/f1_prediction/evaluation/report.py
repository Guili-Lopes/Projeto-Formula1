"""
src/f1_prediction/evaluation/report.py
======================================
Responsabilidade única: escrever os relatórios em Markdown de uma execução.
"""

from __future__ import annotations

import pandas as pd

from src.f1_prediction.data.drivers import DRIVER_NAME
from src.f1_prediction.data.race_table import ANTES, DEPOIS
from src.f1_prediction.evaluation.backtest import MODELOS, NOMES

TITULOS = {ANTES: "Antes da classificação", DEPOIS: "Depois do grid"}


def _n(valor: float, casas: int = 4) -> str:
    return "–" if pd.isna(valor) else f"{valor:.{casas}f}".replace(".", ",")


def _rotulo(referencia: str) -> str:
    """Nome no começo da linha. O modelo é marcado, para não se misturar às previsões simples."""
    nome = NOMES[referencia]
    return f"Modelo: {nome}" if referencia in MODELOS else nome[0].upper() + nome[1:]


def _tabela(cabecalho: list[str], linhas: list[list[str]], numericas_desde: int = 1) -> str:
    regua = ["---" if i < numericas_desde else "---:" for i in range(len(cabecalho))]
    return "\n".join("| " + " | ".join(l) + " |" for l in [cabecalho, regua, *linhas])


def escrever_relatorio(execucao: str, versao: str, resumo: pd.DataFrame, por_gp: pd.DataFrame) -> str:
    """Resumo da execução: previsões e temporadas."""
    partes = [
        "# Previsões simples e primeiro modelo | Relatório da execução",
        f"**Execução:** `{execucao}`  \n**Código:** {versao}",
        "RPS e Briers menores são melhores. Cada GP tem o mesmo peso.",
    ]
    for cenario, titulo in TITULOS.items():
        total = resumo[(resumo["cenario"] == cenario) & resumo["ano"].str.contains("–")]
        partes += [f"## {titulo}, 2021–2024", _tabela(
            ["Previsão", "GPs", "RPS", "Brier vitória", "Brier pódio", "Brier S", "τ-b", "Top-3", "Top-5", "Erro de posição"],
            [[_rotulo(r.referencia), str(r.gps), _n(r.rps, 5), _n(r.brier_vitoria), _n(r.brier_podio), _n(r.brier_s),
              _n(r.kendall_tau_b, 3), _n(r.top3, 3), _n(r.top5, 3), _n(r.erro_medio_posicao, 2)] for r in total.itertuples()],
        )]
        anos = sorted(a for a in resumo["ano"].unique() if "–" not in a)
        rps = resumo[resumo["cenario"] == cenario].pivot(index="referencia", columns="ano", values="rps")
        partes += ["RPS por temporada:", _tabela(
            ["Previsão", *anos], [[_rotulo(r), *(_n(rps.loc[r, a], 5) for a in anos)] for r in total["referencia"]],
        )]

    cobertura = por_gp[(por_gp["cenario"] == DEPOIS) & (por_gp["referencia"] == "grid")]
    partes += [
        f"O erro de posição só considera quem tem posição numérica: {_n(100 * cobertura['cobertura_erro_posicao'].mean(), 1)}% "
        "dos candidatos, em média por GP. “Todos iguais” não prevê ordem, por isso fica sem as métricas de ordem.",
    ]
    return "\n\n".join(partes) + "\n"


def escrever_inspecao(por_gp: pd.DataFrame, por_piloto: pd.DataFrame, ano: int = 2024) -> str:
    """Previsto e oficial lado a lado, GP a GP, no cenário depois do grid."""
    gps = por_gp[(por_gp["cenario"] == DEPOIS) & (por_gp["ano"] == ano)]
    pilotos = por_piloto[(por_piloto["cenario"] == DEPOIS) & (por_piloto["ano"] == ano)]
    partes = [
        f"# Previsões simples e primeiro modelo | Inspeção de {ano}",
        "Cenário depois do grid. **Previsto** é a ordem pela posição esperada. **Faixa** é a de 10% a 90% da "
        "previsão do grid, se o piloto terminar classificado. **S** é ficar sem posição oficial.",
    ]
    ordenadas = [r for r in NOMES if r != "uniforme"]
    for rodada, prova in gps.groupby("rodada"):
        do_gp = pilotos[pilotos["rodada"] == rodada]
        previsto = do_gp[do_gp["referencia"] != "uniforme"].pivot(index="piloto", columns="referencia", values="posicao_prevista")
        grid = do_gp[do_gp["referencia"] == "grid"].set_index("piloto")
        rps = prova.set_index("referencia")["rps"]
        partes += [
            f"## {rodada}. {prova['gp'].iloc[0]}",
            f"{prova['candidatos'].iloc[0]} candidatos, {prova['sem_posicao'].iloc[0]} em S. "
            f"Chance de S prevista: {_n(100 * grid['p_s'].iloc[0], 1)}% para cada um. "
            "RPS: " + ", ".join(f"{NOMES[r]} {_n(rps[r])}" for r in NOMES) + ".",
        ]
        linhas = []
        chegada = grid.assign(ordem=[99 if a == "S" else int(a) for a in grid["posicao_oficial"]]).sort_values(["ordem", "posicao_prevista"])
        for piloto, l in chegada.iterrows():
            linhas.append([
                DRIVER_NAME[piloto], l["posicao_oficial"], "" if l["status"] == "TERMINOU" else l["status"],
                "boxes" if l["largada_boxes"] else str(l["grid"]), *(str(previsto.loc[piloto, r]) for r in ordenadas),
                f"{l['faixa_se_classificado_10']} a {l['faixa_se_classificado_90']}", _n(l["p_vitoria"] * 100, 1) + "%",
            ])
        partes.append(_tabela(
            ["Piloto", "Oficial", "Status", "Largada", *(f"Previsto: {NOMES[r]}" for r in ordenadas),
             "Faixa", "Chance de vitória (grid)"], linhas))
    return "\n\n".join(partes) + "\n"
