"""
src/etapa0/relatorio.py
=======================
Responsabilidade única: escrever os relatórios em Markdown de uma execução.
"""

from __future__ import annotations

import pandas as pd

from src.etapa0.avaliacao import NOMES
from src.etapa0.dados import ANTES, DEPOIS, Base

TITULOS = {ANTES: "Antes da classificação", DEPOIS: "Depois do grid"}


def _n(valor: float, casas: int = 4) -> str:
    return "–" if pd.isna(valor) else f"{valor:.{casas}f}".replace(".", ",")


def _no_meio(referencia: str) -> str:
    """Nome da referência no meio de uma frase."""
    nome = NOMES[referencia]
    return nome if nome[:2].isupper() else nome[0].lower() + nome[1:]


def _tabela(cabecalho: list[str], linhas: list[list[str]], numericas_desde: int = 1) -> str:
    regua = ["---" if i < numericas_desde else "---:" for i in range(len(cabecalho))]
    return "\n".join("| " + " | ".join(l) + " |" for l in [cabecalho, regua, *linhas])


def escrever_relatorio(
    execucao: str, versao: str, base: Base, resumo: pd.DataFrame, por_gp: pd.DataFrame, controles: pd.DataFrame,
) -> str:
    """Resumo da execução: referências, temporadas, controles e casos."""
    partes = [
        "# Etapa 0 | Relatório da execução",
        f"**Execução:** `{execucao}`  \n**Código:** {versao}",
        "RPS e Briers menores são melhores. Cada GP tem o mesmo peso.",
    ]
    for cenario, titulo in TITULOS.items():
        total = resumo[(resumo["cenario"] == cenario) & resumo["ano"].str.contains("–")]
        partes += [f"## {titulo}, 2021–2024", _tabela(
            ["Referência", "GPs", "RPS", "Brier vitória", "Brier pódio", "Brier S", "τ-b", "Top-3", "Top-5", "Erro de posição"],
            [[NOMES[r.referencia], str(r.gps), _n(r.rps, 5), _n(r.brier_vitoria), _n(r.brier_podio), _n(r.brier_s),
              _n(r.kendall_tau_b, 3), _n(r.top3, 3), _n(r.top5, 3), _n(r.erro_medio_posicao, 2)] for r in total.itertuples()],
        )]
        anos = sorted(a for a in resumo["ano"].unique() if "–" not in a)
        rps = resumo[resumo["cenario"] == cenario].pivot(index="referencia", columns="ano", values="rps")
        partes += ["RPS por temporada:", _tabela(
            ["Referência", *anos], [[NOMES[r], *(_n(rps.loc[r, a], 5) for a in anos)] for r in total["referencia"]],
        )]

    cobertura = por_gp[(por_gp["cenario"] == DEPOIS) & (por_gp["referencia"] == "grid")]
    partes += [
        f"O erro de posição só considera quem tem posição numérica: {_n(100 * cobertura['cobertura_erro_posicao'].mean(), 1)}% "
        "dos candidatos, em média por GP. O uniforme não prevê ordem, por isso não tem métricas de ordem.",
        "## Controles",
        "Valores calculados antes, em Node, comparados GP a GP com os desta execução.",
        _tabela(["Controle", "Esperado", "Obtido", "Maior diferença em um GP", "GPs acima de 0,00001"],
                [[f"`{c.controle}`", _n(c.esperado, 5), _n(c.obtido, 5), f"{c.maior_diferenca_por_gp:.0e}".replace("e-0", "e-"),
                  str(c.gps_acima_da_tolerancia)] for c in controles.itertuples()]),
        "## Casos",
    ]
    contagem = base.conciliacao.groupby("caso", sort=False)["conferido"].agg(["size", "sum"])
    partes += [
        _tabela(["Caso", "Quantidade", "Conferidos"], [[f"`{i}`", str(l["size"]), str(int(l["sum"]))] for i, l in contagem.iterrows()]
                + [["**Total**", str(len(base.conciliacao)), str(int(base.conciliacao["conferido"].sum()))]]),
    ]
    reconstruidos = base.corridas[base.corridas["corte_reconstruido"]]
    nomes = ", ".join(f"{c.gp} {c.ano}" for c in reconstruidos.itertuples()) or "nenhum"
    partes += [f"Corte depois do grid reconstruído: {nomes}."]
    return "\n\n".join(partes) + "\n"


def escrever_inspecao(base: Base, por_gp: pd.DataFrame, por_piloto: pd.DataFrame, ano: int = 2024) -> str:
    """Previsto e oficial lado a lado, GP a GP, no cenário depois do grid."""
    gps = por_gp[(por_gp["cenario"] == DEPOIS) & (por_gp["ano"] == ano)]
    pilotos = por_piloto[(por_piloto["cenario"] == DEPOIS) & (por_piloto["ano"] == ano)]
    tabela = base.tabela[(base.tabela["ano"] == ano) & base.tabela["candidato_depois"]].set_index(["rodada", "piloto"])
    partes = [
        f"# Etapa 0 | Inspeção de {ano}",
        "Cenário depois do grid. **Previsto** é a ordem pela posição esperada. **Faixa** é a de 10% a 90% da "
        "referência de grid, se o piloto terminar classificado. **S** é ficar sem posição oficial.",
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
            "RPS: " + ", ".join(f"{_no_meio(r)} {_n(rps[r])}" for r in NOMES) + ".",
        ]
        linhas = []
        chegada = grid.assign(ordem=[99 if a == "S" else int(a) for a in grid["posicao_oficial"]]).sort_values(["ordem", "posicao_prevista"])
        for piloto, l in chegada.iterrows():
            t = tabela.loc[(rodada, piloto)]
            largada = "boxes" if t["largada_boxes"] else str(t["grid_publicado"])
            linhas.append([
                l["nome"], l["posicao_oficial"], "" if l["status_resultado"] == "TERMINOU" and not t["dnf"] else t["status_resultado"],
                largada, *(str(previsto.loc[piloto, r]) for r in ordenadas),
                f"{l['faixa_se_classificado_10']} a {l['faixa_se_classificado_90']}", _n(l["p_vitoria"] * 100, 1) + "%",
            ])
        partes.append(_tabela(
            ["Piloto", "Oficial", "Status", "Largada", *(f"Previsto: {_no_meio(r)}" for r in ordenadas),
             "Faixa", "Chance de vitória (grid)"], linhas))
    return "\n\n".join(partes) + "\n"
