"""
src/etapa0/controles.py
=======================
Responsabilidade única: conferir o Python contra os valores de controle.

``tests/fixtures/expected_values_by_race.csv`` guarda, GP a GP, os valores calculados
antes por scripts independentes em Node. São três grupos:

    inicial  só as três correções de grid conhecidas no começo do projeto
    final    todos os casos aplicados
    fixo     escala do grid fixa, para conferir os Briers
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.etapa0 import modelos
from src.etapa0.avaliacao import ANOS_AVALIADOS, avaliar, medir
from src.etapa0.dados import DEPOIS, RAIZ, Base, carregar_casos, listar_provas, montar_base

TOLERANCIA = 1e-5
CORRECOES_INICIAIS = {
    (2020, "Italy", "10"),           # Gasly: 10º no grid
    (2021, "Emilia Romagna", "33"),  # Verstappen: 3º no grid
    (2021, "Great Britain", "22"),   # Tsunoda: 16º no grid
}


def base_inicial() -> Base:
    """Base só com as três correções iniciais de grid."""
    casos = carregar_casos()
    iniciais = [chave in CORRECOES_INICIAIS for chave in zip(casos["ano"], casos["gp"], casos["numero"])]
    return montar_base(casos=casos[iniciais])


def _grid_com_escala_fixa(base: Base, escalas: np.ndarray) -> pd.DataFrame:
    provas = listar_provas(base.tabela, DEPOIS)
    alvos = [i for i, p in enumerate(provas) if p.entrada.ano in ANOS_AVALIADOS]
    linhas = []
    for i, escala in zip(alvos, escalas):
        entrada, s = provas[i].entrada, modelos.taxa_de_s(provas[:i])
        eta = -escala * entrada.grid
        previsao = modelos.Previsao(entrada, "grid", modelos.acumulada_exata(eta, s), np.full(len(eta), s), eta=eta)
        linhas.append(medir(provas[i], previsao)[0])
    return pd.DataFrame(linhas)


def conferir_controles(base: Base) -> pd.DataFrame:
    """Compara cada coluna de controle com o valor calculado aqui."""
    controle = pd.read_csv(RAIZ / "tests" / "fixtures" / "expected_values_by_race.csv", encoding="utf-8-sig")
    inicial = base_inicial()
    tabelas = {
        "inicial_grid_B": avaliar(inicial, DEPOIS, ["grid"], ajuste="B")[0],
        "inicial_grid_C": avaliar(inicial, DEPOIS, ["grid"], ajuste="C")[0],
        "final_grid_B": avaliar(base, DEPOIS, ["grid"], ajuste="B")[0],
        "final_grid_C": avaliar(base, DEPOIS, ["grid"], ajuste="C")[0],
        "final_pl_global_B": avaliar(base, DEPOIS, ["pl_global"], ajuste="B")[0],
        "final_pl_global_C": avaliar(base, DEPOIS, ["pl_global"], ajuste="C")[0],
        "fixo_grid_C": _grid_com_escala_fixa(base, controle["fixo_grid_C_escala"].to_numpy()),
    }
    linhas = []
    for nome, tabela in tabelas.items():
        if list(zip(tabela["ano"], tabela["gp"])) != list(zip(controle["ano"], controle["gp"])):
            raise ValueError(f"{nome}: GPs fora da ordem do controle")
        for coluna in controle.columns:
            metrica = coluna.removeprefix(nome + "_")
            if metrica == coluna or metrica == "escala":
                continue
            diferenca = (tabela[metrica].to_numpy() - controle[coluna].to_numpy())
            linhas.append({
                "controle": coluna,
                "esperado": controle[coluna].mean(),
                "obtido": tabela[metrica].mean(),
                "maior_diferenca_por_gp": np.abs(diferenca).max(),
                "gps_acima_da_tolerancia": int((np.abs(diferenca) > TOLERANCIA).sum()),
            })
    return pd.DataFrame(linhas)
