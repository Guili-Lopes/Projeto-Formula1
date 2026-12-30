"""Tabelas de data/reference: horários, classificação oficial e correções, com origem e conferência."""

from __future__ import annotations

import pandas as pd
import pytest

from src.f1_prediction.data.build_race_table import PASTA_REFERENCIA, carregar_casos, carregar_corridas
from src.f1_prediction.data.openf1 import PASTA_OPENF1


def horarios() -> pd.DataFrame:
    tabela = carregar_corridas()
    colunas = ["classificacao_utc", "grid_final_publicado_utc", "largada_utc"]
    tabela[colunas] = tabela[colunas].apply(pd.to_datetime, utc=True)  # vazio vira NaT
    return tabela


def test_todo_gp_tem_horarios_em_ordem_e_pagina_de_origem():
    tabela = horarios()
    assert len(tabela) == 152
    assert (tabela["classificacao_utc"] < tabela["largada_utc"]).all()
    sem_grid = tabela["grid_final_publicado_utc"].isna()  # a FIA não lista o documento
    assert tabela.loc[sem_grid, ["ano", "gp"]].values.tolist() == [[2021, "Great Britain"]]
    com_grid = tabela[~sem_grid]
    assert com_grid["grid_final_publicado_utc"].between(com_grid["classificacao_utc"], com_grid["largada_utc"], inclusive="neither").all()
    for coluna, inicio in (("url_horarios", "https://www.formula1.com/en/racing"), ("url_classificacao", "https://www.formula1.com/en/results")):
        assert tabela[coluna].is_unique
        assert all(url.startswith(f"{inicio}/{ano}/") for url, ano in zip(tabela[coluna], tabela["ano"]))


@pytest.mark.parametrize("ano", [2023, 2024, 2025])
@pytest.mark.parametrize("sessao, coluna", [("Race", "largada_utc"), ("Qualifying", "classificacao_utc")])
def test_horarios_batem_com_a_openf1(ano, sessao, coluna):
    tabela = horarios().query("ano == @ano")
    sessoes = pd.read_csv(PASTA_OPENF1 / str(ano) / "sessions.csv").query("not is_cancelled and session_name == @sessao")
    openf1 = sorted(pd.to_datetime(sessoes["date_start"], utc=True))
    assert len(openf1) == len(tabela)
    diferentes = {gp: hora - nossa for gp, nossa, hora in zip(tabela["gp"], tabela[coluna], openf1) if hora != nossa}
    # Austrália 2023: a OpenF1 usa no sábado o fuso de domingo, já sem o horário de verão.
    assert diferentes == ({"Australia": pd.Timedelta(hours=1)} if (ano, sessao) == (2023, "Qualifying") else {})


def test_classificacao_oficial_tem_todos_os_gps():
    """Sete GPs têm 19 linhas: faltou um piloto na classificação ou, em Miami 2022, na página."""
    oficial = pd.read_csv(PASTA_REFERENCIA / "qualifying_results.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    por_gp = oficial.groupby(["ano", "gp"], sort=False).size()
    assert [(int(ano), gp) for ano, gp in por_gp.index] == list(carregar_corridas()[["ano", "gp"]].itertuples(index=False, name=None))
    assert por_gp[por_gp != 20].to_dict() == {
        ("2019", "China"): 19, ("2021", "Monaco"): 19, ("2021", "Hungary"): 19, ("2022", "Miami"): 19,
        ("2024", "Australia"): 19, ("2024", "Netherlands"): 19, ("2025", "Brazil"): 19,
    }
    assert oficial.loc[~oficial["posicao"].str.isdigit(), "posicao"].value_counts().to_dict() == {"NC": 24, "DQ": 13, "RT": 4}


def test_correcoes_por_tipo_com_tratamento_e_fonte():
    casos = carregar_casos()
    assert casos["caso"].value_counts().to_dict() == {
        "BOXES_NO_GRID": 83, "GRID_DIVERGENTE": 9, "RETIRADO_ANTES": 5, "GRID_REVISADO_APOS_CORTE": 4,
        "DNS": 3, "EQUIPE_DIVERGENTE": 2, "ABANDONO_SEM_DNF": 2,
    }
    assert casos["ano"].eq(2025).sum() == 24
    assert casos["piloto"].notna().all() and (casos["tratamento"] != "").all()
    assert casos["fonte"].str.startswith("https://").all()
    assert casos.loc[casos["ano"] == 2025, "fonte"].str.startswith("https://www.fia.com/").all()
