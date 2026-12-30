"""Tabelas feitas à mão em data/reference: horários conferidos com a OpenF1 e linhas de 2025 com o CSV."""

from __future__ import annotations

import csv

import pandas as pd
import pytest

from src.f1_prediction.data.race_table import PASTA_DADOS, carregar_casos, carregar_corridas, montar_base


@pytest.fixture(scope="module")
def corridas_2025() -> dict[tuple[str, str], dict]:
    """Linhas do CSV por GP e número. O carregador recusa 2025; aqui só se conferem chaves, cópias e grid."""
    with (PASTA_DADOS / "Season2025" / "Formula1_2025Season_RaceResults.csv").open(encoding="utf-8-sig", newline="") as arquivo:
        return {(l["Track"], l["No"].strip()): l for l in csv.DictReader(arquivo)}


def casos_2025() -> list[dict]:
    casos = carregar_casos()
    return casos[casos["ano"] == 2025].to_dict("records")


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
    assert tabela["url_horarios"].is_unique
    assert all(url.startswith(f"https://www.formula1.com/en/racing/{ano}/") for url, ano in zip(tabela["url_horarios"], tabela["ano"]))


@pytest.mark.parametrize("ano", [2023, 2024, 2025])
@pytest.mark.parametrize("sessao, coluna", [("Race", "largada_utc"), ("Qualifying", "classificacao_utc")])
def test_horarios_batem_com_a_openf1(ano, sessao, coluna):
    tabela = horarios().query("ano == @ano")
    sessoes = pd.read_csv(PASTA_DADOS.parent / "openf1" / str(ano) / "sessions.csv").query("not is_cancelled and session_name == @sessao")
    openf1 = sorted(pd.to_datetime(sessoes["date_start"], utc=True))
    assert len(openf1) == len(tabela)
    diferentes = {gp: hora - nossa for gp, nossa, hora in zip(tabela["gp"], tabela[coluna], openf1) if hora != nossa}
    # Austrália 2023: a OpenF1 usa no sábado o fuso de domingo, já sem o horário de verão.
    assert diferentes == ({"Australia": pd.Timedelta(hours=1)} if (ano, sessao) == (2023, "Qualifying") else {})


def test_2025_tem_os_24_gps_na_ordem_do_csv(corridas_2025):
    tabela = horarios().query("ano == 2025")
    assert list(tabela["gp"]) == list(dict.fromkeys(gp for gp, _ in corridas_2025))
    assert list(tabela["rodada"]) == list(range(1, 25))


def test_cada_correcao_de_2025_guarda_o_valor_original(corridas_2025):
    casos = casos_2025()
    assert [c["caso"] for c in casos].count("BOXES_NO_GRID") == 22 and len(casos) == 23
    for caso in casos:
        linha = corridas_2025[(caso["gp"], caso["numero"])]
        original = [linha[c].strip() for c in ("Driver", "Position", "Starting Grid", "Time/Retired")]
        assert original == [caso[c] for c in ("piloto", "posicao_csv", "grid_csv", "status_csv")]
        assert caso["fonte"].startswith("https://www.fia.com/")


def test_grid_corrigido_de_2025_vai_de_1_a_n_com_os_boxes_no_fim(corridas_2025):
    oficial = {(c["gp"], c["numero"]): c for c in casos_2025()}
    for gp in dict.fromkeys(gp for gp, _ in corridas_2025):
        grid = {n: int(oficial.get((g, n), {}).get("grid_oficial", l["Starting Grid"])) for (g, n), l in corridas_2025.items() if g == gp}
        boxes = {n for n in grid if oficial.get((gp, n), {}).get("caso") == "BOXES_NO_GRID"}
        assert sorted(grid.values()) == list(range(1, len(grid) + 1)), gp
        assert {grid[n] for n in boxes} == set(range(len(grid) - len(boxes) + 1, len(grid) + 1)), gp


def test_2025_fica_fora_da_base_de_desenvolvimento():
    base = montar_base()
    assert [t["ano"].max() for t in (base.tabela, base.corridas, base.conciliacao)] == [2024, 2024, 2024]
