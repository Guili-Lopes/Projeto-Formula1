"""Tabelas feitas à mão em data/reference: as linhas de 2025 batem com o CSV e ficam fora da base."""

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


def test_todo_gp_de_2025_tem_horarios_em_ordem(corridas_2025):
    horarios = carregar_corridas()
    horarios = horarios[horarios["ano"] == 2025]
    assert list(horarios["gp"]) == list(dict.fromkeys(gp for gp, _ in corridas_2025))
    assert list(horarios["rodada"]) == list(range(1, 25))
    classificacao, grid, largada = (pd.to_datetime(horarios[c], utc=True) for c in ("classificacao_utc", "grid_final_publicado_utc", "largada_utc"))
    assert (classificacao < grid).all() and (grid < largada).all()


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
        boxes = {n for n in grid if oficial.get((gp, n), {}).get("largada_boxes") == "1"}
        assert sorted(grid.values()) == list(range(1, len(grid) + 1)), gp
        assert {grid[n] for n in boxes} == set(range(len(grid) - len(boxes) + 1, len(grid) + 1)), gp


def test_2025_fica_fora_da_base_de_desenvolvimento():
    base = montar_base()
    assert [t["ano"].max() for t in (base.tabela, base.corridas, base.conciliacao)] == [2024, 2024, 2024]
