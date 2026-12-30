"""Arquivos baixados: todos com origem registrada, inteiros e sem temporada reservada."""

from __future__ import annotations

import csv

import pytest

from src.f1_prediction.data.build_race_table import PASTA_DADOS
from src.f1_prediction.data.manifest import MANIFESTO, impressao_digital, ler_manifesto
from src.f1_prediction.data.openf1 import PASTA_OPENF1, TIPOS


def ler(ano: int, tipo: str) -> list[dict]:
    with (PASTA_OPENF1 / str(ano) / f"{tipo}.csv").open(encoding="utf-8", newline="") as arquivo:
        return list(csv.DictReader(arquivo))


def test_todo_arquivo_baixado_esta_no_manifesto_e_nao_mudou():
    """Pega edição sem querer, como abrir e salvar um CSV no Excel."""
    arquivos = {p.relative_to(MANIFESTO.parent).as_posix(): p for pasta in (PASTA_DADOS, PASTA_OPENF1) for p in pasta.rglob("*") if p.is_file()}
    manifesto = ler_manifesto()
    assert sorted(arquivos) == sorted(manifesto)
    assert [c for c, p in arquivos.items() if impressao_digital(p) != manifesto[c]["sha256"]] == []


def test_nenhum_arquivo_de_2026():
    assert [p.name for p in MANIFESTO.parent.rglob("*") if "2026" in p.name] == []


@pytest.mark.parametrize("ano, corridas, sprints", [(2023, 22, 6), (2024, 24, 6), (2025, 24, 6)])
def test_openf1_tem_a_temporada_inteira(ano: int, corridas: int, sprints: int):
    """Só conta sessões e chaves. Não usa nenhum resultado, nem em 2025."""
    assert sorted(p.stem for p in (PASTA_OPENF1 / str(ano)).iterdir()) == sorted(TIPOS)
    sessoes = {s["session_key"]: s["session_name"] for s in ler(ano, "sessions") if s["is_cancelled"] == "False"}
    com_resultado = [sessoes[chave] for chave in {l["session_key"] for l in ler(ano, "session_result")}]
    assert {n: com_resultado.count(n) for n in ("Race", "Qualifying", "Sprint", "Sprint Qualifying")} == {
        "Race": corridas, "Qualifying": corridas, "Sprint": sprints, "Sprint Qualifying": sprints,
    }
    com_grid = [sessoes[chave] for chave in {l["session_key"] for l in ler(ano, "starting_grid")}]
    assert com_grid.count("Qualifying") == corridas
