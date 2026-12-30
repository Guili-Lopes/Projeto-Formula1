"""Faixas de chance conferidas à mão."""

from __future__ import annotations

import pandas as pd
import pytest

from src.f1_prediction.evaluation.calibration import calibrar


def test_faixas_favorito_e_sem_posicao() -> None:
    por_piloto = pd.DataFrame({
        "cenario": "depois_do_grid", "referencia": "grid",
        "posicao_prevista": pd.array([1, 2, 3, 4], dtype="Int64"), "posicao_oficial": ["2", "1", "S", "3"],
        "p_vitoria": [0.60, 0.25, 0.07, 0.05], "p_podio": [1.00, 0.80, 0.50, 0.40], "p_s": 0.10,
    })
    c = calibrar(por_piloto).set_index(["evento", "faixa_de", "faixa_ate"])[["casos", "previsto", "observado"]]
    esperado = {
        ("vitoria", 0.05, 0.10): (2, 0.06, 0.0),  # 5% fica na faixa de cima
        ("vitoria", 0.20, 0.30): (1, 0.25, 1.0),
        ("vitoria", 0.50, 1.00): (1, 0.60, 0.0),
        ("vitoria_do_favorito", 0.0, 1.0): (1, 0.60, 0.0),
        ("podio", 0.30, 0.50): (1, 0.40, 1.0),
        ("podio", 0.50, 1.00): (3, 2.30 / 3, 2 / 3),  # 100% entra na última; quem ficou sem posição não foi ao pódio
        ("sem_posicao", 0.10, 0.20): (4, 0.10, 0.25),
    }
    assert list(c.index) == list(esperado)
    for chave, valores in esperado.items():
        assert tuple(c.loc[chave]) == pytest.approx(valores), chave


def test_quem_da_a_mesma_chance_a_todos_nao_tem_favorito() -> None:
    iguais = pd.DataFrame({
        "cenario": "depois_do_grid", "referencia": "uniforme", "posicao_prevista": pd.array([None, None], dtype="Int64"),
        "posicao_oficial": ["1", "2"], "p_vitoria": 0.5, "p_podio": 1.0, "p_s": 0.0,
    })
    assert "vitoria_do_favorito" not in set(calibrar(iguais)["evento"])
