"""Média das cinco últimas participações e colunas da posição, conferidas à mão."""

from __future__ import annotations

import numpy as np
import pytest

from src.f1_prediction.data.race_table import ANTES, Entrada, Prova, Resultado
from src.f1_prediction.models.baselines import colunas_da_posicao, x_media_5


def prova(rodada: int, posicoes: dict[str, int]) -> Prova:
    """Prova inventada. Posição 0 é S."""
    posicao = np.array(list(posicoes.values()))
    return Prova(Entrada(2024, rodada, "Teste", ANTES, tuple(posicoes), None), Resultado(posicao, posicao > 0))


def test_media_das_cinco_ultimas_participacoes() -> None:
    historico = [
        prova(1, {"AAA": 3, "BBB": 1, "CCC": 2}),
        prova(2, {"AAA": 1, "BBB": 2, "CCC": 3}),
        prova(3, {"AAA": 2, "BBB": 1}),
        prova(4, {"AAA": 0, "BBB": 1, "CCC": 2}),
        prova(5, {"AAA": 1, "BBB": 3, "CCC": 2}),
        prova(6, {"AAA": 2, "BBB": 1, "CCC": 3}),
    ]
    entrada = Entrada(2024, 7, "Teste", ANTES, ("AAA", "BBB", "CCC", "DDD"), None)
    esperado = [
        (1 + 2 + 4 + 1 + 2) / 5,  # a prova 1 já saiu da conta; o S da prova 4 vale 3 + 1
        (2 + 1 + 1 + 3 + 1) / 5,
        (2 + 3 + 2 + 2 + 3) / 5,  # não correu a prova 3, então a prova 1 ainda conta
        4 + 1,                    # estreante: último lugar mais um
    ]
    np.testing.assert_allclose(x_media_5(entrada, historico), esperado)


def test_o_logaritmo_da_mais_peso_a_frente() -> None:
    posicao, logaritmo = colunas_da_posicao(np.array([1.0, 2.0, 10.0, 20.0])).T
    assert (posicao[0] - posicao[1], posicao[2] - posicao[3]) == (1, 10)
    assert logaritmo[0] - logaritmo[1] == pytest.approx(logaritmo[2] - logaritmo[3]) == pytest.approx(np.log(2))
