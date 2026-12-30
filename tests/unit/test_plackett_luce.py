"""Ajuste dos pesos do Plackett–Luce, contra contas feitas à parte."""

from __future__ import annotations

import numpy as np
import pytest

from src.f1_prediction.models.plackett_luce import ajustar_pesos

NA_FRENTE, ATRAS = np.array([[1.0], [0.0]]), np.array([[0.0], [1.0]])


def test_dois_pilotos_e_uma_variavel_tem_conta_exata() -> None:
    # Quem tem x = 1 chega na frente em 3 de 4 provas: chance de 3/4, peso log(3).
    assert ajustar_pesos([NA_FRENTE, NA_FRENTE, ATRAS, NA_FRENTE]) == pytest.approx([np.log(3)])


def test_nenhum_peso_vizinho_explica_melhor_as_chegadas() -> None:
    rng = np.random.default_rng(0)
    provas = [rng.normal(size=(pilotos, 2)) for pilotos in (4, 7, 5, 6, 3, 7, 6, 5)]  # tamanhos diferentes de propósito

    def log_chance(pesos: np.ndarray) -> float:
        """Log da chance das ordens de chegada, uma posição por vez."""
        etas = [prova @ pesos for prova in provas]
        return sum(eta[k] - np.log(np.exp(eta[k:]).sum()) for eta in etas for k in range(len(eta)))

    pesos = ajustar_pesos(provas)
    for vizinho in 1e-5 * np.array([[1, 0], [-1, 0], [0, 1], [0, -1]]):
        assert log_chance(pesos + vizinho) < log_chance(pesos)


def test_para_quando_nao_ha_peso_finito() -> None:
    # Quem tem x = 1 chega sempre na frente: o peso cresceria sem fim.
    with pytest.raises(RuntimeError, match="não convergiu"):
        ajustar_pesos([NA_FRENTE] * 5)
