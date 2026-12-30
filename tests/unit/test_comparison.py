"""Intervalo, regra de adoção e pareamento, contra contas feitas à parte."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from src.f1_prediction.evaluation.comparison import Ganho, comparar, decidir, intervalos


def test_intervalo_confere_com_todos_os_sorteios_possiveis() -> None:
    # Temporadas de 10 e de 7 GPs dão blocos de 5 + 5 e de 5 + 2: são 10² × 7² sorteios.
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=10), rng.normal(1.0, size=7)
    bloco = lambda ganhos, inicio, tamanho: sum(ganhos[(inicio + k) % len(ganhos)] for k in range(tamanho))
    medias = [
        (bloco(a, i, 5) + bloco(a, j, 5) + bloco(b, k, 5) + bloco(b, l, 2)) / 17
        for i, j, k, l in itertools.product(range(10), range(10), range(7), range(7))
    ]
    todos = np.concatenate([a, b])
    (ganho,) = intervalos(todos[None], np.repeat([2021, 2022], [10, 7]), 200_000)
    assert ganho.media == pytest.approx(todos.mean())
    np.testing.assert_allclose([ganho.inferior, ganho.superior], np.quantile(medias, [0.025, 0.975]), atol=0.01)


@pytest.mark.parametrize("rps, vitoria, podio, esperado", [
    # O RPS decide sozinho, mesmo com os Briers piores.
    ((0.0010, 0.0001, 0.0020), (-0.1, -0.2, -0.01), (-0.1, -0.2, -0.01), "vence_rps"),
    # Ganho de RPS pequeno demais, ou com o limite em zero: vai para o desempate.
    ((0.0009, 0.0001, 0.0020), (0.1, 0.01, 0.2), (0.0, -0.1, 0.1), "vence_vitoria"),
    ((0.0020, 0.0000, 0.0040), (0.1, 0.01, 0.2), (-0.1, -0.2, 0.0), "vence_vitoria"),
    ((0.0009, 0.0001, 0.0020), (0.1, 0.00, 0.2), (0.0, -0.1, 0.1), "nao_vence"),
    # O RPS pode ser pior em 0,001: não há desempate.
    ((0.0000, -0.0010, 0.0010), (0.1, 0.01, 0.2), (0.0, -0.1, 0.1), "nao_vence"),
    # O pódio veta.
    ((0.0000, -0.0009, 0.0010), (0.1, 0.01, 0.2), (-0.1, -0.2, -0.001), "nao_vence"),
])
def test_regra_de_adocao(rps: tuple, vitoria: tuple, podio: tuple, esperado: str) -> None:
    assert decidir(Ganho(*rps), Ganho(*vitoria), Ganho(*podio)) == esperado


def medidas(referencia: str, rps: float, kendall: float) -> pd.DataFrame:
    """Dez GPs inventados, com a mesma medida em todos."""
    return pd.DataFrame({
        "cenario": "depois_do_grid", "referencia": referencia, "ano": np.repeat([2021, 2022], 5), "rodada": [*range(1, 6)] * 2,
        "candidatos": 20, "rps": rps, "brier_vitoria": 0.8, "brier_podio": 0.6, "kendall_tau_b": kendall,
    })


def test_ganho_e_positivo_quando_o_modelo_e_melhor() -> None:
    por_gp = pd.concat([medidas("modelo", 0.13, 0.5), medidas("adversario", 0.14, 0.4)]).sample(frac=1, random_state=0)
    c = comparar(por_gp, "depois_do_grid", "modelo", "adversario", 1_000).set_index("metrica")
    assert c["ganho"].to_dict() == pytest.approx({"rps": 0.01, "brier_vitoria": 0.0, "brier_podio": 0.0, "kendall_tau_b": 0.1})
    assert c.loc["rps", ["valor_modelo", "valor_adversario", "ganho_2021", "ganho_2022"]].tolist() == pytest.approx([0.13, 0.14, 0.01, 0.01])
    assert (c.loc["rps", "gps_melhores"], c.loc["brier_vitoria", "gps_melhores"], c.loc["rps", "gps"]) == (10, 0, 10)
    assert set(c["decisao"]) == {"vence_rps"}


def test_adversario_sem_ordem_fica_sem_kendall() -> None:
    por_gp = pd.concat([medidas("modelo", 0.13, 0.5), medidas("adversario", 0.14, float("nan"))])
    assert list(comparar(por_gp, "depois_do_grid", "modelo", "adversario", 1_000)["metrica"]) == ["rps", "brier_vitoria", "brier_podio"]


@pytest.mark.parametrize("outro", [
    medidas("adversario", 0.14, 0.4).iloc[1:],              # falta um GP
    medidas("adversario", 0.14, 0.4).assign(candidatos=19),  # um piloto a menos
])
def test_so_compara_os_mesmos_gps_e_candidatos(outro: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="mesmos GPs e candidatos"):
        comparar(pd.concat([medidas("modelo", 0.13, 0.5), outro]), "depois_do_grid", "modelo", "adversario", 1_000)
