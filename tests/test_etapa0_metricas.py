"""Etapa 0: métricas contra valores calculados à mão."""

from __future__ import annotations

import unittest

import numpy as np

from src.etapa0 import metricas


class RPSTests(unittest.TestCase):
    def test_previsao_perfeita_da_zero(self) -> None:
        posicao = np.array([1, 2, 3, 0])
        perfeita = np.array([[1, 1, 1, 1], [0, 1, 1, 1], [0, 0, 1, 1], [0, 0, 0, 0]], dtype=float)
        np.testing.assert_array_equal(metricas.rps_por_piloto(perfeita, posicao), np.zeros(4))

    def test_uniforme_em_20_posicoes_sem_s(self) -> None:
        # Sem S, o último corte é sempre 1 dos dois lados e sai da conta: ficam 19.
        uniforme = np.tile(np.arange(1, 21) / 20, (20, 1))[:, :19]
        self.assertAlmostEqual(metricas.rps_por_piloto(uniforme, np.arange(1, 21)).mean(), 0.175, places=12)

    def test_dois_pilotos_e_s(self) -> None:
        acumulada = np.array([[0.60, 0.90], [0.60, 0.90]])  # 0,60 / 0,30 / 0,10
        vitoria, sem_posicao = metricas.rps_por_piloto(acumulada, np.array([1, 0]))
        self.assertAlmostEqual(vitoria, 0.085, places=12)
        self.assertAlmostEqual(sem_posicao, 0.585, places=12)


class BrierTests(unittest.TestCase):
    def setUp(self) -> None:
        self.acumulada = np.array([[0.5, 0.7, 0.8, 0.9], [0.3, 0.6, 0.8, 0.9], [0.1, 0.4, 0.6, 0.9], [0.0, 0.1, 0.4, 0.9]])
        self.posicao = np.array([1, 0, 2, 3])

    def test_vitoria_e_a_soma_entre_os_pilotos(self) -> None:
        self.assertAlmostEqual(metricas.brier_vitoria(self.acumulada, self.posicao), 0.25 + 0.09 + 0.01 + 0.0)

    def test_podio_e_a_soma_dividida_por_tres(self) -> None:
        self.assertAlmostEqual(metricas.brier_podio(self.acumulada, self.posicao), (0.04 + 0.64 + 0.16 + 0.36) / 3)

    def test_s_e_a_media_entre_os_pilotos(self) -> None:
        self.assertAlmostEqual(metricas.brier_s(np.full(4, 0.1), self.posicao), (3 * 0.01 + 0.81) / 4)


class OrdemTests(unittest.TestCase):
    def test_kendall_sem_empate(self) -> None:
        self.assertEqual(metricas.kendall_tau_b(np.array([1, 2, 3, 4]), np.array([1, 2, 3, 4])), 1.0)
        self.assertEqual(metricas.kendall_tau_b(np.array([4, 3, 2, 1]), np.array([1, 2, 3, 4])), -1.0)

    def test_kendall_com_dois_pilotos_em_s(self) -> None:
        # 5 pares concordantes e 1 empatado no resultado: 5 / raiz(6 · 5).
        valor = metricas.kendall_tau_b(np.array([1, 2, 3, 4]), np.array([1, 2, 0, 0]))
        self.assertAlmostEqual(valor, 5 / np.sqrt(30))

    def test_top_divide_por_k_e_ignora_s(self) -> None:
        prevista, posicao = np.array([1, 2, 3, 4, 5]), np.array([2, 0, 1, 3, 4])
        self.assertAlmostEqual(metricas.acerto_top(prevista, posicao, 3), 2 / 3)
        self.assertAlmostEqual(metricas.acerto_top(prevista, posicao, 5), 4 / 5)

    def test_erro_de_posicao_ignora_s(self) -> None:
        self.assertAlmostEqual(metricas.erro_medio_de_posicao(np.array([1, 2, 3]), np.array([2, 0, 1])), 1.5)


if __name__ == "__main__":
    unittest.main()
