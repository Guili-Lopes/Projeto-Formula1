"""Previsões sem vazamento, probabilidades coerentes e simulação."""

from __future__ import annotations

import dataclasses
import math
import unittest

import numpy as np
import pandas as pd

from src.f1_prediction.data.build_race_table import carregar_casos, carregar_resultados, montar_tabela
from src.f1_prediction.data.race_table import ANOS, ANTES, CENARIOS, DEPOIS, Entrada, carregar_tabela, listar_provas
from src.f1_prediction.evaluation.backtest import DISPONIVEIS, prever_referencia
from src.f1_prediction.models.plackett_luce import Previsao, acumulada_exata

RESULTADO = ["posicao_csv", "status_csv"]


def embaralhar_resultados(resultados: pd.DataFrame, casos: pd.DataFrame, inicio: tuple[int, str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Troca entre os pilotos o resultado do GP ``inicio`` e dos seguintes, com um abandono a mais em cada um."""
    r, c, rng = resultados.copy(), casos.copy(), np.random.default_rng(1)
    gps = list(dict.fromkeys(zip(r["ano"], r["gp"])))  # na ordem do calendário
    for ano, gp in gps[gps.index(inicio):]:
        linhas, colunas = r.index[(r["ano"] == ano) & (r["gp"] == gp)], [*RESULTADO, "pontos"]
        r.loc[linhas, colunas] = r.loc[rng.permutation(linhas), colunas].to_numpy()
        ultimo = pd.to_numeric(r.loc[linhas, "posicao_csv"], errors="coerce").idxmax()
        r.loc[ultimo, RESULTADO] = ["NC", "DNF"]
    # Cada caso guarda uma cópia do resultado do CSV, só para conferência.
    chave = ["ano", "gp", "numero"]
    c[RESULTADO] = c[chave].merge(r[chave + RESULTADO], on=chave, how="left")[RESULTADO].fillna("").to_numpy()
    return r, c


class VazamentoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.resultados, cls.casos, cls.tabela = carregar_resultados(ANOS), carregar_casos(), carregar_tabela()

    def conferir(self, ano: int, gp: str, cenario: str) -> None:
        """O resultado do GP e dos seguintes não pode mudar o que se sabia no corte."""
        original = listar_provas(self.tabela, cenario)
        alterada = listar_provas(montar_tabela(*embaralhar_resultados(self.resultados, self.casos, (ano, gp))), cenario)
        alvo = next(i for i, p in enumerate(original) if (p.entrada.ano, p.entrada.gp) == (ano, gp))
        self.assertFalse(np.array_equal(original[alvo].resultado.posicao, alterada[alvo].resultado.posicao))

        for a, b in zip(original, alterada, strict=True):
            self.assertEqual(a.entrada.pilotos, b.entrada.pilotos)
            np.testing.assert_array_equal(a.entrada.grid, b.entrada.grid)

        for referencia in DISPONIVEIS[cenario]:
            antes, depois = (prever_referencia(p, referencia, [ano]) for p in (original, alterada))
            with self.subTest(gp=original[alvo].entrada.gp, cenario=cenario, referencia=referencia):
                for i in (i for i in antes if i <= alvo):
                    np.testing.assert_array_equal(antes[i].acumulada, depois[i].acumulada)
                    np.testing.assert_array_equal(antes[i].p_s, depois[i].p_s)
                np.testing.assert_array_equal(antes[alvo].simular(500, 7), depois[alvo].simular(500, 7))
                # O teste só vale se a previsão reagir ao passado: o GP seguinte precisa mudar.
                self.assertFalse(np.array_equal(antes[alvo + 1].acumulada, depois[alvo + 1].acumulada))

    def test_resultado_do_primeiro_gp_de_2022_nao_vaza(self) -> None:
        self.conferir(2022, "Bahrain", DEPOIS)

    def test_resultado_do_brasil_2024_nao_vaza(self) -> None:
        self.conferir(2024, "Brazil", DEPOIS)

    def test_resultado_do_brasil_2023_nao_vaza_antes_da_classificacao(self) -> None:
        self.conferir(2023, "Brazil", ANTES)

    def test_grid_nao_chega_ao_cenario_antes_da_classificacao(self) -> None:
        t = self.tabela.assign(grid=21 - self.tabela["grid"])
        for referencia in DISPONIVEIS[ANTES]:
            a, b = (prever_referencia(listar_provas(x, ANTES), referencia, [2021]) for x in (self.tabela, t))
            for i in a:
                np.testing.assert_array_equal(a[i].acumulada, b[i].acumulada)
        a, b = (prever_referencia(listar_provas(x, DEPOIS), "grid", [2021]) for x in (self.tabela, t))
        self.assertTrue(all(not np.array_equal(a[i].acumulada, b[i].acumulada) for i in a))


class ProbabilidadeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        tabela = carregar_tabela()
        cls.previsoes = [
            p for cenario in CENARIOS for r in DISPONIVEIS[cenario]
            for p in prever_referencia(listar_provas(tabela, cenario), r, [2024]).values()
        ]

    def test_cada_piloto_soma_1(self) -> None:
        self.assertEqual(len(self.previsoes), 24 * 7)
        for p in self.previsoes:
            self.assertGreaterEqual(p.probabilidades.min(), 0.0)
            np.testing.assert_allclose(p.probabilidades.sum(axis=1) + p.p_s, 1.0, atol=1e-9)

    def test_cada_posicao_tem_no_maximo_um_ocupante_esperado(self) -> None:
        for p in self.previsoes:
            self.assertLessEqual(p.probabilidades.sum(axis=0).max(), 1.0 + 1e-9)

    def test_na_simulacao_cada_posicao_tem_um_ocupante_e_s_admite_varios(self) -> None:
        for p in self.previsoes[::24]:
            posicoes = p.simular(2_000, semente=42)
            classificados = (posicoes > 0).sum(axis=1)
            for prova, m in zip(posicoes, classificados):
                self.assertEqual(sorted(prova[prova > 0]), list(range(1, m + 1)))
            self.assertGreater((posicoes == 0).sum(axis=1).max(), 1)

    def test_simulacao_confere_com_a_conta_exata(self) -> None:
        for p in self.previsoes[23::24]:
            posicoes = p.simular(100_000, semente=42)
            cortes = np.arange(1, p.acumulada.shape[1] + 1)
            simulada = ((posicoes[:, :, None] > 0) & (posicoes[:, :, None] <= cortes)).mean(axis=0)
            with self.subTest(referencia=p.referencia, cenario=p.entrada.cenario):
                self.assertLess(np.abs(simulada - p.acumulada).max(), 0.008)  # cinco erros-padrão

    def test_mesma_semente_repete_a_simulacao(self) -> None:
        p = self.previsoes[-1]
        np.testing.assert_array_equal(p.simular(100, 1), p.simular(100, 1))
        self.assertFalse(np.array_equal(p.simular(100, 1), p.simular(100, 2)))

    def test_conta_exata_respeita_o_numero_de_classificados(self) -> None:
        # Somando os pilotos, a chance de ficar até a posição k é E[min(k, classificados)].
        n, s = 7, 0.2
        acumulada = acumulada_exata(np.array([2.0, 1.0, 0.5, 0.0, 0.0, -1.0, -3.0]), s)
        binomial = [math.comb(n, m) * (1 - s) ** m * s ** (n - m) for m in range(n + 1)]
        for k in range(1, n + 1):
            self.assertAlmostEqual(acumulada[:, k - 1].sum(), sum(q * min(k, m) for m, q in enumerate(binomial)), places=10)

    def test_dois_pilotos_sem_s_seguem_plackett_luce(self) -> None:
        acumulada = acumulada_exata(np.log([3.0, 1.0]), 0.0)
        np.testing.assert_allclose(acumulada, [[0.75, 1.0], [0.25, 1.0]], atol=1e-10)


class OrdemPrevistaTests(unittest.TestCase):
    def test_desempate_pelo_grid_e_depois_pelo_codigo(self) -> None:
        entrada = Entrada(2024, 1, "Teste", DEPOIS, ("AAA", "BBB", "CCC"), np.array([3.0, 3.0, 1.0]))
        eta = np.zeros(3)
        previsao = Previsao(entrada, "grid", acumulada_exata(eta, 0.1), np.full(3, 0.1), eta=eta)
        self.assertEqual(previsao.posicao_prevista().tolist(), [2, 3, 1])
        sem_grid = dataclasses.replace(previsao, entrada=dataclasses.replace(entrada, grid=None))
        self.assertEqual(sem_grid.posicao_prevista().tolist(), [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
