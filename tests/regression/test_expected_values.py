"""Valores de conferência: o código repete, GP a GP, o que scripts independentes em Node calcularam.

``tests/fixtures/expected_values_by_race.csv`` tem dois grupos:

    inicial  só as três correções de grid conhecidas no começo do projeto
    final    todas as correções
"""

from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd

from src.f1_prediction.data.build_race_table import carregar_casos, carregar_resultados, montar_tabela
from src.f1_prediction.data.race_table import ANOS, DEPOIS, carregar_tabela
from src.f1_prediction.evaluation.backtest import avaliar

ESPERADOS = Path(__file__).resolve().parents[1] / "fixtures" / "expected_values_by_race.csv"
TOLERANCIA = 1e-5
CORRECOES_INICIAIS = {
    (2020, "Italy", "10"),           # Gasly: 10º no grid
    (2021, "Emilia Romagna", "33"),  # Verstappen: 3º no grid
    (2021, "Great Britain", "22"),   # Tsunoda: 16º no grid
}


def tabela_inicial() -> pd.DataFrame:
    """Tabela só com as três correções iniciais de grid."""
    casos = carregar_casos()
    iniciais = [chave in CORRECOES_INICIAIS for chave in zip(casos["ano"], casos["gp"], casos["numero"])]
    return montar_tabela(carregar_resultados(ANOS), casos[iniciais])


def conferir_controles(final: pd.DataFrame) -> pd.DataFrame:
    """Compara cada coluna de controle com o valor calculado aqui."""
    controle = pd.read_csv(ESPERADOS, encoding="utf-8-sig")
    inicial = tabela_inicial()
    tabelas = {
        "inicial_grid_B": avaliar(inicial, DEPOIS, ["grid"], ajuste="B")[0],
        "inicial_grid_C": avaliar(inicial, DEPOIS, ["grid"], ajuste="C")[0],
        "final_grid_B": avaliar(final, DEPOIS, ["grid"], ajuste="B")[0],
        "final_grid_C": avaliar(final, DEPOIS, ["grid"], ajuste="C")[0],
        "final_media_5_C": avaliar(final, DEPOIS, ["media_5"], ajuste="C")[0],
        "final_pl_global_B": avaliar(final, DEPOIS, ["pl_global"], ajuste="B")[0],
        "final_pl_global_C": avaliar(final, DEPOIS, ["pl_global"], ajuste="C")[0],
    }
    linhas = []
    for nome, tabela in tabelas.items():
        if list(zip(tabela["ano"], tabela["gp"])) != list(zip(controle["ano"], controle["gp"])):
            raise ValueError(f"{nome}: GPs fora da ordem do controle")
        for coluna in controle.columns:
            metrica = coluna.removeprefix(nome + "_")
            if metrica == coluna:
                continue
            diferenca = (tabela[metrica] - controle[coluna]).abs()
            linhas.append({
                "controle": coluna,
                "esperado": controle[coluna].mean(),
                "obtido": tabela[metrica].mean(),
                "maior_diferenca_por_gp": diferenca.max(),
                "gps_acima_da_tolerancia": int((diferenca > TOLERANCIA).sum()),
            })
    return pd.DataFrame(linhas)


class ValoresDeConferenciaTests(unittest.TestCase):
    def test_valores_batem_gp_a_gp(self) -> None:
        controles = conferir_controles(carregar_tabela()).set_index("controle")
        self.assertEqual(len(controles), 21)
        self.assertEqual(controles["gps_acima_da_tolerancia"].sum(), 0)
        for nome, valor in {
            "inicial_grid_B_rps": 0.13072, "final_grid_B_rps": 0.13055, "final_grid_C_rps": 0.12924,
            "final_media_5_C_rps": 0.14063, "final_pl_global_C_rps": 0.13485,
        }.items():
            self.assertAlmostEqual(controles.loc[nome, "obtido"], valor, delta=5.1e-6)


if __name__ == "__main__":
    unittest.main()
