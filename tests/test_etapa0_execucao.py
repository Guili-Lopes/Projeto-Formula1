"""Etapa 0: execução completa, com os valores de controle."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.etapa0.dados import Corte
from src.etapa0.executar import executar


class ExecucaoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporaria = tempfile.TemporaryDirectory()
        cls.pasta = executar(Path(cls.temporaria.name))

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporaria.cleanup()

    def test_controles_batem_gp_a_gp(self) -> None:
        controles = pd.read_csv(self.pasta / "controles.csv").set_index("controle")
        self.assertEqual(len(controles), 15)
        self.assertEqual(controles["gps_acima_da_tolerancia"].sum(), 0)
        for nome, valor in {
            "inicial_grid_B_rps": 0.13214, "final_grid_B_rps": 0.13203, "final_grid_C_rps": 0.13064, "final_pl_global_C_rps": 0.13485,
        }.items():
            self.assertAlmostEqual(controles.loc[nome, "obtido"], valor, delta=5.1e-6)

    def test_cinco_referencias_em_90_gps(self) -> None:
        por_gp = pd.read_csv(self.pasta / "resultados_por_gp.csv")
        contagem = por_gp.groupby(["cenario", "referencia"])["gp"].size()
        self.assertEqual(contagem.to_dict(), {
            **{("antes_da_classificacao", r): 90 for r in ("uniforme", "gp_anterior", "media_5", "pl_global")},
            **{("depois_do_grid", r): 90 for r in ("uniforme", "gp_anterior", "media_5", "pl_global", "grid")},
        })

    def test_uniforme_explica_a_medicao_da_v1_2(self) -> None:
        """O 0,1773 da v1.2 tinha todos os inscritos. A queda vem só das quatro corridas com piloto retirado."""
        por_gp = pd.read_csv(self.pasta / "resultados_por_gp.csv")
        uniforme = por_gp[por_gp["referencia"] == "uniforme"].pivot(index=["ano", "gp"], columns="cenario", values=["rps", "candidatos"])
        antes, depois = (uniforme["rps"][c] for c in ("antes_da_classificacao", "depois_do_grid"))
        self.assertAlmostEqual(antes.mean(), 0.177253, places=6)
        self.assertAlmostEqual(depois.mean(), 0.176949, places=6)
        mudou = uniforme["candidatos"]["antes_da_classificacao"] != uniforme["candidatos"]["depois_do_grid"]
        self.assertEqual(sorted(uniforme.index[mudou]), [(2021, "Abu Dhabi"), (2022, "Saudi Arabia"), (2023, "Singapore"), (2024, "Brazil")])
        self.assertAlmostEqual((depois - antes)[mudou].sum() / 90, (depois - antes).mean(), delta=5e-6)

    def test_execucao_identificada(self) -> None:
        manifesto = json.loads((self.pasta / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual((manifesto["status"], manifesto["config_sources"]), ("success", ["corte=grid_final"]))
        self.assertIn(manifesto["run_id"], (self.pasta / "relatorio.md").read_text(encoding="utf-8"))
        entradas = {e["arquivo"] for e in json.loads((self.pasta / "entradas.json").read_text(encoding="utf-8"))}
        self.assertTrue({"data/etapa_0/casos_etapa_0.csv", "src/etapa0/modelos.py"} <= entradas)
        self.assertFalse([e for e in entradas if "2025" in e or "2026" in e])

    def test_execucao_que_falha_registra_o_erro(self) -> None:
        with tempfile.TemporaryDirectory() as pasta:
            with self.assertRaisesRegex(ValueError, "ainda não publicado"):
                executar(Path(pasta), Corte.de_texto("minutos:60"))
            manifesto = json.loads(next(Path(pasta).rglob("manifest.json")).read_text(encoding="utf-8"))
        self.assertEqual((manifesto["status"], manifesto["error"]["type"]), ("failed", "ValueError"))

    def test_inspecao_traz_os_24_gps_de_2024(self) -> None:
        inspecao = (self.pasta / "inspecao_2024.md").read_text(encoding="utf-8")
        self.assertEqual(inspecao.count("\n## "), 24)


if __name__ == "__main__":
    unittest.main()
