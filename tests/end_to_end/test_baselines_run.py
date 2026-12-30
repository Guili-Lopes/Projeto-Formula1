"""Execução completa das previsões simples."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.f1_prediction.data.race_table import RAIZ
from src.f1_prediction.pipelines.baselines import executar


class ExecucaoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporaria = tempfile.TemporaryDirectory()
        cls.pasta = executar(Path(cls.temporaria.name))

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporaria.cleanup()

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
        self.assertEqual((manifesto["status"], manifesto["config_sources"]), ("success", ["data/processed/race_table.csv"]))
        self.assertIn(manifesto["run_id"], (self.pasta / "relatorio.md").read_text(encoding="utf-8"))
        entradas = {e["arquivo"] for e in json.loads((self.pasta / "entradas.json").read_text(encoding="utf-8"))}
        self.assertEqual([e for e in entradas if e.startswith("data/")], ["data/processed/race_table.csv"])
        self.assertIn("src/f1_prediction/models/plackett_luce.py", entradas)

    def test_so_a_pasta_data_conhece_as_fontes(self) -> None:
        """Modelos, avaliação e execução leem a tabela pronta. Montar ou abrir as fontes é papel de src/f1_prediction/data."""
        for pasta in ("models", "evaluation", "pipelines"):
            for arquivo in (RAIZ / "src" / "f1_prediction" / pasta).glob("*.py"):
                codigo = arquivo.read_text(encoding="utf-8")
                for proibido in ("build_race_table", "openf1", "formula1-datasets", "corrections.csv", "read_csv"):
                    self.assertNotIn(proibido, codigo, arquivo.name)

    def test_execucao_que_falha_registra_o_erro(self) -> None:
        with tempfile.TemporaryDirectory() as pasta:
            with self.assertRaises(FileNotFoundError):
                executar(Path(pasta), pasta_da_tabela=Path(pasta))
            manifesto = json.loads(next(Path(pasta).rglob("manifest.json")).read_text(encoding="utf-8"))
        self.assertEqual((manifesto["status"], manifesto["error"]["type"]), ("failed", "FileNotFoundError"))

    def test_inspecao_traz_os_24_gps_de_2024(self) -> None:
        inspecao = (self.pasta / "inspecao_2024.md").read_text(encoding="utf-8")
        self.assertEqual(inspecao.count("\n## "), 24)


if __name__ == "__main__":
    unittest.main()
