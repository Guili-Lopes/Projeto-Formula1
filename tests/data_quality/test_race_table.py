"""Base por piloto e GP: casos, cortes e temporadas reservadas."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.f1_prediction.data.race_table import (
    ANTES, DEPOIS, Corte, ErroDeDados, carregar_resultados, exigir_anos_liberados, listar_provas, montar_base,
)
from src.f1_prediction.evaluation.backtest import avaliar


class BaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.resultados = carregar_resultados()
        cls.base = montar_base(cls.resultados)

    def linha(self, ano: int, gp: str, piloto: str, base=None) -> pd.Series:
        t = (base or self.base).tabela
        achadas = t[(t["ano"] == ano) & (t["gp"] == gp) & (t["piloto"] == piloto)]
        self.assertEqual(len(achadas), 1, f"{ano} {gp} {piloto}")
        return achadas.iloc[0]

    # -- cobertura e participantes ------------------------------------------

    def test_cobre_2019_a_2024(self) -> None:
        gps = self.base.tabela.groupby("ano")["gp"].nunique().to_dict()
        self.assertEqual(gps, {2019: 21, 2020: 17, 2021: 22, 2022: 22, 2023: 22, 2024: 24})
        self.assertEqual(len(self.base.tabela), 2559)

    def test_so_entra_na_tabela_quem_participou_do_gp(self) -> None:
        t = self.base.tabela[self.base.tabela["ano"] == 2024]
        self.assertNotIn("KUB", set(t[t["gp"] == "Bahrain"]["piloto"]))
        self.assertNotIn("SAR", set(t[t["gp"] == "Australia"]["piloto"]))  # cedeu o carro a Albon
        self.assertEqual(self.linha(2024, "Abu Dhabi", "DOO")["alvo"], "15")

    def test_retirados_saem_so_do_cenario_com_grid(self) -> None:
        retirados = [(2021, "Abu Dhabi", "MAZ"), (2022, "Saudi Arabia", "MSC"), (2023, "Singapore", "STR"), (2024, "Brazil", "ALB")]
        for ano, gp, piloto in retirados:
            linha = self.linha(ano, gp, piloto)
            self.assertFalse(linha["candidato_depois"], f"{ano} {gp} {piloto}")
            self.assertTrue(linha["candidato_antes"], f"{ano} {gp} {piloto}")
        fora = self.base.tabela[~self.base.tabela["candidato_depois"]]
        self.assertEqual(len(fora), 4)

    def test_vaga_de_albon_fica_vazia_no_grid(self) -> None:
        t = self.base.tabela
        grid = set(t[(t["ano"] == 2024) & (t["gp"] == "Brazil") & t["candidato_depois"]]["grid_publicado"].dropna())
        self.assertNotIn(7, grid)
        self.assertTrue({6, 8} <= grid)

    # -- resultados ---------------------------------------------------------

    def test_quantidade_de_cada_status(self) -> None:
        status = self.base.tabela["status_resultado"].value_counts().to_dict()
        self.assertEqual(status, {"TERMINOU": 2187, "DNF": 351, "DNS": 14, "DSQ": 7})

    def test_resultados_conferidos_na_pagina_oficial(self) -> None:
        esperado = {
            (2019, "Belgium", "NOR"): "11", (2019, "Belgium", "MAG"): "12",
            (2024, "Saudi Arabia", "ALB"): "11", (2024, "Saudi Arabia", "STR"): "S",
            (2024, "Australia", "RUS"): "17",
        }
        for (ano, gp, piloto), alvo in esperado.items():
            self.assertEqual(self.linha(ano, gp, piloto)["alvo"], alvo, f"{ano} {gp} {piloto}")

    def test_dnf_com_posicao_fica_fora_so_do_ritmo(self) -> None:
        russell = self.linha(2024, "Australia", "RUS")
        self.assertTrue(russell["dnf"] and russell["tem_posicao"])
        self.assertFalse(russell["entra_no_ritmo"])

    def test_abandono_sem_dnf_na_pagina_oficial_sai_so_do_ritmo(self) -> None:
        for ano, gp, piloto, alvo, status in [(2022, "France", "ZHO", "16", "+6 laps"), (2024, "Austria", "NOR", "20", "+7 laps")]:
            linha = self.linha(ano, gp, piloto)
            self.assertEqual((linha["alvo"], linha["status_csv"], linha["status_resultado"]), (alvo, status, "DNF"))
            self.assertTrue(linha["dnf"] and linha["candidato_depois"])
            self.assertFalse(linha["entra_no_ritmo"])
        # Lista fechada contra a Wikipedia: 55 com DNF na página oficial e estes dois.
        t = self.base.tabela
        self.assertEqual((t["dnf"] & t["tem_posicao"]).sum(), 57)

    def test_desclassificados_ficam_em_s(self) -> None:
        for ano, gp, piloto in [(2024, "Belgium", "RUS"), (2023, "United States", "HAM"), (2023, "United States", "LEC"), (2024, "Brazil", "HUL")]:
            linha = self.linha(ano, gp, piloto)
            self.assertEqual((linha["alvo"], linha["status_resultado"]), ("S", "DSQ"))
        # O CSV traz zero volta para Hulkenberg. A página oficial deixa o campo vazio.
        self.assertTrue(pd.isna(self.linha(2024, "Brazil", "HUL")["voltas"]))

    def test_dns_depois_do_corte_continua_candidato(self) -> None:
        leclerc = self.linha(2023, "Brazil", "LEC")
        self.assertEqual((leclerc["alvo"], leclerc["status_resultado"]), ("S", "DNS"))
        self.assertTrue(leclerc["candidato_depois"])

    # -- casos --------------------------------------------------------------

    def test_82_casos_com_tratamento_e_fonte(self) -> None:
        casos = self.base.conciliacao
        self.assertEqual(len(casos), 82)
        self.assertEqual(casos[~casos["conferido"]].values.tolist(), [])
        self.assertTrue((casos["tratamento"] != "").all())
        self.assertTrue(casos["fonte"].str.startswith("https://").all())

    def test_toda_correcao_muda_a_tabela(self) -> None:
        t = self.base.tabela[self.base.tabela["casos"] != ""]
        muda = (
            t["largada_boxes"] | ~t["candidato_depois"] | (t["grid_publicado"].astype(str) != t["grid_csv"])
            | (t["dnf"] & (t["status_csv"] != "DNF"))
        )
        # DNS com hora publicada: só muda a lista em um corte mais perto da largada.
        self.assertEqual(
            t.loc[~muda, ["ano", "gp", "piloto"]].values.tolist(),
            [[2020, "Belgium", "SAI"], [2022, "Saudi Arabia", "TSU"], [2023, "Qatar", "SAI"]],
        )
        tarde = montar_base(self.resultados, corte=Corte.de_texto("minutos:5"))
        self.assertFalse(self.linha(2020, "Belgium", "SAI", tarde)["candidato_depois"])

    def test_correcoes_iniciais_de_grid_guardam_o_original(self) -> None:
        for ano, gp, piloto, grid in [(2020, "Italy", "GAS", 10), (2021, "Emilia Romagna", "VER", 3), (2021, "Great Britain", "TSU", 16)]:
            linha = self.linha(ano, gp, piloto)
            self.assertEqual(linha["grid_publicado"], grid)
            self.assertNotEqual(linha["grid_csv"], str(grid))
            self.assertTrue(linha["fonte_do_caso"])

    def test_quem_larga_dos_boxes_fica_atras_de_todo_o_grid(self) -> None:
        t = self.base.tabela[self.base.tabela["candidato_depois"]]
        self.assertGreater(t["largada_boxes"].sum(), 0)
        self.assertTrue((t["grid_modelo"] == t["grid_publicado"])[~t["largada_boxes"]].all())
        for (ano, gp), prova in t.groupby(["ano", "gp"]):
            boxes = prova["largada_boxes"]
            if boxes.any():
                self.assertGreater(prova.loc[boxes, "grid_modelo"].min(), prova.loc[~boxes, "grid_modelo"].max(), f"{ano} {gp}")
        # Com a vaga de Albon vazia, Zhou larga em 19º entre 19 candidatos. Sainz, nos boxes, vem depois.
        self.assertEqual([self.linha(2024, "Brazil", p)["grid_modelo"] for p in ("ZHO", "SAI")], [19, 20])

    def test_boxes_contam_so_se_a_fia_decidiu_antes_do_grid_final(self) -> None:
        cortes = self.base.corridas.set_index(["ano", "gp"])["corte_depois_utc"]
        for gp, piloto in [("China", "ALB"), ("Azerbaijan", "RAI")]:
            linha = self.linha(2019, gp, piloto)
            self.assertEqual((linha["largada_boxes"], linha["grid_modelo"]), (True, 20))
            self.assertLess(pd.Timestamp(linha["publicado_em_utc"]), cortes[(2019, gp)])
            self.assertIn("https://www.fia.com/", linha["fonte_do_caso"])
        # Estes foram para os boxes depois do grid final e contam na posição do grid.
        for ano, gp, piloto, grid in [(2020, "Turkey", "RUS", 20), (2021, "Bahrain", "PER", 11), (2022, "Miami", "STR", 10)]:
            linha = self.linha(ano, gp, piloto)
            self.assertEqual((linha["largada_boxes"], linha["grid_modelo"]), (False, grid))

    # -- linhas ambíguas ----------------------------------------------------

    def alterar(self, **campos: str) -> pd.DataFrame:
        """Muda a linha de Sargeant no Bahrein 2024, último colocado, que não é um dos casos."""
        r = self.resultados.copy()
        r.loc[(r["ano"] == 2024) & (r["gp"] == "Bahrain") & (r["piloto"] == "SAR"), list(campos)] = list(campos.values())
        return r

    def test_linha_sem_posicao_e_sem_status_interrompe_a_carga(self) -> None:
        with self.assertRaisesRegex(ErroDeDados, "sem posição e sem status"):
            montar_base(self.alterar(posicao_csv="NC", status_csv=""))
        montar_base(self.alterar(posicao_csv="NC", status_csv="DNF"))  # com status, a linha é aceita

    def test_posicao_repetida_interrompe_a_carga(self) -> None:
        with self.assertRaisesRegex(ErroDeDados, "falha ou repetição"):
            montar_base(self.alterar(posicao_csv="1"))

    def test_candidato_sem_grid_interrompe_a_carga(self) -> None:
        with self.assertRaisesRegex(ErroDeDados, "sem grid"):
            montar_base(self.alterar(grid_csv=""))

    # -- corte --------------------------------------------------------------

    def test_corte_e_a_primeira_publicacao_do_grid_final(self) -> None:
        c = self.base.corridas
        self.assertEqual(c[c["corte_reconstruido"]][["ano", "gp"]].values.tolist(), [[2021, "Great Britain"]])
        self.assertTrue((c["corte_antes_utc"] < c["corte_depois_utc"]).all())
        self.assertTrue((c["corte_depois_utc"] < pd.to_datetime(c["largada_utc"], utc=True)).all())

    def test_revisao_do_grid_so_vale_se_sair_antes_do_corte(self) -> None:
        japao = lambda base: {p: self.linha(2022, "Japan", p, base) for p in ("GAS", "MAG", "STR", "LAT")}
        primeira = japao(self.base)
        self.assertEqual([primeira[p]["grid_publicado"] for p in primeira], [17, 18, 19, 20])
        self.assertFalse(primeira["GAS"]["largada_boxes"])

        revisada = japao(montar_base(self.resultados, corte=Corte.de_texto("minutos:10")))
        self.assertTrue(revisada["GAS"]["largada_boxes"])
        self.assertEqual([revisada[p]["grid_publicado"] for p in ("MAG", "STR", "LAT")], [17, 18, 19])

    def test_corte_antes_da_publicacao_nao_usa_o_grid(self) -> None:
        cedo = montar_base(self.resultados, corte=Corte.de_texto("minutos:60"))
        with self.assertRaisesRegex(ValueError, "ainda não publicado"):
            avaliar(cedo, DEPOIS, ["grid"])

    def test_corte_invalido(self) -> None:
        for texto in ("minutos", "minutos:dez", "grid_final:10", "provisorio"):
            with self.assertRaises(ValueError):
                Corte.de_texto(texto)

    def test_antes_da_classificacao_nao_ha_grid(self) -> None:
        self.assertTrue(all(p.entrada.grid is None for p in listar_provas(self.base.tabela, ANTES)))
        with self.assertRaisesRegex(ValueError, "não existe no cenário"):
            avaliar(self.base, ANTES, ["grid"])


class TemporadasReservadasTests(unittest.TestCase):
    def test_2025_e_2026_ficam_bloqueados(self) -> None:
        # Falha de propósito quando uma temporada for liberada no registro: aí o teste muda junto.
        for ano in (2025, 2026):
            with self.assertRaises(PermissionError):
                carregar_resultados(anos=[2024, ano])

    def test_so_uma_linha_completa_libera_a_temporada(self) -> None:
        with tempfile.TemporaryDirectory() as pasta:
            registro = Path(pasta) / "registro.md"
            cabecalho = "| Ano | Data | Pessoa | Motivo | Commit |\n| --- | --- | --- | --- | --- |\n"
            registro.write_text(cabecalho + "| 2025 | 2027-05-01 | Fulano | Avaliação retrospectiva |  |\n", encoding="utf-8")
            with self.assertRaises(PermissionError):
                exigir_anos_liberados([2025], registro)
            registro.write_text(cabecalho + "| 2025 | 2027-05-01 | Fulano | Avaliação retrospectiva | abc1234 |\n", encoding="utf-8")
            exigir_anos_liberados([2025], registro)
            with self.assertRaises(PermissionError):
                exigir_anos_liberados([2026], registro)


if __name__ == "__main__":
    unittest.main()
