"""Montagem da tabela única: correções, cortes e linhas que precisam interromper a montagem."""

from __future__ import annotations

import sys

import pandas as pd
import pytest

from src.f1_prediction.data import build_race_table
from src.f1_prediction.data.build_race_table import Corte, carregar_casos, carregar_resultados, gravar, montar_tabela
from src.f1_prediction.data.race_table import PASTA_TABELA, ErroDeDados

CHAVE = ["ano", "gp", "piloto"]


@pytest.fixture(scope="module")
def resultados() -> pd.DataFrame:
    return carregar_resultados()


@pytest.fixture(scope="module")
def casos() -> pd.DataFrame:
    return carregar_casos()


def do_ano(tabela: pd.DataFrame, ano: int) -> pd.DataFrame:
    return tabela[tabela["ano"] == ano].copy()


def linha(tabela: pd.DataFrame, ano: int, gp: str, piloto: str) -> pd.Series:
    return tabela.set_index(CHAVE).loc[(ano, gp, piloto)]


# -- correções --------------------------------------------------------------

def test_a_tabela_reflete_cada_correcao(resultados, casos):
    tabela = montar_tabela(resultados, casos).set_index(CHAVE)
    esperado = {
        "BOXES_NO_GRID": lambda l, c: l["largada_boxes"],
        "GRID_DIVERGENTE": lambda l, c: str(l["grid"]) == c["grid_oficial"] != c["grid_csv"],
        "RETIRADO_ANTES": lambda l, c: not l["elegivel"] and l["status"] == "DNS",
        "GRID_REVISADO_APOS_CORTE": lambda l, c: str(l["grid"]) == c["grid_no_corte"] and not l["largada_boxes"],
        "DNS": lambda l, c: l["elegivel"] and l["status"] == "DNS" and pd.isna(l["posicao"]),
        "EQUIPE_DIVERGENTE": lambda l, c: l["equipe"] == c["equipe_oficial"],
        "ABANDONO_SEM_DNF": lambda l, c: l["status"] == "DNF" and str(l["posicao"]) == c["posicao_csv"],
    }
    assert set(esperado) == set(casos["caso"])
    erradas = [tuple(c[k] for k in CHAVE) for c in casos.to_dict("records") if not esperado[c["caso"]](tabela.loc[tuple(c[k] for k in CHAVE)], c)]
    assert erradas == []


def test_so_as_linhas_corrigidas_mudam(resultados, casos):
    """Sem as correções, a tabela difere só nas linhas corrigidas. Três só pesam em um corte mais perto da largada."""
    indispensaveis = casos["grid_csv"] == ""  # sem estas duas, a montagem para: Tsunoda em 2021 e Stroll em 2025
    crua, final = montar_tabela(resultados, casos[indispensaveis]), montar_tabela(resultados, casos)
    mudou = crua.compare(final).index
    com_efeito = casos[~indispensaveis & (casos["caso"] != "DNS")]
    assert set(final.loc[mudou, CHAVE].itertuples(index=False, name=None)) == set(com_efeito[CHAVE].itertuples(index=False, name=None))

    tarde = montar_tabela(do_ano(resultados, 2020), casos, Corte.de_texto("minutos:5"))
    assert linha(final, 2020, "Belgium", "SAI")["elegivel"] and not linha(tarde, 2020, "Belgium", "SAI")["elegivel"]


# -- linhas que interrompem a montagem --------------------------------------

@pytest.mark.parametrize("campos, mensagem", [
    ({"posicao_csv": "NC", "status_csv": ""}, "sem posição e sem status"),
    ({"posicao_csv": "1"}, "falha ou repetição"),
    ({"status_csv": "DNS"}, "Posição numérica com DNS"),
    ({"grid_csv": ""}, "sem grid"),
    ({"piloto": "VER"}, "piloto repetido"),
    ({"piloto": "KUB"}, "Classificação: piloto sem linha na corrida"),
])
def test_linha_ambigua_interrompe_a_montagem(resultados, casos, campos, mensagem):
    """Muda a linha de Sargeant no Bahrein 2024, último colocado, que não é uma das correções."""
    r = do_ano(resultados, 2024)
    r.loc[(r["gp"] == "Bahrain") & (r["piloto"] == "SAR"), list(campos)] = list(campos.values())
    with pytest.raises(ErroDeDados, match=mensagem):
        montar_tabela(r, casos)


def test_abandono_sem_posicao_e_aceito(resultados, casos):
    r = do_ano(resultados, 2024)
    r.loc[(r["gp"] == "Bahrain") & (r["piloto"] == "SAR"), ["posicao_csv", "status_csv"]] = ["NC", "DNF"]
    assert linha(montar_tabela(r, casos), 2024, "Bahrain", "SAR")["status"] == "DNF"


@pytest.mark.parametrize("campos, mensagem", [
    ({"grid_csv": "3"}, "grid_csv mudou no CSV histórico"),
    ({"piloto": "KUB"}, "Correção sem linha no CSV"),
    ({"caso": "OUTRO"}, "Caso sem tratamento"),
])
def test_correcao_que_nao_serve_interrompe_a_montagem(resultados, casos, campos, mensagem):
    """Muda a correção de Albon, retirado no Brasil 2024."""
    c = casos.copy()
    c.loc[(c["ano"] == 2024) & (c["gp"] == "Brazil") & (c["piloto"] == "ALB"), list(campos)] = list(campos.values())
    with pytest.raises(ErroDeDados, match=mensagem):
        montar_tabela(do_ano(resultados, 2024), c)


def test_gp_a_mais_ou_a_menos_interrompe_a_montagem(resultados, casos):
    r = do_ano(resultados, 2024)
    for errado in (r[r["gp"] != "Monaco"], r.replace({"gp": {"Monaco": "Madrid"}})):
        with pytest.raises(ErroDeDados, match="não são os mesmos"):
            montar_tabela(errado, casos)


def test_2026_e_recusado_antes_de_abrir_qualquer_arquivo(tmp_path):
    # Falha de propósito quando 2026 for liberado no registro: aí o teste muda junto.
    with pytest.raises(PermissionError, match="2026"):
        carregar_resultados([2026], tmp_path)


# -- corte ------------------------------------------------------------------

def test_revisao_do_grid_so_vale_se_sair_antes_do_corte(resultados, casos):
    r, pilotos = do_ano(resultados, 2022), ("GAS", "MAG", "STR", "LAT")
    japao = lambda corte: [tuple(linha(montada, 2022, "Japan", p)[["grid", "largada_boxes"]]) for montada in [montar_tabela(r, casos, corte)] for p in pilotos]
    assert japao(Corte()) == [(17, False), (18, False), (19, False), (20, False)]
    assert japao(Corte.de_texto("minutos:10")) == [(20, True), (17, False), (18, False), (19, False)]


def test_corte_antes_da_publicacao_e_recusado(resultados, casos):
    with pytest.raises(ErroDeDados, match="ainda não publicado"):
        montar_tabela(do_ano(resultados, 2024), casos, Corte.de_texto("minutos:60"))


@pytest.mark.parametrize("texto", ["minutos", "minutos:dez", "grid_final:10", "provisorio"])
def test_corte_invalido(texto):
    with pytest.raises(ValueError, match="Corte inválido"):
        Corte.de_texto(texto)


def test_refazer_so_regrava_a_tabela_que_mudou(tmp_path):
    """No Windows, o Git troca o fim de linha. Isso não pode contar como mudança."""
    tabela = pd.DataFrame({"ano": [2024, 2024], "circuito": ["Monza", "São Paulo"], "pontos": [25.0, 18.0]})
    (arquivo,) = gravar(tabela, tmp_path)
    certo = arquivo.read_bytes()
    do_git = certo.replace(b"\n", b"\r\n")
    for antes, depois in [
        (do_git, do_git),  # nada mudou
        (do_git.replace(b"18.0", b"15.0"), certo),  # valor trocado à mão
        (certo.decode("utf-8-sig").encode("cp1252"), certo),  # salvo com outra codificação
    ]:
        arquivo.write_bytes(antes)
        gravar(tabela, tmp_path)
        assert arquivo.read_bytes() == depois


def test_outro_corte_nunca_substitui_a_tabela_oficial(monkeypatch, capsys):
    monkeypatch.setattr(build_race_table, "montar_tabela", lambda **_: pytest.fail("não devia montar"))
    monkeypatch.setattr(sys, "argv", ["build_race_table", "--corte", "minutos:30", "--saida", str(PASTA_TABELA)])
    with pytest.raises(SystemExit):
        build_race_table.main()
    assert "--saida" in capsys.readouterr().err
