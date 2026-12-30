"""Tabela única gravada em data/processed: conteúdo, conferência com outras fontes e temporadas reservadas."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.f1_prediction.data.build_race_table import PASTA_REFERENCIA, carregar_casos, carregar_corridas, gravar, montar_tabela
from src.f1_prediction.data.openf1 import PASTA_OPENF1
from src.f1_prediction.data.race_table import (
    ANOS, ANTES, COLUNAS, DEPOIS, PASTA_TABELA, arquivo_da_tabela, carregar_tabela, exigir_anos_liberados, listar_provas,
)
from src.f1_prediction.data.teams import nome_da_equipe
from src.f1_prediction.evaluation.backtest import avaliar

CHAVE = ["ano", "gp", "piloto"]


def abrir(ano: int) -> pd.DataFrame:
    """Abre o arquivo sem passar pela trava. Serve só para conferir dados: nada aqui prevê ou mede 2025."""
    return pd.read_csv(arquivo_da_tabela(ano), dtype=COLUNAS, encoding="utf-8-sig")


@pytest.fixture(scope="module")
def tabela() -> pd.DataFrame:
    return pd.concat([abrir(2024), abrir(2025)], ignore_index=True)


@pytest.fixture(scope="module")
def desenvolvimento() -> pd.DataFrame:
    return carregar_tabela()


def linha(tabela: pd.DataFrame, ano: int, gp: str, piloto: str) -> pd.Series:
    achadas = tabela[(tabela["ano"] == ano) & (tabela["gp"] == gp) & (tabela["piloto"] == piloto)]
    assert len(achadas) == 1, (ano, gp, piloto)
    return achadas.iloc[0]


def chaves(tabela: pd.DataFrame) -> list[tuple]:
    return list(tabela[CHAVE].itertuples(index=False, name=None))


# -- arquivos ---------------------------------------------------------------

def test_arquivos_gravados_sao_os_que_o_comando_gera(tmp_path):
    gerados = gravar(montar_tabela(), tmp_path)
    assert sorted(p.name for p in PASTA_TABELA.iterdir()) == sorted(p.name for p in gerados) == ["race_table.csv", "race_table_2025.csv"]
    for arquivo in gerados:
        # Como texto, a comparação ignora o fim de linha, que muda entre Windows e Linux.
        gravado = (PASTA_TABELA / arquivo.name).read_text(encoding="utf-8-sig")
        assert gravado == arquivo.read_text(encoding="utf-8-sig"), f"{arquivo.name}: rode build_race_table de novo"


def test_2025_fica_so_no_arquivo_separado():
    assert set(abrir(2024)["ano"]) == set(ANOS)
    assert set(abrir(2025)["ano"]) == {2025}
    assert list(abrir(2025).columns) == list(abrir(2024).columns) == list(COLUNAS)


# -- cobertura e participantes ----------------------------------------------

def test_cobertura(tabela):
    assert tabela.groupby("ano")["gp"].nunique().to_dict() == {2019: 21, 2020: 17, 2021: 22, 2022: 22, 2023: 22, 2024: 24, 2025: 24}
    assert (tabela["ano"] < 2025).sum() == 2559 and (tabela["ano"] == 2025).sum() == 480
    assert tabela["circuito"].nunique() == 32


def test_so_entra_na_tabela_quem_participou_do_gp(tabela):
    pilotos = lambda gp: set(tabela[(tabela["ano"] == 2024) & (tabela["gp"] == gp)]["piloto"])
    assert "KUB" not in pilotos("Bahrain")
    assert "SAR" not in pilotos("Australia")  # cedeu o carro a Albon
    assert linha(tabela, 2024, "Abu Dhabi", "DOO")["posicao"] == 15


def test_dez_equipes_com_dois_carros(tabela):
    carros = tabela.groupby(["ano", "gp", "equipe"]).size()
    assert carros[carros != 2].to_dict() == {(2024, "Australia", "Williams"): 1}  # Sargeant ficou sem carro
    assert (tabela.groupby(["ano", "gp"])["equipe"].nunique() == 10).all()
    assert tabela.groupby("equipe_2025")["ano"].nunique().eq(7).all() and tabela["equipe_2025"].nunique() == 10


def test_equipe_e_a_da_pagina_oficial_da_classificacao(tabela):
    oficial = pd.read_csv(PASTA_REFERENCIA / "qualifying_results.csv", encoding="utf-8-sig")
    juntas = tabela.merge(oficial, on=CHAVE, suffixes=("", "_oficial"), validate="one_to_one")
    assert len(juntas) == len(oficial) == 3033
    assert chaves(juntas[juntas["equipe"] != juntas["equipe_oficial"].map(nome_da_equipe)]) == []


# -- grid e elegibilidade ---------------------------------------------------

def test_retirados_antes_do_corte_saem_so_do_cenario_com_grid(tabela, desenvolvimento):
    retirados = [(2021, "Abu Dhabi", "MAZ"), (2022, "Saudi Arabia", "MSC"), (2023, "Singapore", "STR"), (2024, "Brazil", "ALB"), (2025, "Spain", "STR")]
    fora = tabela[~tabela["elegivel"]]
    assert chaves(fora) == retirados
    assert (fora["status"] == "DNS").all() and fora[["grid", "posicao"]].isna().all().all()
    for cenario, presente in ((ANTES, True), (DEPOIS, False)):
        pilotos = {(p.entrada.ano, p.entrada.gp): p.entrada.pilotos for p in listar_provas(desenvolvimento, cenario)}
        assert [piloto in pilotos[ano, gp] for ano, gp, piloto in retirados[:4]] == [presente] * 4


def test_antes_da_classificacao_a_entrada_nao_tem_grid(desenvolvimento):
    assert all(p.entrada.grid is None for p in listar_provas(desenvolvimento, ANTES))
    with pytest.raises(ValueError, match="não existe no cenário"):
        avaliar(desenvolvimento, ANTES, ["grid"])


def test_grid_nao_repete_e_so_fica_vaga_a_de_albon(tabela):
    no_grid = tabela[tabela["elegivel"] & ~tabela["largada_boxes"]]
    vagas = {}
    for prova, grid in no_grid.groupby(["ano", "gp"])["grid"]:
        assert not grid.duplicated().any(), prova
        if faltam := set(range(1, grid.max() + 1)) - set(grid):
            vagas[prova] = faltam
    assert vagas == {(2024, "Brazil"): {7}}


def test_quem_larga_dos_boxes_fica_atras_de_todo_o_grid(tabela):
    assert tabela["largada_boxes"].sum() == 83
    for prova, t in tabela[tabela["elegivel"]].groupby(["ano", "gp"]):
        no_grid, boxes = t.loc[~t["largada_boxes"], "grid"], t.loc[t["largada_boxes"], "grid"]
        assert set(boxes) <= {max(len(t), no_grid.max() + 1)}, prova  # empatados na última posição
    # Com a vaga de Albon vazia, Zhou larga em 19º entre 19 candidatos. Sainz, nos boxes, vem depois.
    assert [linha(tabela, 2024, "Brazil", p)["grid"] for p in ("ZHO", "SAI")] == [19, 20]


def test_boxes_contam_so_se_a_fia_decidiu_antes_do_grid_final(tabela):
    casos, corridas = carregar_casos().set_index(CHAVE), carregar_corridas().set_index(["ano", "gp"])
    for gp, piloto in [("China", "ALB"), ("Azerbaijan", "RAI")]:
        caso = casos.loc[(2019, gp, piloto)]
        assert pd.Timestamp(caso["publicado_em_utc"]) < pd.Timestamp(corridas.loc[(2019, gp), "grid_final_publicado_utc"])
        assert caso["fonte_da_decisao"].startswith("https://www.fia.com/")
        assert tuple(linha(tabela, 2019, gp, piloto)[["largada_boxes", "grid"]]) == (True, 20)
    # Estes foram para os boxes depois do grid final e contam na posição do grid.
    for ano, gp, piloto, grid in [(2020, "Turkey", "RUS", 20), (2021, "Bahrain", "PER", 11), (2022, "Miami", "STR", 10), (2025, "Australia", "LAW", 18)]:
        assert tuple(linha(tabela, ano, gp, piloto)[["largada_boxes", "grid"]]) == (False, grid)


# -- resultado da corrida ---------------------------------------------------

def test_quantidade_de_cada_status(tabela):
    status = tabela.groupby(tabela["ano"] == 2025)["status"].value_counts()
    assert status[False].to_dict() == {"TERMINOU": 2187, "DNF": 351, "DNS": 14, "DSQ": 7}
    assert status[True].to_dict() == {"TERMINOU": 419, "DNF": 51, "DSQ": 6, "DNS": 4}


def test_resultados_conferidos_na_pagina_oficial(tabela):
    for ano, gp, piloto, posicao in [
        (2019, "Belgium", "NOR", 11), (2019, "Belgium", "MAG", 12), (2024, "Saudi Arabia", "ALB", 11), (2024, "Australia", "RUS", 17),
    ]:
        assert linha(tabela, ano, gp, piloto)["posicao"] == posicao
    assert pd.isna(linha(tabela, 2024, "Saudi Arabia", "STR")["posicao"])


def test_abandono_com_posicao_conta_no_resultado_e_nao_no_ritmo(tabela, desenvolvimento):
    # Lista fechada contra a Wikipedia: 55 com DNF na página oficial, mais Zhou e Norris, em que ela só mostra voltas a menos.
    com_posicao = desenvolvimento[(desenvolvimento["status"] == "DNF") & desenvolvimento["posicao"].notna()]
    assert len(com_posicao) == 57
    provas = {(p.entrada.ano, p.entrada.gp): p for p in listar_provas(desenvolvimento, DEPOIS)}
    for ano, gp, piloto, posicao in [(2024, "Australia", "RUS", 17), (2022, "France", "ZHO", 16), (2024, "Austria", "NOR", 20)]:
        assert tuple(linha(tabela, ano, gp, piloto)[["posicao", "status"]]) == (posicao, "DNF")
        prova = provas[ano, gp]
        i = prova.entrada.pilotos.index(piloto)
        assert (prova.resultado.posicao[i], prova.resultado.ritmo[i]) == (posicao, False)


def test_desclassificados_ficam_sem_posicao(tabela):
    for ano, gp, piloto in [(2024, "Belgium", "RUS"), (2023, "United States", "HAM"), (2023, "United States", "LEC"), (2024, "Brazil", "HUL")]:
        l = linha(tabela, ano, gp, piloto)
        assert pd.isna(l["posicao"]) and l["status"] == "DSQ" and l["pontos"] == 0


def test_dns_depois_do_corte_continua_candidato(tabela):
    leclerc = linha(tabela, 2023, "Brazil", "LEC")
    assert leclerc["status"] == "DNS" and leclerc["elegivel"] and pd.isna(leclerc["posicao"])


@pytest.mark.parametrize("ano, piloto, pontos_do_piloto, equipe, pontos_da_equipe, soma", [
    (2019, "HAM", 413, "Mercedes", 739, 2140), (2020, "HAM", 347, "Mercedes", 573, 1734), (2021, "VER", 395.5, "Mercedes", 613.5, 2207.5),
    (2022, "VER", 454, "Red Bull", 759, 2350), (2023, "VER", 575, "Red Bull", 860, 2458), (2024, "VER", 437, "McLaren", 666, 2659),
    (2025, "NOR", 423, "McLaren", 833, 2640),
])
def test_corrida_mais_sprint_da_os_pontos_do_campeonato(tabela, ano, piloto, pontos_do_piloto, equipe, pontos_da_equipe, soma):
    """Os totais oficiais de todos os pilotos e equipes foram conferidos uma vez; aqui ficam os campeões e a soma."""
    t = tabela[tabela["ano"] == ano]
    pontos = t["pontos"] + t["pontos_sprint"].fillna(0)
    por_piloto, por_equipe = pontos.groupby(t["piloto"]).sum(), pontos.groupby(t["equipe"]).sum()
    assert (por_piloto.idxmax(), por_piloto.max(), por_equipe.idxmax(), por_equipe.max()) == (piloto, pontos_do_piloto, equipe, pontos_da_equipe)
    assert pontos.sum() == soma


# -- classificação e Sprint -------------------------------------------------

def da_openf1(ano: int, sessao: str) -> dict[tuple, dict]:
    """Resultado de cada piloto nas sessões de um tipo, por ano, GP e sigla."""
    pasta = PASTA_OPENF1 / str(ano)
    sessoes = pd.read_csv(pasta / "sessions.csv").query("not is_cancelled").sort_values("date_start")
    gps = list(carregar_corridas().query("ano == @ano")["gp"])
    gp_do_evento = dict(zip(sessoes.query("session_name == 'Race'")["meeting_key"], gps, strict=True))
    pilotos = pd.read_csv(pasta / "drivers.csv")[["session_key", "driver_number", "name_acronym"]]
    alvo = sessoes.query("session_name == @sessao")["session_key"]
    linhas = pd.read_csv(pasta / "session_result.csv").merge(pilotos, on=["session_key", "driver_number"])
    return {(ano, gp_do_evento[l["meeting_key"]], l["name_acronym"]): l for l in linhas[linhas["session_key"].isin(alvo)].to_dict("records")}


@pytest.mark.parametrize("ano", [2023, 2024, 2025])
def test_tempos_da_classificacao_batem_com_a_openf1(tabela, ano):
    openf1, conferidos = da_openf1(ano, "Qualifying"), 0
    for l in tabela[tabela["ano"] == ano].to_dict("records"):
        if (chave := (ano, l["gp"], l["piloto"])) in openf1:
            tempos = json.loads(openf1[chave]["duration"])
            assert [None if pd.isna(l[q]) else l[q] for q in ("q1", "q2", "q3")] == tempos, chave
            conferidos += 1
    assert conferidos == len(openf1) >= 438


@pytest.mark.parametrize("ano", [2023, 2024, 2025])
def test_sprint_bate_com_a_openf1(tabela, ano):
    openf1 = {k: l["position"] for k, l in da_openf1(ano, "Sprint").items() if pd.notna(l["position"])}
    nossa = {k: p for k, p in zip(chaves(tabela), tabela["posicao_sprint"]) if k[0] == ano and pd.notna(p)}
    diferentes = {k: (nossa.get(k), openf1.get(k)) for k in nossa.keys() | openf1.keys() if nossa.get(k) != openf1.get(k)}
    # São Paulo 2025: a OpenF1 não tem a punição de Lawson.
    assert {k[:2] for k in diferentes} == ({(2025, "Brazil")} if ano == 2025 else set()) and len(diferentes) == (4 if ano == 2025 else 0)


def test_sprints_por_temporada(tabela):
    com_sprint = tabela[tabela["pontos_sprint"].notna()]
    assert com_sprint.groupby("ano")["gp"].nunique().to_dict() == {2021: 3, 2022: 3, 2023: 6, 2024: 6, 2025: 6}
    provas = tabela.merge(com_sprint[["ano", "gp"]].drop_duplicates())
    assert chaves(provas[provas["pontos_sprint"].isna()]) == [(2023, "Azerbaijan", "SAR")]  # bateu e não correu a Sprint
    # O CSV da Sprint repete o número de Albon na linha de Tsunoda; a ligação é pela sigla.
    assert [linha(tabela, 2022, "Austria", p)["posicao_sprint"] for p in ("ALB", "TSU")] == [16, 17]


# -- temporadas reservadas --------------------------------------------------

@pytest.mark.parametrize("ano", [2025, 2026])
def test_temporada_reservada_nao_abre_nem_vira_prova(tabela, ano):
    # Falha de propósito quando uma temporada for liberada no registro: aí o teste muda junto.
    with pytest.raises(PermissionError, match=str(ano)):
        carregar_tabela([2024, ano])
    with pytest.raises(PermissionError, match=str(ano)):
        listar_provas(tabela[tabela["ano"] == 2024].assign(ano=ano), DEPOIS)


def test_so_uma_linha_completa_libera_a_temporada(tmp_path):
    registro = tmp_path / "registro.md"
    cabecalho = "| Ano | Data | Pessoa | Motivo | Commit |\n| --- | --- | --- | --- | --- |\n"
    registro.write_text(cabecalho + "| 2025 | 2027-05-01 | Fulano | Avaliação retrospectiva |  |\n", encoding="utf-8")
    with pytest.raises(PermissionError):
        exigir_anos_liberados([2025], registro)
    registro.write_text(cabecalho + "| 2025 | 2027-05-01 | Fulano | Avaliação retrospectiva | abc1234 |\n", encoding="utf-8")
    exigir_anos_liberados([2025], registro)
    with pytest.raises(PermissionError):
        exigir_anos_liberados([2026], registro)
