"""
src/f1_prediction/data/build_race_table.py
==========================================
Responsabilidade única: montar a tabela única por piloto e GP, de 2019 a 2025.

Uso:
    python -m src.f1_prediction.data.build_race_table

Junta os resultados da Formula1 Datasets com a classificação, os horários e as
correções de ``data/reference`` e grava em ``data/processed``:

    race_table.csv       2019 a 2024, a tabela que os modelos leem
    race_table_2025.csv  temporada reservada, com as mesmas colunas

Os arquivos de origem não são alterados. Montar 2025 não libera o uso dele: quem
lê passa pela trava de ``race_table.carregar_tabela``.

Para estudar outro corte, a tabela vai para outra pasta:
    python -m src.f1_prediction.data.build_race_table --corte minutos:30 --saida artifacts/corte_30
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.f1_prediction.data.drivers import DRIVER_ABBREV
from src.f1_prediction.data.race_table import (
    ANOS, COLUNAS, PASTA_TABELA, RAIZ, ErroDeDados, arquivo_da_tabela, exigir_anos_liberados,
)
from src.f1_prediction.data.teams import NOME_EM_2025, nome_da_equipe

PASTA_DADOS = RAIZ / "data" / "formula1-datasets"
PASTA_REFERENCIA = RAIZ / "data" / "reference"

ANOS_MONTADOS = (*ANOS, 2025)

GRAFIA_DO_GP = {"Emilia-Romagna": "Emilia Romagna"}  # só 2025 vem com hífen
COLUNAS_DE_STATUS = ("Time/Retired", "Total Time/Gap/Retirement")

# O arquivo com o resultado da Sprint muda de nome. Em 2021, a própria Sprint se chamava "Sprint Qualifying".
ARQUIVO_DA_SPRINT = {
    2021: "sprintqualifyingresults.csv", 2022: "sprintraceresults.csv",
    2023: "sprintresults.csv", 2024: "sprintresults.csv", 2025: "sprintresults.csv",
}


# ---------------------------------------------------------------------------
# LEITURA
# ---------------------------------------------------------------------------

def _ler_csv(caminho: Path) -> pd.DataFrame:
    tabela = pd.read_csv(caminho, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    tabela.columns = [c.strip() for c in tabela.columns]
    return tabela.apply(lambda coluna: coluna.str.strip())


def _ler_da_fonte(pasta: Path, ano: int, final: str) -> pd.DataFrame:
    """Abre o arquivo da temporada que termina em ``final``. As maiúsculas mudam de ano para ano."""
    achados = [p for p in (pasta / f"Season{ano}").glob("*") if p.name.lower().endswith(f"season_{final}")]
    if len(achados) != 1:
        raise ErroDeDados(f"{ano}: esperava um arquivo {final} e achei {len(achados)}")
    bruto = _ler_csv(achados[0])
    bruto["gp"] = bruto["Track"].replace(GRAFIA_DO_GP)
    bruto["piloto"] = bruto["Driver"].map(DRIVER_ABBREV)
    if bruto["piloto"].isna().any():
        raise ErroDeDados(f"Pilotos sem sigla: {sorted(bruto.loc[bruto['piloto'].isna(), 'Driver'].unique())}")
    return bruto


def carregar_resultados(anos: Iterable[int] = ANOS_MONTADOS, pasta: Path = PASTA_DADOS) -> pd.DataFrame:
    """Lê os resultados das corridas sem corrigir nada."""
    anos = tuple(anos)
    exigir_anos_liberados(ano for ano in anos if ano not in ANOS_MONTADOS)
    partes = []
    for ano in anos:
        bruto = _ler_da_fonte(pasta, ano, "raceresults.csv")
        status = next(c for c in COLUNAS_DE_STATUS if c in bruto.columns)
        partes.append(pd.DataFrame({
            "ano": ano, "gp": bruto["gp"], "numero": bruto["No"], "piloto": bruto["piloto"],
            "equipe": bruto["Team"].map(nome_da_equipe), "posicao_csv": bruto["Position"],
            "grid_csv": bruto["Starting Grid"], "status_csv": bruto[status], "pontos": bruto["Points"].astype(float),
        }))
    return pd.concat(partes, ignore_index=True)


def carregar_sprints(anos: Iterable[int], pasta: Path = PASTA_DADOS) -> list[dict]:
    """Posição e pontos na Sprint. A ligação é pela sigla: há número de carro errado na Áustria de 2022."""
    return [
        {"ano": ano, "gp": l["gp"], "piloto": l["piloto"],
         "posicao_sprint": _inteiro(l["Position"]), "pontos_sprint": float(l["Points"])}
        for ano in anos if ano in ARQUIVO_DA_SPRINT
        for l in _ler_da_fonte(pasta, ano, ARQUIVO_DA_SPRINT[ano]).to_dict("records")
    ]


def carregar_classificacao(anos: Iterable[int], pasta: Path = PASTA_REFERENCIA) -> list[dict]:
    """Posição e tempos na classificação do site oficial. NC, DQ e RT ficam sem posição."""
    anos = set(anos)
    return [
        {"ano": int(l["ano"]), "gp": l["gp"], "piloto": l["piloto"], "posicao_classificacao": _inteiro(l["posicao"]),
         **{q: _segundos(l[q]) for q in ("q1", "q2", "q3")}}
        for l in _ler_csv(pasta / "qualifying_results.csv").to_dict("records") if int(l["ano"]) in anos
    ]


def carregar_casos(pasta: Path = PASTA_REFERENCIA) -> pd.DataFrame:
    """Lê as correções, cada uma com valor original, tratamento e fonte."""
    casos = _ler_csv(pasta / "corrections.csv")
    return casos.assign(ano=casos["ano"].astype(int), piloto=casos["piloto"].map(DRIVER_ABBREV))


def carregar_corridas(pasta: Path = PASTA_REFERENCIA) -> pd.DataFrame:
    """Lê o circuito e os horários em UTC de cada GP, em ordem cronológica."""
    return _ler_csv(pasta / "race_times.csv").astype({"ano": int, "rodada": int})


def _inteiro(texto: str) -> int | None:
    return int(texto) if texto.isdigit() else None


def _segundos(texto: str) -> float | None:
    """``1:22.043`` vira 82.043. Vazio, DNF e DNS ficam sem tempo."""
    if texto in ("", "DNF", "DNS"):
        return None
    minutos, segundos = re.fullmatch(r"(?:(\d+):)?(\d{2}\.\d{3})", texto).groups()
    return round(int(minutos or 0) * 60 + float(segundos), 3)


# ---------------------------------------------------------------------------
# CORTE
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Corte:
    """Instante em que a previsão depois do grid é congelada.

    ``grid_final``  primeira publicação do grid final da FIA (regra aprovada)
    ``minutos``     um número fixo de minutos antes da largada
    """

    regra: str = "grid_final"
    minutos: int = 60

    @classmethod
    def de_texto(cls, texto: str) -> "Corte":
        """Aceita ``grid_final`` ou ``minutos:90``."""
        regra, _, minutos = texto.partition(":")
        if regra not in ("grid_final", "minutos") or (regra == "minutos") != minutos.isdigit():
            raise ValueError(f"Corte inválido: {texto}")
        return cls(regra, int(minutos)) if minutos else cls(regra)

    def instante(self, corrida: dict) -> pd.Timestamp:
        """Corte do GP em UTC. Recusa um corte em que o grid final ainda não existia."""
        largada, publicado = corrida["largada_utc"], corrida["grid_final_publicado_utc"]
        # Sem hora publicada (Grã-Bretanha 2021), vale o prazo do regulamento: uma hora antes da volta de apresentação.
        grid = pd.Timestamp(publicado) if publicado else pd.Timestamp(largada) - pd.Timedelta(minutes=60)
        if self.regra == "grid_final":
            return grid
        corte = pd.Timestamp(largada) - pd.Timedelta(minutes=self.minutos)
        if publicado and grid > corte:
            raise ErroDeDados(f"{corrida['ano']} {corrida['gp']}: grid final ainda não publicado no corte escolhido")
        return corte


# ---------------------------------------------------------------------------
# MONTAGEM
# ---------------------------------------------------------------------------

def _por_piloto(linhas: Iterable[dict], origem: str) -> dict[tuple, dict]:
    """Indexa as linhas por ano, GP e sigla. Piloto repetido interrompe a montagem."""
    indice = {}
    for linha in linhas:
        chave = (linha["ano"], linha["gp"], linha["piloto"])
        if chave in indice:
            raise ErroDeDados(f"{origem}: piloto repetido no GP: {chave}")
        indice[chave] = dict(linha)
    return indice


def _aplicar_caso(caso: dict, linha: dict, corte: pd.Timestamp) -> None:
    """Aplica uma correção à linha. O que foi publicado depois do corte não conta."""
    for campo in ("numero", "posicao_csv", "grid_csv", "status_csv"):
        if caso[campo] != linha[campo]:
            raise ErroDeDados(f"{caso['ano']} {caso['gp']} {caso['piloto']}: {campo} mudou no CSV histórico")
    tipo = caso["caso"]
    hora = pd.Timestamp(caso["publicado_em_utc"]) if caso["publicado_em_utc"] else None
    conhecido = hora is not None and hora <= corte

    if tipo == "RETIRADO_ANTES":
        # Sem horário, vale a nota do grid oficial, que já registrava a retirada.
        linha["elegivel"] = not (hora is None or conhecido)
        linha["status"] = linha["status"] or "DNS"
    elif tipo == "DNS":
        linha["elegivel"] = not conhecido
    elif tipo == "BOXES_NO_GRID":
        linha["largada_boxes"] = True
    elif tipo == "GRID_REVISADO_APOS_CORTE":
        linha["grid"] = _inteiro(caso["grid_oficial"] if conhecido else caso["grid_no_corte"])
        linha["largada_boxes"] = linha["grid"] is None
    elif tipo == "GRID_DIVERGENTE":
        linha["grid"] = _inteiro(caso["grid_oficial"])
    elif tipo == "ABANDONO_SEM_DNF":
        linha["status"] = "DNF"  # a página oficial só mostra voltas a menos
    elif tipo == "EQUIPE_DIVERGENTE":
        linha["equipe"] = caso["equipe_oficial"]
    else:
        raise ErroDeDados(f"Caso sem tratamento: {tipo}")


def _status(posicao: str, status: str) -> str:
    if posicao.startswith(("DQ", "EX")):
        return "DSQ"
    if status in ("DNF", "DNS", "DSQ"):
        return status
    return "TERMINOU" if posicao.isdigit() else ""


def _grid_com_boxes_no_fim(tabela: pd.DataFrame) -> pd.Series:
    """Quem larga dos boxes fica atrás de todo o grid, mesmo com uma vaga vazia no meio (Brasil 2024)."""
    gp = [tabela["ano"], tabela["gp"]]
    no_grid = tabela["grid"].where(tabela["elegivel"] & ~tabela["largada_boxes"])
    ultima = np.maximum(tabela["elegivel"].groupby(gp).transform("sum"), no_grid.groupby(gp).transform("max") + 1)
    return tabela["grid"].mask(tabela["largada_boxes"], ultima).where(tabela["elegivel"])


def montar_tabela(
    resultados: pd.DataFrame | None = None, casos: pd.DataFrame | None = None, corte: Corte = Corte(),
) -> pd.DataFrame:
    """Junta as fontes, aplica as correções e devolve as colunas de ``race_table.COLUNAS``."""
    resultados = carregar_resultados() if resultados is None else resultados
    casos = carregar_casos() if casos is None else casos
    anos = set(resultados["ano"])  # as tabelas de referência cobrem todos os anos
    casos = casos[casos["ano"].isin(anos)]
    corridas = {(c["ano"], c["gp"]): c for c in carregar_corridas().to_dict("records") if c["ano"] in anos}
    if list(resultados[["ano", "gp"]].drop_duplicates().itertuples(index=False, name=None)) != list(corridas):
        raise ErroDeDados("Os GPs dos resultados e de race_times.csv não são os mesmos, na mesma ordem")

    # Retirado que o CSV nem lista, como Stroll na Espanha em 2025: a linha nasce da correção.
    ausentes = casos[casos["posicao_csv"] == ""].assign(equipe=lambda c: c["equipe_oficial"], pontos=0.0)
    linhas = _por_piloto(pd.concat([resultados, ausentes[resultados.columns]]).to_dict("records"), "Corrida")
    for (ano, gp, _), linha in linhas.items():
        linha.update(
            rodada=corridas[ano, gp]["rodada"], circuito=corridas[ano, gp]["circuito"],
            elegivel=True, grid=_inteiro(linha["grid_csv"]), largada_boxes=False, status=linha["status_csv"],
        )
    cortes = {gp: corte.instante(corrida) for gp, corrida in corridas.items()}
    for chave, caso in _por_piloto(casos.to_dict("records"), "Correções").items():
        if chave not in linhas:
            raise ErroDeDados(f"Correção sem linha no CSV: {chave}")
        _aplicar_caso(caso, linhas[chave], cortes[chave[:2]])
    for origem, extras in (("Classificação", carregar_classificacao(anos)), ("Sprint", carregar_sprints(anos))):
        for chave, extra in _por_piloto(extras, origem).items():
            if chave not in linhas:
                raise ErroDeDados(f"{origem}: piloto sem linha na corrida: {chave}")
            linhas[chave].update(extra)

    tabela = pd.DataFrame(list(linhas.values()))
    tabela["equipe_2025"] = tabela["equipe"].replace(NOME_EM_2025)
    tabela["posicao"] = tabela["posicao_csv"].map(_inteiro)
    tabela["status"] = [_status(p, s) for p, s in zip(tabela["posicao_csv"], tabela["status"])]
    tabela["grid"] = _grid_com_boxes_no_fim(tabela)
    tabela = tabela.reindex(columns=list(COLUNAS)).astype(COLUNAS)
    validar(tabela)
    return tabela.sort_values(["ano", "rodada", "piloto"], ignore_index=True)


def validar(tabela: pd.DataFrame) -> None:
    """Interrompe a montagem se alguma linha não for inequívoca."""
    problemas = {
        "Linha sem posição e sem status": tabela["status"] == "",
        "Posição numérica com DNS ou DSQ": tabela["posicao"].notna() & tabela["status"].isin(["DNS", "DSQ"]),
        "Candidato sem grid no corte": tabela["elegivel"] & tabela["grid"].isna(),
    }
    for problema, linhas in problemas.items():
        if linhas.any():
            raise ErroDeDados(f"{problema}: {tabela.loc[linhas, ['ano', 'gp', 'piloto']].values.tolist()}")
    for coluna in ("posicao", "posicao_classificacao", "posicao_sprint"):
        for (ano, gp), valores in tabela.dropna(subset=[coluna]).groupby(["ano", "gp"], sort=False)[coluna]:
            if sorted(valores) != list(range(1, len(valores) + 1)):
                raise ErroDeDados(f"{ano} {gp}: {coluna} com falha ou repetição: {sorted(valores)}")


# ---------------------------------------------------------------------------
# GRAVAÇÃO
# ---------------------------------------------------------------------------

def gravar(tabela: pd.DataFrame, pasta: Path = PASTA_TABELA) -> dict[Path, pd.DataFrame]:
    """Grava 2019 a 2024 em um arquivo e a temporada reservada em outro.

    Se nada mudou, o arquivo fica como está. O Git no Windows usa outro fim de
    linha: regravar uma tabela igual a marcaria como alterada.
    """
    pasta.mkdir(parents=True, exist_ok=True)
    partes = dict(iter(tabela.groupby(tabela["ano"].map(lambda ano: arquivo_da_tabela(ano, pasta)))))
    for arquivo, parte in partes.items():
        # Com a marca do UTF-8, o Excel mostra os acentos dos circuitos.
        novo = parte.to_csv(index=False, lineterminator="\n").encode("utf-8-sig")
        if not arquivo.exists() or arquivo.read_bytes().replace(b"\r\n", b"\n") != novo:
            arquivo.write_bytes(novo)
    return partes


def main() -> None:
    leitor = argparse.ArgumentParser(description="Monta a tabela única por piloto e GP.")
    leitor.add_argument("--corte", default="grid_final", help="grid_final ou minutos:<n>")
    leitor.add_argument("--saida", type=Path, default=PASTA_TABELA)
    args = leitor.parse_args()
    corte = Corte.de_texto(args.corte)
    if corte != Corte() and args.saida.resolve() == PASTA_TABELA.resolve():
        leitor.error("data/processed só guarda o corte aprovado; para outro corte, use --saida")
    for arquivo, parte in gravar(montar_tabela(corte=corte), args.saida).items():
        print(f"{arquivo}: {len(parte)} linhas, {parte.groupby(['ano', 'gp']).ngroups} GPs")


if __name__ == "__main__":
    main()
