"""
src/f1_prediction/data/race_table.py
====================================
Responsabilidade única: montar a tabela por piloto e GP, de 2019 a 2024.

Os CSVs históricos não são alterados. As correções vêm de
``data/reference/corrections.csv``, com fonte, e os cortes de
``data/reference/race_times.csv``.

A tabela separa o que era conhecido no corte (``Entrada``) do que só se sabe
depois da corrida (``Resultado``). As previsões recebem a ``Entrada`` da prova
e as provas anteriores, nunca o resultado da própria prova.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.f1_prediction.data.drivers import DRIVER_ABBREV

RAIZ = Path(__file__).resolve().parents[3]
PASTA_DADOS = RAIZ / "data" / "formula1-datasets"
PASTA_REFERENCIA = RAIZ / "data" / "reference"
REGISTRO_RESERVADOS = RAIZ / "docs" / "registro_acesso_reservados.md"

ANOS = (2019, 2020, 2021, 2022, 2023, 2024)

ANTES = "antes_da_classificacao"
DEPOIS = "depois_do_grid"
CENARIOS = (ANTES, DEPOIS)

COLUNAS_DE_STATUS = ("Time/Retired", "Total Time/Gap/Retirement")
SEM_POSICAO = ("DNF", "DNS", "DSQ")


class ErroDeDados(ValueError):
    """A base tem uma linha que precisa ser conciliada antes do uso."""


# ---------------------------------------------------------------------------
# TEMPORADAS RESERVADAS
# ---------------------------------------------------------------------------

def exigir_anos_liberados(anos: Iterable[int], registro: Path = REGISTRO_RESERVADOS) -> None:
    """Recusa temporadas depois de 2024 sem uma linha completa no registro de acesso."""
    liberados = set()
    if registro.exists():
        for linha in registro.read_text(encoding="utf-8").splitlines():
            celulas = [c.strip() for c in linha.strip().strip("|").split("|")]
            if len(celulas) == 5 and celulas[0].isdigit() and all(celulas):
                liberados.add(int(celulas[0]))
    bloqueados = [ano for ano in anos if ano > max(ANOS) and ano not in liberados]
    if bloqueados:
        raise PermissionError(
            f"Temporada reservada: {bloqueados}. Registre data, pessoa, motivo e commit em {registro.name}."
        )


# ---------------------------------------------------------------------------
# LEITURA
# ---------------------------------------------------------------------------

def _ler_csv(caminho: Path) -> pd.DataFrame:
    tabela = pd.read_csv(caminho, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    tabela.columns = [c.strip() for c in tabela.columns]
    return tabela.apply(lambda coluna: coluna.str.strip())


def _arquivo_de_resultados(pasta: Path, ano: int) -> Path:
    achados = [
        p for p in sorted((pasta / f"Season{ano}").glob("*"))
        if p.name.lower().endswith("raceresults.csv") and "sprint" not in p.name.lower()
    ]
    if len(achados) != 1:
        raise ErroDeDados(f"{ano}: esperava um arquivo de resultados e achei {len(achados)}")
    return achados[0]


def carregar_resultados(pasta: Path = PASTA_DADOS, anos: Iterable[int] = ANOS) -> pd.DataFrame:
    """Lê os CSVs históricos sem corrigir nada."""
    anos = tuple(anos)
    exigir_anos_liberados(anos)
    partes = []
    for ano in anos:
        arquivo = _arquivo_de_resultados(pasta, ano)
        bruto = _ler_csv(arquivo)
        status = next(c for c in COLUNAS_DE_STATUS if c in bruto.columns)
        rodadas = {gp: i for i, gp in enumerate(dict.fromkeys(bruto["Track"]), start=1)}
        partes.append(pd.DataFrame({
            "ano": ano,
            "rodada": bruto["Track"].map(rodadas),
            "gp": bruto["Track"],
            "numero": bruto["No"],
            "piloto": bruto["Driver"].map(DRIVER_ABBREV),
            "nome": bruto["Driver"],
            "equipe": bruto["Team"],
            "posicao_csv": bruto["Position"],
            "grid_csv": bruto["Starting Grid"],
            "voltas_csv": bruto["Laps"],
            "status_csv": bruto[status],
            "arquivo": arquivo.relative_to(pasta.parents[1]).as_posix(),
        }))
    tabela = pd.concat(partes, ignore_index=True)
    sem_codigo = sorted(tabela.loc[tabela["piloto"].isna(), "nome"].unique())
    if sem_codigo:
        raise ErroDeDados(f"Pilotos sem abreviação: {sem_codigo}")
    return tabela


def carregar_casos(pasta: Path = PASTA_REFERENCIA) -> pd.DataFrame:
    """Lê os casos com tratamento e fonte."""
    casos = _ler_csv(pasta / "corrections.csv")
    casos["ano"] = casos["ano"].astype(int)
    return casos


def carregar_corridas(pasta: Path = PASTA_REFERENCIA) -> pd.DataFrame:
    """Lê os horários em UTC de cada GP."""
    corridas = _ler_csv(pasta / "race_times.csv")
    return corridas.astype({"ano": int, "rodada": int})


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

    def instante(self, corrida: pd.Series) -> tuple[pd.Timestamp, bool]:
        """Devolve o corte em UTC e se ele foi reconstruído."""
        largada = pd.Timestamp(corrida["largada_utc"])
        if self.regra == "minutos":
            return largada - pd.Timedelta(minutes=self.minutos), False
        if corrida["grid_final_publicado_utc"]:
            return pd.Timestamp(corrida["grid_final_publicado_utc"]), False
        # Sem hora publicada: prazo do regulamento até 2021, uma hora antes da volta de apresentação.
        return largada - pd.Timedelta(minutes=60), True


# ---------------------------------------------------------------------------
# TABELA POR PILOTO E GP
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Base:
    """Tabela por piloto e GP, cortes por GP e conciliação dos casos."""

    tabela: pd.DataFrame
    corridas: pd.DataFrame
    conciliacao: pd.DataFrame


def _inteiro(texto: str) -> int | None:
    return int(texto) if texto.isdigit() else None


def _status_do_resultado(posicao: str, status: str) -> str:
    if posicao.startswith(("DQ", "EX")):
        return "DSQ"
    if status in SEM_POSICAO:
        return status
    return "TERMINOU" if posicao.isdigit() else ""


def _aplicar_caso(caso: pd.Series, linha: dict, corte: pd.Timestamp) -> None:
    """Aplica um caso à linha. O que foi publicado depois do corte não conta."""
    tipo = caso["caso"]
    hora = pd.Timestamp(caso["publicado_em_utc"]) if caso["publicado_em_utc"] else None
    conhecido = hora is not None and hora <= corte

    if tipo == "RETIRADO_ANTES":
        # Sem horário, vale a nota do grid oficial, que já registrava a retirada.
        if hora is None or conhecido:
            linha["status_no_corte"] = "RETIRADO"
    elif tipo == "DNS":
        if conhecido:
            linha["status_no_corte"] = "RETIRADO"
    elif tipo == "BOXES_NO_GRID":
        linha["largada_boxes"] = True
        linha["grid_publicado"] = _inteiro(caso["grid_oficial"])
    elif tipo == "BOXES_SO_NA_JOLPICA":
        linha["largada_boxes"] = conhecido if hora is not None else caso["largada_boxes"] == "1"
    elif tipo == "GRID_REVISADO_APOS_CORTE":
        linha["grid_publicado"] = _inteiro(caso["grid_oficial"] if conhecido else caso["grid_no_corte"])
        linha["largada_boxes"] = linha["grid_publicado"] is None
    elif tipo in ("GRID_DIVERGENTE", "GRID_DIVERGENTE_BOXES"):
        linha["grid_publicado"] = _inteiro(caso["grid_oficial"])
    elif tipo == "ABANDONO_SEM_DNF":
        linha["status"] = "DNF"  # a página oficial só mostra voltas a menos
    elif tipo not in ("DNF_COM_POSICAO", "DSQ"):
        raise ErroDeDados(f"Caso sem tratamento: {tipo}")

    fontes = [f for f in (linha["fonte_do_caso"], caso["fonte"], caso["fonte_da_decisao"]) if f]
    linha["fonte_do_caso"] = " ; ".join(dict.fromkeys(" ; ".join(fontes).split(" ; ")))
    linha["casos"] = "+".join(filter(None, [linha["casos"], tipo]))
    if caso["publicado_em_utc"]:
        linha["publicado_em_utc"] = caso["publicado_em_utc"]


def validar_resultados(tabela: pd.DataFrame) -> None:
    """Interrompe a carga se algum resultado não for inequívoco."""
    onde = lambda t: (t["ano"].astype(str) + " " + t["gp"] + " " + t["nome"]).tolist()
    repetidos = tabela[tabela.duplicated(["ano", "gp", "piloto"], keep=False)]
    if len(repetidos):
        raise ErroDeDados(f"Piloto repetido no GP: {onde(repetidos)}")
    vazios = tabela[tabela["status_resultado"] == ""]
    if len(vazios):
        raise ErroDeDados(f"Linha sem posição e sem status: {onde(vazios)}")
    contraditorios = tabela[tabela["tem_posicao"] & tabela["status_resultado"].isin(["DNS", "DSQ"])]
    if len(contraditorios):
        raise ErroDeDados(f"Posição numérica com DNS ou DSQ: {onde(contraditorios)}")
    for (ano, gp), prova in tabela[tabela["tem_posicao"]].groupby(["ano", "gp"], sort=False):
        posicoes = sorted(prova["posicao_oficial"])
        if posicoes != list(range(1, len(posicoes) + 1)):
            raise ErroDeDados(f"{ano} {gp}: posições com falha ou repetição: {posicoes}")


def montar_base(
    resultados: pd.DataFrame | None = None,
    casos: pd.DataFrame | None = None,
    corridas: pd.DataFrame | None = None,
    corte: Corte = Corte(),
) -> Base:
    """Monta a tabela por piloto e GP com os casos aplicados e fonte registrada."""
    resultados = carregar_resultados() if resultados is None else resultados
    casos = carregar_casos() if casos is None else casos
    corridas = carregar_corridas() if corridas is None else corridas
    # As tabelas de referência cobrem mais anos do que os carregados, como 2025.
    anos = resultados["ano"].unique()
    casos, corridas = casos[casos["ano"].isin(anos)], corridas[corridas["ano"].isin(anos)].copy()

    cortes = [corte.instante(c) for _, c in corridas.iterrows()]
    corridas["corte_antes_utc"] = pd.to_datetime(corridas["classificacao_utc"], utc=True)
    corridas["corte_depois_utc"] = [c for c, _ in cortes]
    corridas["corte_reconstruido"] = [r for _, r in cortes]
    publicado = pd.to_datetime(corridas["grid_final_publicado_utc"], utc=True)  # vazio vira NaT
    corridas["grid_disponivel"] = publicado.isna() | (publicado <= corridas["corte_depois_utc"])
    por_gp = {(c["ano"], c["gp"]): c for _, c in corridas.iterrows()}

    linhas: dict[tuple, dict] = {}
    for r in resultados.to_dict("records"):
        corrida = por_gp.get((r["ano"], r["gp"]))
        if corrida is None or corrida["rodada"] != r["rodada"]:
            raise ErroDeDados(f"{r['ano']} {r['gp']}: GP sem horário em race_times.csv")
        linhas[(r["ano"], r["gp"], r["numero"])] = r | {
            "grid_publicado": _inteiro(r["grid_csv"]),
            "largada_boxes": False,
            "status_no_corte": "ELEGIVEL",
            "status": r["status_csv"],
            "casos": "",
            "fonte_do_caso": "",
            "publicado_em_utc": corrida["grid_final_publicado_utc"],
            "consultado_em": corrida["consultado_em"],
            "reconstruido": corrida["corte_reconstruido"],
        }

    for _, caso in casos.iterrows():
        if not caso["numero"]:
            continue  # Sargeant, Austrália 2024: já está fora do CSV.
        linha = linhas.get((caso["ano"], caso["gp"], caso["numero"]))
        if linha is None:
            raise ErroDeDados(f"Caso sem linha no CSV: {caso['ano']} {caso['gp']} {caso['piloto']}")
        for campo in ("posicao_csv", "grid_csv", "status_csv"):
            if caso[campo] != linha[campo]:
                raise ErroDeDados(f"{caso['ano']} {caso['gp']} {caso['piloto']}: {campo} mudou no CSV histórico")
        _aplicar_caso(caso, linha, por_gp[(caso["ano"], caso["gp"])]["corte_depois_utc"])

    tabela = pd.DataFrame(list(linhas.values()))
    tabela["posicao_oficial"] = [_inteiro(p) or 0 for p in tabela["posicao_csv"]]
    tabela["tem_posicao"] = tabela["posicao_oficial"] > 0
    tabela["status_resultado"] = [
        _status_do_resultado(p, s) for p, s in zip(tabela["posicao_csv"], tabela["status"])
    ]
    tabela["dnf"] = tabela["status"] == "DNF"
    tabela["alvo"] = [str(p) if p else "S" for p in tabela["posicao_oficial"]]
    tabela["entra_no_ritmo"] = tabela["tem_posicao"] & ~tabela["dnf"]
    validar_resultados(tabela)

    # DSQ com zero volta no CSV: a página oficial deixa o campo vazio.
    desconhecida = (tabela["status_resultado"] == "DSQ") & (tabela["voltas_csv"] == "0")
    tabela["voltas"] = pd.array([None if d else _inteiro(v) for d, v in zip(desconhecida, tabela["voltas_csv"])], dtype="Int64")

    tabela["candidato_antes"] = True
    tabela["candidato_depois"] = tabela["status_no_corte"] == "ELEGIVEL"
    candidatos = tabela.groupby(["ano", "gp"])["candidato_depois"].transform("sum")
    sem_grid = tabela["candidato_depois"] & ~tabela["largada_boxes"] & pd.isna(tabela["grid_publicado"])
    if sem_grid.any():
        raise ErroDeDados(f"Candidato sem grid no corte: {tabela.loc[sem_grid, ['ano', 'gp', 'nome']].values.tolist()}")
    tabela["grid_publicado"] = pd.array([None if pd.isna(g) else int(g) for g in tabela["grid_publicado"]], dtype="Int64")
    # No modelo, quem larga dos boxes fica atrás de todo o grid, mesmo com uma vaga vazia no meio (Brasil 2024).
    no_grid = tabela["grid_publicado"].where(tabela["candidato_depois"] & ~tabela["largada_boxes"])
    ultima = np.maximum(candidatos, no_grid.groupby([tabela["ano"], tabela["gp"]]).transform("max") + 1)
    modelo = tabela["grid_publicado"].where(~tabela["largada_boxes"], ultima)
    tabela["grid_modelo"] = modelo.where(tabela["candidato_depois"], pd.NA).astype("Int64")

    colunas = [
        "ano", "rodada", "gp", "piloto", "nome", "numero", "equipe",
        "candidato_antes", "candidato_depois", "status_no_corte",
        "grid_csv", "grid_publicado", "largada_boxes", "grid_modelo",
        "posicao_csv", "status_csv", "voltas_csv", "voltas",
        "posicao_oficial", "tem_posicao", "status_resultado", "dnf", "alvo", "entra_no_ritmo",
        "casos", "arquivo", "fonte_do_caso", "publicado_em_utc", "consultado_em", "reconstruido",
    ]
    tabela = tabela.sort_values(["ano", "rodada", "piloto"], ignore_index=True)[colunas]
    return Base(tabela, corridas, _conciliar(casos, tabela))


def _conciliar(casos: pd.DataFrame, tabela: pd.DataFrame) -> pd.DataFrame:
    """Confere, caso a caso, se a tabela final reflete o tratamento registrado."""
    por_chave = {(l["ano"], l["gp"], l["numero"]): l for l in tabela.to_dict("records")}
    saida = []
    for caso in casos.to_dict("records"):
        l = por_chave.get((caso["ano"], caso["gp"], caso["numero"]))
        tipo = caso["caso"]
        if l is None:
            presentes = tabela[(tabela["ano"] == caso["ano"]) & (tabela["gp"] == caso["gp"])]["nome"]
            conferido, efeito = "Logan Sargeant" not in set(presentes), "Já estava fora do CSV"
        else:
            grid = None if pd.isna(l["grid_publicado"]) else int(l["grid_publicado"])
            conferido = {
                "DNF_COM_POSICAO": l["tem_posicao"] and l["dnf"] and not l["entra_no_ritmo"],
                "ABANDONO_SEM_DNF": l["tem_posicao"] and l["dnf"] and not l["entra_no_ritmo"],
                "DNS": l["alvo"] == "S" and l["status_resultado"] == "DNS" and l["candidato_depois"],
                "DSQ": l["alvo"] == "S" and l["status_resultado"] == "DSQ",
                "BOXES_NO_GRID": l["largada_boxes"],
                "BOXES_SO_NA_JOLPICA": l["largada_boxes"] == (caso["largada_boxes"] == "1"),
                "GRID_REVISADO_APOS_CORTE": grid == _inteiro(caso["grid_no_corte"]) and not l["largada_boxes"],
                "GRID_DIVERGENTE": grid == _inteiro(caso["grid_oficial"]),
                "GRID_DIVERGENTE_BOXES": grid == _inteiro(caso["grid_oficial"]) and l["largada_boxes"],
                "RETIRADO_ANTES": not l["candidato_depois"],
            }[tipo]
            efeito = (
                f"candidato: {'sim' if l['candidato_depois'] else 'não'}; grid: {grid if grid else 'sem número'}"
                f"{' (boxes)' if l['largada_boxes'] else ''}; alvo: {l['alvo']}; "
                f"ritmo: {'entra' if l['entra_no_ritmo'] else 'não entra'}"
            )
        saida.append({
            "ano": caso["ano"], "gp": caso["gp"], "numero": caso["numero"], "piloto": caso["piloto"], "caso": tipo,
            "posicao_csv": caso["posicao_csv"], "status_csv": caso["status_csv"], "grid_csv": caso["grid_csv"],
            "tratamento": caso["tratamento"], "efeito_na_base": efeito, "conferido": bool(conferido),
            "fonte": caso["fonte"], "fonte_da_decisao": caso["fonte_da_decisao"],
            "publicado_em_utc": caso["publicado_em_utc"], "na_lista_chatgpt": caso["na_lista_chatgpt"],
        })
    return pd.DataFrame(saida)


# ---------------------------------------------------------------------------
# PROVAS
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Entrada:
    """O que se sabe no corte. Os pilotos ficam em ordem alfabética do código."""

    ano: int
    rodada: int
    gp: str
    cenario: str
    pilotos: tuple[str, ...]
    grid: np.ndarray | None


@dataclass(frozen=True)
class Resultado:
    """O que só se sabe depois. Posição 0 significa S, sem posição oficial."""

    posicao: np.ndarray
    ritmo: np.ndarray


@dataclass(frozen=True)
class Prova:
    entrada: Entrada
    resultado: Resultado


def listar_provas(tabela: pd.DataFrame, cenario: str) -> list[Prova]:
    """Separa entrada e resultado de cada GP, em ordem cronológica."""
    if cenario not in CENARIOS:
        raise ValueError(f"Cenário desconhecido: {cenario}")
    candidato = "candidato_antes" if cenario == ANTES else "candidato_depois"
    provas = []
    for (ano, rodada), prova in tabela[tabela[candidato]].groupby(["ano", "rodada"], sort=True):
        prova = prova.sort_values("piloto")
        # Antes da classificação o grid não existe: a entrada nem o carrega.
        grid = None if cenario == ANTES else prova["grid_modelo"].to_numpy(dtype=float)
        provas.append(Prova(
            Entrada(int(ano), int(rodada), prova["gp"].iloc[0], cenario, tuple(prova["piloto"]), grid),
            Resultado(prova["posicao_oficial"].to_numpy(dtype=int), prova["entra_no_ritmo"].to_numpy(dtype=bool)),
        ))
    return provas
