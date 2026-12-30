"""
src/f1_prediction/data/race_table.py
====================================
Responsabilidade única: ler a tabela única e separar o que se sabia do resultado.

A tabela fica em ``data/processed``, com uma linha por piloto e GP, e é a única
base que os modelos leem. Quem a monta é ``build_race_table``.

Cada prova tem uma ``Entrada``, com o que era conhecido no corte, e um
``Resultado``. As previsões recebem a ``Entrada`` da prova e as provas
anteriores, nunca o resultado da própria prova.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[3]
PASTA_TABELA = RAIZ / "data" / "processed"
REGISTRO_RESERVADOS = RAIZ / "docs" / "registro_acesso_reservados.md"

ANOS = (2019, 2020, 2021, 2022, 2023, 2024)

ANTES = "antes_da_classificacao"
DEPOIS = "depois_do_grid"
CENARIOS = (ANTES, DEPOIS)

# Colunas na ordem do arquivo. O significado de cada uma está em docs/dados.md.
IDENTIFICACAO = {
    "ano": "int64", "rodada": "int64", "gp": "str", "circuito": "str", "piloto": "str", "equipe": "str", "equipe_2025": "str",
}
ANTES_DA_LARGADA = {
    "elegivel": "bool", "posicao_classificacao": "Int64", "q1": "float64", "q2": "float64", "q3": "float64",
    "posicao_sprint": "Int64", "pontos_sprint": "float64", "grid": "Int64", "largada_boxes": "bool",
}
DEPOIS_DA_CORRIDA = {"posicao": "Int64", "status": "str", "pontos": "float64"}
COLUNAS = IDENTIFICACAO | ANTES_DA_LARGADA | DEPOIS_DA_CORRIDA


class ErroDeDados(ValueError):
    """Os dados têm algo que precisa ser resolvido antes do uso."""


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
    bloqueados = [int(ano) for ano in anos if ano > max(ANOS) and ano not in liberados]
    if bloqueados:
        raise PermissionError(
            f"Temporada reservada: {bloqueados}. Registre data, pessoa, motivo e commit em {registro.name}."
        )


# ---------------------------------------------------------------------------
# LEITURA
# ---------------------------------------------------------------------------

def arquivo_da_tabela(ano: int, pasta: Path = PASTA_TABELA) -> Path:
    """2019 a 2024 ficam juntos. Cada temporada reservada tem o próprio arquivo."""
    return pasta / ("race_table.csv" if ano in ANOS else f"race_table_{ano}.csv")


def carregar_tabela(anos: Iterable[int] = ANOS, pasta: Path = PASTA_TABELA) -> pd.DataFrame:
    """Lê a tabela única. Temporada reservada só abre com registro de acesso."""
    anos = tuple(anos)
    exigir_anos_liberados(anos)
    arquivos = dict.fromkeys(arquivo_da_tabela(ano, pasta) for ano in anos)
    partes = [pd.read_csv(arquivo, dtype=COLUNAS, encoding="utf-8-sig") for arquivo in arquivos]
    if any(list(parte.columns) != list(COLUNAS) for parte in partes):
        raise ErroDeDados(f"Colunas diferentes das esperadas em {pasta}")
    tabela = pd.concat(partes)
    return tabela[tabela["ano"].isin(anos)].reset_index(drop=True)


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
    exigir_anos_liberados(tabela["ano"].unique())
    # Antes da classificação, quem vai se retirar depois ainda é candidato.
    candidatos = tabela if cenario == ANTES else tabela[tabela["elegivel"]]
    provas = []
    for (ano, rodada), prova in candidatos.groupby(["ano", "rodada"], sort=True):
        prova = prova.sort_values("piloto")
        # Antes da classificação o grid não existe: a entrada nem o carrega.
        grid = None if cenario == ANTES else prova["grid"].to_numpy(dtype=float)
        posicao = prova["posicao"].fillna(0).to_numpy(dtype=int)
        # Quem abandonou e mesmo assim tem posição conta no resultado, mas não mede ritmo.
        ritmo = (posicao > 0) & (prova["status"] != "DNF").to_numpy(dtype=bool)
        provas.append(Prova(
            Entrada(int(ano), int(rodada), prova["gp"].iloc[0], cenario, tuple(prova["piloto"]), grid),
            Resultado(posicao, ritmo),
        ))
    return provas
