"""
src/f1_prediction/models/baselines.py
=====================================
Responsabilidade única: calcular as previsões simples que servem de comparação.

Cada uma usa uma informação só: nenhuma (uniforme), o GP anterior, a média das
últimas cinco participações ou o grid. Um modelo novo precisa vencê-las.
"""

from __future__ import annotations

import numpy as np

from src.f1_prediction.data.race_table import Entrada, Prova
from src.f1_prediction.models.plackett_luce import Previsao, acumulada_exata, ajustar_escala, taxa_de_s


# ---------------------------------------------------------------------------
# REFERÊNCIAS POR ESCALA: GP ANTERIOR, MÉDIA DAS ÚLTIMAS CINCO E GRID
# ---------------------------------------------------------------------------

def x_gp_anterior(entrada: Entrada, historico: list[Prova]) -> np.ndarray | None:
    """Posição no GP anterior. S e ausentes recebem o último lugar mais um."""
    if not historico:
        return None
    anterior = historico[-1]
    ultimo = len(anterior.entrada.pilotos) + 1
    posicao = dict(zip(anterior.entrada.pilotos, anterior.resultado.posicao))
    return np.array([posicao.get(piloto, 0) or ultimo for piloto in entrada.pilotos], dtype=float)


def x_media_5(entrada: Entrada, historico: list[Prova]) -> np.ndarray | None:
    """Média das últimas cinco participações, com S valendo N + 1. Estreante recebe N + 1."""
    if not historico:
        return None
    valores = []
    for piloto in entrada.pilotos:
        ultimas: list[int] = []
        for prova in reversed(historico):
            if piloto in prova.entrada.pilotos:
                posicao = prova.resultado.posicao[prova.entrada.pilotos.index(piloto)]
                ultimas.append(int(posicao) or len(prova.entrada.pilotos) + 1)
                if len(ultimas) == 5:
                    break
        valores.append(np.mean(ultimas) if ultimas else len(entrada.pilotos) + 1)
    return np.array(valores, dtype=float)


def x_grid(entrada: Entrada, historico: list[Prova]) -> np.ndarray:
    """Posição de largada publicada até o corte."""
    if entrada.grid is None:
        raise ValueError("O cenário antes da classificação não tem grid")
    return entrada.grid


def prever_por_escala(
    referencia: str, entrada: Entrada, x: np.ndarray, historico: list[Prova], linhas: list[np.ndarray],
) -> Previsao:
    """Plackett–Luce com eta = -b·x e risco comum de S, ambos estimados no passado."""
    b, s = ajustar_escala(linhas), taxa_de_s(historico)
    eta = -b * (x - x.min())
    return Previsao(entrada, referencia, acumulada_exata(eta, s), np.full(len(x), s),
                    {"escala": b, "taxa_s": s}, eta=eta)


# ---------------------------------------------------------------------------
# REFERÊNCIA UNIFORME COM S
# ---------------------------------------------------------------------------

def prever_uniforme(entrada: Entrada, historico: list[Prova]) -> Previsao:
    """Número de classificados sorteado do passado; identidades e ordem ao acaso."""
    n = len(entrada.pilotos)
    s = np.minimum([int((p.resultado.posicao == 0).sum()) for p in historico], n)
    linha = np.minimum(np.arange(1, n + 1), (n - s)[:, None]).mean(axis=0) / n
    p_s = float(s.mean()) / n
    return Previsao(entrada, "uniforme", np.tile(linha, (n, 1)), np.full(n, p_s), {"taxa_s": p_s}, contagens_s=s)
