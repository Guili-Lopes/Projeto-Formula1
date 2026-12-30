"""
src/f1_prediction/models/baselines.py
=====================================
Responsabilidade única: calcular as três previsões simples, o adversário de todo modelo.

Cada uma usa no máximo uma informação: nenhuma (todos iguais), a média das cinco
últimas participações ou o grid.
"""

from __future__ import annotations

import numpy as np

from src.f1_prediction.data.race_table import Entrada, Prova
from src.f1_prediction.models.plackett_luce import Previsao, acumulada_exata, ajustar_pesos, taxa_de_s


# ---------------------------------------------------------------------------
# MÉDIA DAS CINCO ÚLTIMAS E GRID
# ---------------------------------------------------------------------------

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


def colunas_da_posicao(x: np.ndarray) -> np.ndarray:
    """A posição e o logaritmo dela, com o sinal trocado: quem está mais à frente tem o maior valor.

    Pela posição, todo degrau vale o mesmo. O logaritmo dá mais peso à frente:
    nele, de 2º para 1º a diferença é a mesma que de 20º para 10º.
    """
    return np.column_stack([-x, -np.log(x)])


def prever_pela_posicao(
    referencia: str, entrada: Entrada, x: np.ndarray, historico: list[Prova], linhas: list[np.ndarray],
) -> Previsao:
    """Plackett–Luce com eta = x·pesos e risco comum de S, ambos estimados no passado."""
    pesos, s = ajustar_pesos(linhas), taxa_de_s(historico)
    eta = x @ pesos
    eta -= eta.max()
    return Previsao(entrada, referencia, acumulada_exata(eta, s), np.full(len(eta), s),
                    {"peso_posicao": pesos[0], "peso_logaritmo": pesos[1], "taxa_s": s}, eta=eta)


# ---------------------------------------------------------------------------
# TODOS IGUAIS
# ---------------------------------------------------------------------------

def prever_uniforme(entrada: Entrada, historico: list[Prova]) -> Previsao:
    """Número de classificados sorteado do passado; identidades e ordem ao acaso."""
    n = len(entrada.pilotos)
    s = np.minimum([int((p.resultado.posicao == 0).sum()) for p in historico], n)
    linha = np.minimum(np.arange(1, n + 1), (n - s)[:, None]).mean(axis=0) / n
    p_s = float(s.mean()) / n
    return Previsao(entrada, "uniforme", np.tile(linha, (n, 1)), np.full(n, p_s), {"taxa_s": p_s}, contagens_s=s)
