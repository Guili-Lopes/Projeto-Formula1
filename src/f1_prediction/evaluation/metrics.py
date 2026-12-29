"""
src/f1_prediction/evaluation/metrics.py
=======================================
Responsabilidade única: medir uma previsão contra o resultado oficial.

Convenções:
    acumulada[i, k-1]  chance de o piloto i terminar classificado até a posição k
    posicao[i]         posição oficial; 0 significa S, sem posição oficial
"""

from __future__ import annotations

import numpy as np


def _observado(posicao: np.ndarray, cortes: np.ndarray) -> np.ndarray:
    return (posicao[:, None] > 0) & (posicao[:, None] <= cortes)


def rps_por_piloto(acumulada: np.ndarray, posicao: np.ndarray) -> np.ndarray:
    """RPS com N posições mais S: média dos N cortes. Em S, o observado é zero em todos."""
    cortes = np.arange(1, acumulada.shape[1] + 1)
    return ((acumulada - _observado(posicao, cortes)) ** 2).mean(axis=1)


def brier_vitoria(acumulada: np.ndarray, posicao: np.ndarray) -> float:
    """Soma, entre os pilotos da prova, do erro quadrático da chance de vitória."""
    return float(((acumulada[:, 0] - (posicao == 1)) ** 2).sum())


def brier_podio(acumulada: np.ndarray, posicao: np.ndarray) -> float:
    """Soma do erro quadrático da chance de pódio, dividida por três."""
    podio = (posicao >= 1) & (posicao <= 3)
    return float(((acumulada[:, 2] - podio) ** 2).sum() / 3)


def brier_s(p_s: np.ndarray, posicao: np.ndarray) -> float:
    """Média, entre os pilotos da prova, do erro quadrático da chance de S."""
    return float(((p_s - (posicao == 0)) ** 2).mean())


def kendall_tau_b(prevista: np.ndarray, posicao: np.ndarray) -> float:
    """Kendall tau-b. Os pilotos em S ficam empatados entre si, atrás dos classificados."""
    real = np.where(posicao > 0, posicao, len(posicao) + 1)
    i, j = np.triu_indices(len(posicao), k=1)
    dp, dr = np.sign(prevista[i] - prevista[j]), np.sign(real[i] - real[j])
    denominador = np.sqrt(np.count_nonzero(dp) * np.count_nonzero(dr))
    return float((dp * dr).sum() / denominador) if denominador else float("nan")


def acerto_top(prevista: np.ndarray, posicao: np.ndarray, k: int) -> float:
    """Interseção do Top-k previsto com o oficial, dividida por k."""
    return float(np.count_nonzero((prevista <= k) & (posicao >= 1) & (posicao <= k)) / k)


def erro_medio_de_posicao(prevista: np.ndarray, posicao: np.ndarray) -> float:
    """Erro absoluto médio, só entre quem tem posição numérica."""
    com_posicao = posicao > 0
    return float(np.abs(prevista - posicao)[com_posicao].mean())
