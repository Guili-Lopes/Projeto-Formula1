"""
src/etapa0/modelos.py
=====================
Responsabilidade única: transformar o passado em probabilidades por piloto.

Todas as previsões usam as mesmas categorias: posições de 1 a N e S. O risco
de S é comum aos candidatos da prova. Entre os demais, a ordem segue um
Plackett–Luce. As probabilidades são exatas, sem Monte Carlo; a simulação
existe para conferir e para usos que precisem da ordem conjunta.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.etapa0.dados import Entrada, Prova

# Ajuste B: todos os classificados. Ajuste C (D10): sem os DNFs classificados.
AJUSTES = ("B", "C")


# ---------------------------------------------------------------------------
# PREVISÃO
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Previsao:
    """Distribuição de cada piloto entre as posições 1 a N e S."""

    entrada: Entrada
    referencia: str
    acumulada: np.ndarray
    p_s: np.ndarray
    parametros: dict = field(default_factory=dict)
    eta: np.ndarray | None = None
    contagens_s: np.ndarray | None = None

    @property
    def probabilidades(self) -> np.ndarray:
        """Chance de cada posição, uma linha por piloto."""
        return np.diff(self.acumulada, axis=1, prepend=0.0)

    @property
    def tem_ordem(self) -> bool:
        """O uniforme trata todos como iguais, então não prevê ordem."""
        return self.eta is not None

    def posicao_esperada(self) -> np.ndarray:
        """Posição esperada, com S valendo N + 1 só neste cálculo."""
        n = self.acumulada.shape[1]
        return self.probabilidades @ np.arange(1, n + 1) + (n + 1) * self.p_s

    def posicao_prevista(self) -> np.ndarray:
        """Ordem pela posição esperada. Desempate: grid, se existir, e código do piloto."""
        n = len(self.entrada.pilotos)
        grid = np.zeros(n) if self.entrada.grid is None else self.entrada.grid
        ordem = np.lexsort((np.arange(n), grid, np.round(self.posicao_esperada(), 9)))
        prevista = np.empty(n, dtype=int)
        prevista[ordem] = np.arange(1, n + 1)
        return prevista

    def faixa_se_classificado(self, baixo: float = 0.1, alto: float = 0.9) -> tuple[np.ndarray, np.ndarray]:
        """Faixa de posições dado que o piloto termina classificado."""
        condicional = self.acumulada / (1 - self.p_s)[:, None]
        limite = lambda p: (condicional >= p - 1e-12).argmax(axis=1) + 1
        return limite(baixo), limite(alto)

    def simular(self, quantidade: int, semente: int) -> np.ndarray:
        """Sorteia provas inteiras. Devolve posições; 0 significa S."""
        rng = np.random.default_rng(semente)
        n = len(self.entrada.pilotos)
        chave = rng.gumbel(size=(quantidade, n))
        if self.eta is not None:
            fora = rng.random((quantidade, n)) < self.p_s
            chave = chave + self.eta
        else:
            sorteados = rng.choice(self.contagens_s, size=quantidade)
            fora = rng.random((quantidade, n)).argsort(axis=1).argsort(axis=1) < sorteados[:, None]
        chave = np.where(fora, -np.inf, chave)
        posicao = (-chave).argsort(axis=1, kind="stable").argsort(axis=1) + 1
        return np.where(fora, 0, posicao)


# ---------------------------------------------------------------------------
# PROBABILIDADES EXATAS
# ---------------------------------------------------------------------------

def _quadratura(pontos: int = 96, limite: float = 44.0) -> tuple[np.ndarray, np.ndarray]:
    """Gauss–Legendre para integrais com peso exp(-u), com a troca u = t³."""
    x, w = np.polynomial.legendre.leggauss(pontos)
    topo = np.cbrt(limite)
    t = (x + 1) / 2 * topo
    return t ** 3, w / 2 * topo * 3 * t ** 2 * np.exp(-(t ** 3))


_U, _W = _quadratura()


def acumulada_exata(eta: np.ndarray, p_s: float) -> np.ndarray:
    """P(classificado até k) no Plackett–Luce com risco comum de S.

    Dado o tempo u do piloto i, cada rival chega antes dele com chance
    independente. O número de rivais à frente é uma Poisson-binomial, somada
    aqui por programação dinâmica e integrada em u.
    """
    n, q = len(eta), 1.0 - p_s
    razao = np.exp(eta[None, :] - eta[:, None])
    antes = q * -np.expm1(-_U[:, None, None] * razao)
    antes[:, np.arange(n), np.arange(n)] = 0.0
    p = np.zeros((len(_U), n, n))
    p[..., 0] = 1.0
    for j in range(n):
        a = antes[:, :, j, None]
        novo = p * (1 - a)
        novo[..., 1:] += p[..., :-1] * a
        p = novo
    return q * np.einsum("m,mik->ik", _W, p.cumsum(axis=-1))


# ---------------------------------------------------------------------------
# AJUSTE NO PASSADO
# ---------------------------------------------------------------------------

def taxa_de_s(historico: list[Prova]) -> float:
    """Fração de candidatos sem posição em todas as provas anteriores."""
    sem_posicao = sum(int((p.resultado.posicao == 0).sum()) for p in historico)
    return sem_posicao / sum(len(p.resultado.posicao) for p in historico)


def ordem_do_ajuste(prova: Prova, ajuste: str) -> np.ndarray:
    """Índices de quem entra no ajuste, do primeiro ao último."""
    entra = prova.resultado.posicao > 0 if ajuste == "B" else prova.resultado.ritmo
    indices = np.flatnonzero(entra)
    return indices[np.argsort(prova.resultado.posicao[indices])]


def _empilhar(linhas: list[np.ndarray], vazio: float) -> tuple[np.ndarray, np.ndarray]:
    largura = max(len(l) for l in linhas)
    matriz = np.full((len(linhas), largura), vazio, dtype=float)
    for i, linha in enumerate(linhas):
        matriz[i, :len(linha)] = linha
    return matriz, np.arange(largura) < np.array([len(l) for l in linhas])[:, None]


def _log_verossimilhanca(eta: np.ndarray, mascara: np.ndarray) -> np.ndarray:
    """Soma do log da verossimilhança do Plackett–Luce nas provas empilhadas."""
    forca = np.where(mascara, np.exp(np.where(mascara, eta, 0.0)), 0.0)
    resto = forca[..., ::-1].cumsum(axis=-1)[..., ::-1]
    termos = np.where(mascara, eta - np.log(np.where(mascara, resto, 1.0)), 0.0)
    return termos.sum(axis=(-2, -1))


def ajustar_escala(linhas: list[np.ndarray]) -> float:
    """Escala b, entre 0 e 1, que maximiza a verossimilhança de eta = -b·x."""
    x, mascara = _empilhar(linhas, 0.0)
    f = lambda b: float(_log_verossimilhanca(-b * x, mascara))
    baixo, alto, aurea = 0.0, 1.0, (np.sqrt(5) - 1) / 2
    m1, m2 = alto - aurea * (alto - baixo), baixo + aurea * (alto - baixo)
    f1, f2 = f(m1), f(m2)
    while alto - baixo > 1e-9:
        if f1 > f2:
            alto, m2, f2 = m2, m1, f1
            m1 = alto - aurea * (alto - baixo)
            f1 = f(m1)
        else:
            baixo, m1, f1 = m1, m2, f2
            m2 = baixo + aurea * (alto - baixo)
            f2 = f(m2)
    return (baixo + alto) / 2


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


# ---------------------------------------------------------------------------
# REFERÊNCIA PL GLOBAL
# ---------------------------------------------------------------------------

MEIAS_VIDAS = (5, 10, 20, 40, 80)
MULTIPLICADORES = np.linspace(0.1, 2.0, 20)
INICIO_DA_SELECAO = 21  # as 21 provas de 2019 só formam histórico


def ajustar_forcas(
    indices: np.ndarray, mascara: np.ndarray, pesos: np.ndarray, universo: int, iteracoes: int = 70,
) -> np.ndarray:
    """Log das forças de um Plackett–Luce ponderado, por MM com priori gama.

    ``indices`` traz os pilotos de cada prova na ordem de chegada. A priori
    (1,5; meio por piloto) impede força zero ou infinita com poucos dados.
    """
    k = np.where(mascara, indices, universo).astype(int)
    segue = mascara & (np.arange(k.shape[1]) < mascara.sum(axis=1)[:, None] - 1)
    w = pesos[:, None]
    numerador = 0.5 + np.bincount(k[segue], np.broadcast_to(w, k.shape)[segue], universo)
    forca = np.full(universo, 1.0 / universo)
    for _ in range(iteracoes):
        valores = np.append(forca, 0.0)[k]
        resto = valores[:, ::-1].cumsum(axis=1)[:, ::-1]
        soma = np.divide(w, resto, out=np.zeros_like(resto), where=segue).cumsum(axis=1)
        denominador = 0.5 * universo + np.bincount(k[mascara], soma[mascara], universo)
        forca = np.maximum(numerador / denominador, 1e-9)
        forca /= forca.sum()
    return np.log(forca + 1e-6)


class PLGlobal:
    """Uma força por piloto, com meia-vida e multiplicador escolhidos antes de cada temporada."""

    def __init__(self, provas: list[Prova], ajuste: str = "C", universo: tuple[str, ...] | None = None) -> None:
        self.provas, self.ajuste = provas, ajuste
        self.codigo: dict[str, int] = {p: i for i, p in enumerate(universo or ())}
        self.universo_fixo = len(self.codigo)
        # Só entra no universo quem já foi candidato até a prova prevista.
        self.vistos = []
        for prova in provas:
            for piloto in prova.entrada.pilotos:
                self.codigo.setdefault(piloto, len(self.codigo))
            self.vistos.append(len(self.codigo))
        ordens = [ordem_do_ajuste(p, ajuste) for p in provas]
        self.ordens = ordens
        self.chegadas = [np.array([self.codigo[p.entrada.pilotos[i]] for i in o]) for p, o in zip(provas, ordens)]
        self.forcas: dict[tuple[int, int], np.ndarray] = {}
        self.escolhas: dict[int, tuple[int, float]] = {}

    def forca(self, i: int, meia_vida: int) -> np.ndarray:
        """Log das forças dos candidatos da prova i, estimado só com as provas anteriores."""
        if (i, meia_vida) not in self.forcas:
            indices, mascara = _empilhar(self.chegadas[:i], 0)
            pesos = np.exp(-np.log(2) / meia_vida * np.arange(i - 1, -1, -1))
            forca = ajustar_forcas(indices, mascara, pesos, self.vistos[i])
            self.forcas[i, meia_vida] = forca[[self.codigo[p] for p in self.provas[i].entrada.pilotos]]
        return self.forcas[i, meia_vida]

    def escolher(self, ano: int) -> tuple[int, float]:
        """Meia-vida e multiplicador com a maior verossimilhança preditiva antes da temporada."""
        if ano not in self.escolhas:
            passado = [i for i, p in enumerate(self.provas) if i >= INICIO_DA_SELECAO and p.entrada.ano < ano]
            melhor = (-np.inf, 0, 0.0)
            for meia_vida in MEIAS_VIDAS:
                x, mascara = _empilhar([self.forca(i, meia_vida)[self.ordens[i]] for i in passado], 0.0)
                valores = _log_verossimilhanca(MULTIPLICADORES[:, None, None] * x, mascara)
                j = int(valores.argmax())
                if valores[j] > melhor[0]:
                    melhor = (float(valores[j]), meia_vida, float(MULTIPLICADORES[j]))
            self.escolhas[ano] = melhor[1:]
        return self.escolhas[ano]

    def prever(self, i: int) -> Previsao:
        entrada = self.provas[i].entrada
        meia_vida, multiplicador = self.escolher(entrada.ano)
        s = taxa_de_s(self.provas[:i])
        eta = multiplicador * self.forca(i, meia_vida)
        return Previsao(entrada, "pl_global", acumulada_exata(eta, s), np.full(len(eta), s),
                        {"meia_vida": meia_vida, "multiplicador": multiplicador, "taxa_s": s}, eta=eta)
