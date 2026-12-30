"""
src/f1_prediction/data/openf1.py
================================
Responsabilidade única: baixar os dados da OpenF1, um arquivo por tipo e ano.

Uso:
    python -m src.f1_prediction.data.openf1 2023 2024 2025

Saída em ``data/openf1/<ano>/<tipo>.csv``. Os registros ficam como a API devolve,
só agrupados por sessão. A origem de cada arquivo vai para ``data/manifest.json``.

O ano só é gravado se passar em todas as conferências. Baixar 2025 não libera o
uso dele nas contas. 2026 é o teste único: nem o download é aceito sem uma linha
completa no registro de acesso.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

import requests

from src.f1_prediction.data.manifest import MANIFESTO, registrar_origem
from src.f1_prediction.data.race_table import RAIZ, ErroDeDados, exigir_anos_liberados

API = "https://api.openf1.org/v1"
PASTA_OPENF1 = RAIZ / "data" / "openf1"

PRIMEIRO_ANO = 2023  # a OpenF1 não tem nada antes
ULTIMO_ANO_SEM_REGISTRO = 2025

POR_ANO = ("meetings", "sessions")
POR_PILOTO = ("drivers", "session_result", "starting_grid")
POR_SESSAO = (*POR_PILOTO, "race_control")
TIPOS = (*POR_ANO, *POR_SESSAO)

PAUSA = 2.0  # segundos entre pedidos: o limite gratuito é de 30 por minuto
TENTATIVAS = 5


# ---------------------------------------------------------------------------
# PEDIDOS
# ---------------------------------------------------------------------------

def pedir(endereco: str) -> list[dict]:
    """Uma chamada à API. Insiste se o servidor estiver ocupado e para com erro se não conseguir."""
    for tentativa in range(1, TENTATIVAS + 1):
        try:
            resposta = requests.get(endereco, timeout=60)
            motivo = f"HTTP {resposta.status_code}"
            if resposta.status_code == 200:
                time.sleep(PAUSA)
                return resposta.json()
            if resposta.status_code != 429 and resposta.status_code < 500:
                break  # endereço errado ou sem dados: insistir não resolve
        except requests.RequestException as erro:
            motivo = type(erro).__name__
        time.sleep(PAUSA * 2 ** tentativa)
    raise ErroDeDados(f"A OpenF1 não respondeu a {endereco}: {motivo}")


def blocos_seguidos(eventos: Iterable[int]) -> list[tuple[int, int]]:
    """Junta códigos seguidos. Assim, um pedido por intervalo nunca inclui evento de outra temporada."""
    blocos: list[tuple[int, int]] = []
    for evento in sorted(set(eventos)):
        if blocos and evento == blocos[-1][1] + 1:
            blocos[-1] = (blocos[-1][0], evento)
        else:
            blocos.append((evento, evento))
    return blocos


# ---------------------------------------------------------------------------
# CONFERÊNCIA
# ---------------------------------------------------------------------------

def conferir(ano: int, dados: dict[str, list[dict]]) -> dict[str, list[str]]:
    """Para com erro se a temporada vier errada ou incompleta. Devolve as sessões sem grid."""
    sessoes = {s["session_key"]: s for s in dados["sessions"]}
    eventos = {m["meeting_key"] for m in dados["meetings"]}
    nome = lambda chave: f"{sessoes[chave]['location']}, {sessoes[chave]['session_name']}"

    outros_anos = {linha["year"] for tipo in POR_ANO for linha in dados[tipo]} - {ano}
    if outros_anos:
        raise ErroDeDados(f"{ano}: vieram dados de outra temporada: {sorted(outros_anos)}")
    for tipo in POR_SESSAO:
        estranhas = [l for l in dados[tipo] if l["session_key"] not in sessoes or l["meeting_key"] not in eventos]
        if estranhas:
            raise ErroDeDados(f"{ano} {tipo}: {len(estranhas)} linhas de sessões que não são do ano")
    for tipo in POR_PILOTO:
        contagem = Counter((l["session_key"], l["driver_number"]) for l in dados[tipo])
        repetidos = [f"{nome(sessao)}, carro {numero}" for (sessao, numero), n in contagem.items() if n > 1]
        if repetidos:
            raise ErroDeDados(f"{ano} {tipo}: piloto repetido na sessão: {repetidos}")

    realizadas = [chave for chave, s in sessoes.items() if not s["is_cancelled"]]
    com = {tipo: {l["session_key"] for l in dados[tipo]} for tipo in POR_PILOTO}
    for tipo in ("drivers", "session_result"):
        vazias = [nome(chave) for chave in realizadas if chave not in com[tipo]]
        if vazias:
            raise ErroDeDados(f"{ano} {tipo}: sessões sem dados: {vazias}")
    # A API guarda o grid na sessão que o define: a classificação da corrida ou a da Sprint.
    sem_grid = [
        nome(chave) for chave in realizadas
        if sessoes[chave]["session_type"] == "Qualifying" and chave not in com["starting_grid"]
    ]
    return {"starting_grid": sem_grid} if sem_grid else {}


# ---------------------------------------------------------------------------
# DOWNLOAD
# ---------------------------------------------------------------------------

def gravar_csv(arquivo: Path, linhas: list[dict]) -> None:
    """Grava os valores como a API mandou. O pandas trocaria 1 por 1.0 onde há campo vazio."""
    colunas = list(dict.fromkeys(coluna for linha in linhas for coluna in linha))
    with arquivo.open("w", encoding="utf-8", newline="") as saida:
        tabela = csv.DictWriter(saida, colunas, lineterminator="\n")
        tabela.writeheader()
        for linha in linhas:
            # Na classificação, tempo e diferença são listas com Q1, Q2 e Q3.
            tabela.writerow({c: json.dumps(v) if isinstance(v, list) else v for c, v in linha.items()})


def baixar_ano(
    ano: int, pasta: Path = PASTA_OPENF1, manifesto: Path = MANIFESTO, pedir: Callable[[str], list[dict]] = pedir,
) -> dict[Path, dict]:
    """Baixa os seis tipos de uma temporada, confere e só então grava. Devolve a origem de cada arquivo."""
    if ano < PRIMEIRO_ANO:
        raise ValueError(f"A OpenF1 começa em {PRIMEIRO_ANO}")
    if ano > ULTIMO_ANO_SEM_REGISTRO:
        exigir_anos_liberados([ano])

    enderecos = {tipo: [f"{API}/{tipo}?year={ano}"] for tipo in POR_ANO}
    dados = {tipo: pedir(enderecos[tipo][0]) for tipo in POR_ANO}
    blocos = blocos_seguidos(m["meeting_key"] for m in dados["meetings"])
    for tipo in POR_SESSAO:
        enderecos[tipo] = [f"{API}/{tipo}?meeting_key>={inicio}&meeting_key<={fim}" for inicio, fim in blocos]
        dados[tipo] = [linha for endereco in enderecos[tipo] for linha in pedir(endereco)]
    faltam = conferir(ano, dados)

    agora = datetime.now(timezone.utc).isoformat(timespec="seconds")
    inicio_da_sessao = {s["session_key"]: s["date_start"] for s in dados["sessions"]}
    origens = {}
    (pasta / str(ano)).mkdir(parents=True, exist_ok=True)
    for tipo in TIPOS:
        # A ordenação é estável: dentro da sessão, fica a ordem da API.
        linhas = sorted(dados[tipo], key=lambda l: inicio_da_sessao.get(l.get("session_key")) or l["date_start"])
        arquivo = pasta / str(ano) / f"{tipo}.csv"
        gravar_csv(arquivo, linhas)
        origens[arquivo] = {
            "fonte": "OpenF1", "enderecos": enderecos[tipo], "baixado_em": agora, "linhas": len(linhas),
        } | ({"sem_dados": faltam[tipo]} if tipo in faltam else {})
    registrar_origem(origens, manifesto)
    return origens


def main() -> None:
    leitor = argparse.ArgumentParser(description="Baixa os dados da OpenF1.")
    leitor.add_argument("anos", nargs="+", type=int)
    for ano in leitor.parse_args().anos:
        for arquivo, origem in baixar_ano(ano).items():
            falta = f" (sem dados: {'; '.join(origem['sem_dados'])})" if "sem_dados" in origem else ""
            print(f"{arquivo.relative_to(RAIZ).as_posix()}: {origem['linhas']} linhas{falta}")


if __name__ == "__main__":
    main()
