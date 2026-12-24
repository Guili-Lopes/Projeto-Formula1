"""Leitura de uma execução completa do protocolo v1.9, sem rodar modelos."""
import json
from pathlib import Path

import pandas as pd

PASTA = Path(__file__).resolve().parents[1] / "artifacts" / "etapa_0"
CHAVE = ["ano", "rodada"]


def abrir(run_id=None, pasta=PASTA):
    compativeis = []
    for arquivo in pasta.glob("desenvolvimento/referencias/seed_42/*/manifest.json"):
        if run_id is not None and arquivo.parent.name != run_id:
            continue
        m = json.loads(arquivo.read_text(encoding="utf-8"))
        if (m["status"] == "success" and m["config_sources"] == ["corte=grid_final"]
                and m["run_id"] == arquivo.parent.name and m["phase"] == 0):
            compativeis.append((m["started_at"], arquivo.parent, m))
    if not compativeis:
        raise FileNotFoundError(f"Sem execução compatível ({run_id}) em {pasta}. "
                                "Na raiz, rode python -m src.etapa0.executar")
    _, diretorio, m = max(compativeis)
    print(m["run_id"], "|", m["config_sources"][0], "| semente", m["seed"])
    print("Commit:", m["git_commit"] or "indisponível", "| alterações locais:", m["git_dirty"])

    def ler(nome):
        caminho = diretorio / (nome + ".csv")
        if not caminho.is_file():
            raise FileNotFoundError(caminho)
        tabela = pd.read_csv(caminho)
        if "ano" in tabela and not tabela.ano.between(2019, 2024).all():
            raise ValueError(f"Período fora do desenvolvimento em {caminho}")
        return tabela

    return ler
