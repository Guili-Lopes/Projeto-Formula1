"""
src/f1_prediction/pipelines/baselines.py
========================================
Responsabilidade única: medir as previsões simples e gravar uma execução identificada.

Uso:
    python -m src.f1_prediction.pipelines.baselines
    python -m src.f1_prediction.pipelines.baselines --corte minutos:30

Saída em artifacts/desenvolvimento/baselines/seed_42/<execução>/.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import pandas as pd

from src.f1_prediction.data.race_table import (
    ANOS, CENARIOS, PASTA_DADOS, PASTA_REFERENCIA, RAIZ, Corte, _arquivo_de_resultados, montar_base,
)
from src.f1_prediction.evaluation.backtest import avaliar, resumir
from src.f1_prediction.evaluation.report import escrever_inspecao, escrever_relatorio
from src.f1_prediction.experiments.artifact_store import ArtifactStore
from src.f1_prediction.experiments.manifest import RunManifest

# As probabilidades são exatas. A semente só identifica a execução, no padrão do projeto.
SEMENTE = 42


def _entradas() -> list[dict]:
    """Impressão digital de cada arquivo de dados e de código."""
    arquivos = [_arquivo_de_resultados(PASTA_DADOS, ano) for ano in ANOS] + sorted(PASTA_REFERENCIA.glob("*.csv"))
    arquivos += sorted((RAIZ / "src" / "f1_prediction").rglob("*.py"))
    return [{"arquivo": a.relative_to(RAIZ).as_posix(), "sha256": hashlib.sha256(a.read_bytes()).hexdigest()} for a in arquivos]


def executar(saida: Path = RAIZ / "artifacts", corte: Corte = Corte()) -> Path:
    """Cria uma pasta nova, mede as previsões simples e registra a execução, mesmo quando ela falha."""
    inicio = time.perf_counter()
    destino = ArtifactStore(artifact_root=Path(saida), mode="desenvolvimento", model_id="baselines", seed=SEMENTE)
    manifesto = RunManifest.start(
        run_id=destino.run_id, model_id="baselines", mode="desenvolvimento", seed=SEMENTE,
        schema_version="1.0", project_root=RAIZ, config_sources=[f"corte={corte.regra}" + (f":{corte.minutos}" if corte.regra == "minutos" else "")],
    )
    try:
        _rodar(destino, manifesto, corte)
        manifesto.finish_success(time.perf_counter() - inicio)
    except Exception as erro:
        manifesto.finish_failure(time.perf_counter() - inicio, erro)
        raise
    finally:
        destino.write_json("manifest.json", manifesto.to_dict())
    return destino.run_dir


def _rodar(destino: ArtifactStore, manifesto: RunManifest, corte: Corte) -> None:
    """Monta a base, avalia as referências nos dois cenários e grava tudo."""
    base = montar_base(corte=corte)
    if not base.conciliacao["conferido"].all() and corte == Corte():
        raise ValueError("Há casos sem conciliação")
    avaliados = [avaliar(base, cenario) for cenario in CENARIOS]
    por_gp = pd.concat([g for g, _ in avaliados], ignore_index=True)
    por_piloto = pd.concat([p for _, p in avaliados], ignore_index=True)
    resumo = resumir(por_gp)

    tabelas = {
        "tabela_por_piloto_e_gp": base.tabela, "cortes_por_gp": base.corridas, "conciliacao_dos_casos": base.conciliacao,
        "resultados_por_piloto": por_piloto, "resultados_por_gp": por_gp, "resumo_por_temporada": resumo,
    }
    for nome, tabela in tabelas.items():
        destino.write_dataframe(nome, tabela, csv_mirror=True, parquet_required=False)
    destino.write_json("entradas.json", _entradas())
    versao = f"commit `{manifesto.git_commit}`" if manifesto.git_commit else "fora de um repositório Git"
    versao += ", com alterações ainda não commitadas" if manifesto.git_dirty else ""
    destino.write_text("relatorio.md", escrever_relatorio(destino.run_id, versao, base, resumo, por_gp))
    destino.write_text("inspecao_2024.md", escrever_inspecao(base, por_gp, por_piloto))


def main() -> None:
    leitor = argparse.ArgumentParser(description="Mede as previsões simples.")
    leitor.add_argument("--corte", default="grid_final", help="grid_final ou minutos:<n>")
    leitor.add_argument("--saida", default=str(RAIZ / "artifacts"))
    args = leitor.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # o relatório tem "τ", que o Windows recusa em saída redirecionada
    pasta = executar(Path(args.saida), Corte.de_texto(args.corte))
    print((pasta / "relatorio.md").read_text(encoding="utf-8"))
    print(f"Gravado em {pasta}")


if __name__ == "__main__":
    main()
