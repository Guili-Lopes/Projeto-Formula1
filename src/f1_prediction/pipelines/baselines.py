"""
src/f1_prediction/pipelines/baselines.py
========================================
Responsabilidade única: medir as previsões simples e o primeiro modelo, dizer quem vence e gravar a execução.

Uso:
    python -m src.f1_prediction.pipelines.baselines

Lê só a tabela única, em data/processed. Com --tabela, lê a de outra pasta, como a de outro corte.
Saída em artifacts/desenvolvimento/baselines/seed_42/<execução>/.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from src.f1_prediction.data.manifest import impressao_digital
from src.f1_prediction.data.race_table import ANOS, CENARIOS, PASTA_TABELA, RAIZ, arquivo_da_tabela, carregar_tabela
from src.f1_prediction.evaluation.backtest import avaliar, resumir
from src.f1_prediction.evaluation.calibration import calibrar
from src.f1_prediction.evaluation.comparison import disputar
from src.f1_prediction.evaluation.report import escrever_inspecao, escrever_relatorio
from src.f1_prediction.experiments.artifact_store import ArtifactStore
from src.f1_prediction.experiments.manifest import RunManifest

# As probabilidades são exatas. A semente só identifica a execução, no padrão do projeto.
SEMENTE = 42


def _caminho(arquivo: Path) -> str:
    """Caminho dentro do projeto. De um arquivo de fora, fica só o nome."""
    return arquivo.relative_to(RAIZ).as_posix() if arquivo.is_relative_to(RAIZ) else arquivo.name


def _entradas(tabela: Path) -> list[dict]:
    """Impressão digital da tabela lida e de cada arquivo de código."""
    arquivos = [tabela, *sorted((RAIZ / "src" / "f1_prediction").rglob("*.py"))]
    return [{"arquivo": _caminho(a), "sha256": impressao_digital(a)} for a in arquivos]


def executar(saida: Path = RAIZ / "artifacts", pasta_da_tabela: Path = PASTA_TABELA) -> Path:
    """Cria uma pasta nova, mede as previsões e registra a execução, mesmo quando ela falha."""
    inicio = time.perf_counter()
    destino = ArtifactStore(artifact_root=Path(saida), mode="desenvolvimento", model_id="baselines", seed=SEMENTE)
    tabela = arquivo_da_tabela(max(ANOS), pasta_da_tabela.resolve())
    manifesto = RunManifest.start(
        run_id=destino.run_id, model_id="baselines", mode="desenvolvimento", seed=SEMENTE,
        schema_version="1.0", project_root=RAIZ, config_sources=[_caminho(tabela)],
    )
    try:
        _rodar(destino, manifesto, pasta_da_tabela)
        destino.write_json("entradas.json", _entradas(tabela))
        manifesto.finish_success(time.perf_counter() - inicio)
    except Exception as erro:
        manifesto.finish_failure(time.perf_counter() - inicio, erro)
        raise
    finally:
        destino.write_json("manifest.json", manifesto.to_dict())
    return destino.run_dir


def _rodar(destino: ArtifactStore, manifesto: RunManifest, pasta_da_tabela: Path) -> None:
    """Lê a tabela, avalia as previsões nos dois cenários e grava tudo."""
    tabela = carregar_tabela(pasta=pasta_da_tabela)
    avaliados = [avaliar(tabela, cenario) for cenario in CENARIOS]
    por_gp = pd.concat([g for g, _ in avaliados], ignore_index=True)
    por_piloto = pd.concat([p for _, p in avaliados], ignore_index=True)
    resumo, comparacoes, calibracao = resumir(por_gp), disputar(por_gp), calibrar(por_piloto)

    for nome, saida in {
        "resultados_por_piloto": por_piloto, "resultados_por_gp": por_gp, "resumo_por_temporada": resumo,
        "comparacoes": comparacoes, "calibracao": calibracao,
    }.items():
        destino.write_dataframe(nome, saida, csv_mirror=True, parquet_required=False)
    versao = f"commit `{manifesto.git_commit}`" if manifesto.git_commit else "fora de um repositório Git"
    versao += ", com alterações ainda não commitadas" if manifesto.git_dirty else ""
    destino.write_text("relatorio.md", escrever_relatorio(destino.run_id, versao, resumo, por_gp, comparacoes, calibracao))
    destino.write_text("inspecao_2024.md", escrever_inspecao(por_gp, por_piloto))


def main() -> None:
    leitor = argparse.ArgumentParser(description="Mede as previsões simples e o primeiro modelo.")
    leitor.add_argument("--tabela", type=Path, default=PASTA_TABELA, help="pasta com race_table.csv")
    leitor.add_argument("--saida", type=Path, default=RAIZ / "artifacts")
    args = leitor.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # o relatório tem "→", que o Windows recusa em saída redirecionada
    pasta = executar(args.saida, args.tabela)
    print((pasta / "relatorio.md").read_text(encoding="utf-8"))
    print(f"Gravado em {pasta}")


if __name__ == "__main__":
    main()
