"""
src/etapa0/legado.py
====================
Responsabilidade única: reproduzir a avaliação antiga com a definição original.

Usa os módulos antigos sem alteração. Os defeitos da régua antiga continuam
aqui de propósito: ranking só com o top 10 e os DNFs, e simulação com pilotos
que não correram. Nenhum número deste módulo entra na avaliação nova.

Uso:
    python -m src.etapa0.legado pipelines   # Pipelines 1 e 2, em 2023 e 2024
    python -m src.etapa0.legado m0          # M0, em 2024
    python -m src.etapa0.legado m0_publicado  # M0 com o universo da execução publicada
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.data_pipeline import get_all_drivers, load_seasons
from src.engine.engine_predictor import predict
from src.engine.engine_trainer import incremental_update, initial_fit
from src.evaluation.evaluation_metrics import evaluate_race
from src.pipeline_score_rules.monte_carlo import simulate, uniform_baseline
from src.pipeline_score_rules.scoring_rules import compute_rps

RAIZ = Path(__file__).resolve().parents[2]
SEMENTE = 42

# Valores publicados nos notebooks 05 e 06 e em configs/m0_baseline.yaml.
PUBLICADO = {
    ("pipelines", 2023): dict(top3=0.515, top5=0.618, kendall=0.422, rps=0.1354, rps_uniforme=0.1899),
    ("pipelines", 2024): dict(top3=0.500, top5=0.583, kendall=0.408, rps=0.1384, rps_uniforme=0.1898),
    ("m0", 2024): dict(top3=0.347, top5=0.575, kendall=0.400, rps=0.1270, rps_uniforme=0.1762),
}
PUBLICADO["m0_publicado", 2024] = PUBLICADO["m0", 2024]

# A execução publicada do M0 carregava 2025, e os pilotos daquele ano entravam no
# universo. Só os códigos bastam para repetir o efeito: nenhum dado de 2025 é aberto.
CODIGOS_QUE_VINHAM_DE_2025 = ("ANT", "BOR", "DOO", "HAD")


def rodar_pipelines(n_simulacoes: int = 10_000) -> pd.DataFrame:
    """Pipelines 1 e 2: treino em 2019–2022, avaliação incremental em 2023 e 2024."""
    np.random.seed(SEMENTE)
    random.seed(SEMENTE)
    provas = load_seasons(str(RAIZ / "data"), [2019, 2020, 2021, 2022, 2023, 2024], top_k=10)
    treino = [p for p in provas if p.season <= 2022]
    estado = initial_fit(treino, get_all_drivers(provas), n_clusters=2, n_iter=150, alpha=0.5, verbose=False)

    linhas = []
    for ano in (2023, 2024):
        temporada = [p for p in provas if p.season == ano]
        for i, prova in enumerate(temporada):
            prev = predict(estado, prova.season, prova.race)
            forcas = estado.pl.cluster_scores.get(prev.cluster_used, estado.pl.global_scores)
            # O original não fixava a semente da simulação. Aqui ela é fixa, para repetir o resultado.
            dist = simulate(forcas, ano, prova.race, prev.cluster_used, 20, n_simulacoes, seed=SEMENTE * 1000 + len(linhas))
            base = uniform_baseline(estado.all_drivers, ano, prova.race, 20)
            ordem = evaluate_race(ano, prova.race, prev.predicted_order, prova.ranking, prev.cluster_used)
            rps = compute_rps(dist, base, prova.ranking)
            linhas.append(dict(ano=ano, gp=prova.race, top3=ordem.top3_acc, top5=ordem.top5_acc,
                               kendall=ordem.kendall_tau, rps=rps.rps_model, rps_uniforme=rps.rps_baseline))
            estado = incremental_update(estado, prova, refit_mallows=i == len(temporada) - 1)
    return pd.DataFrame(linhas)


def rodar_m0(codigos_extras: tuple[str, ...] = ()) -> pd.DataFrame:
    """M0: treino em 2019–2023, avaliação incremental em 2024. Não carrega 2025."""
    from src.experiments.reproducibility import set_global_seed
    from src.pipeline_cientifico_comparativo.adapters import m0_execution
    from src.pipeline_cientifico_comparativo.config_loader import load_resolved_config

    config = load_resolved_config(model_config="m0_baseline.yaml")
    config["runtime"]["verbose"] = False
    set_global_seed(int(config["experiment"]["random_seed"]))
    original = m0_execution.get_all_drivers
    m0_execution.get_all_drivers = lambda provas: sorted({*original(provas), *codigos_extras})
    try:
        tabela = m0_execution.run_m0(config, mode="validation", allow_test=False).race_metrics
    finally:
        m0_execution.get_all_drivers = original
    return tabela.rename(columns={
        "season": "ano", "race": "gp", "top3_accuracy": "top3", "top5_accuracy": "top5",
        "kendall_tau": "kendall", "rps_model": "rps", "rps_baseline": "rps_uniforme",
    })[["ano", "gp", "top3", "top5", "kendall", "rps", "rps_uniforme"]]


def comparar(nome: str, tabela: pd.DataFrame) -> pd.DataFrame:
    """Compara a reprodução com os valores publicados."""
    linhas = []
    for (origem, ano), publicado in PUBLICADO.items():
        if origem != nome:
            continue
        medias = tabela[tabela["ano"] == ano].mean(numeric_only=True)
        for metrica, valor in publicado.items():
            linhas.append(dict(origem=nome, ano=ano, metrica=metrica, publicado=valor,
                               reproduzido=round(float(medias[metrica]), 4),
                               diferenca=round(float(medias[metrica]) - valor, 4)))
    return pd.DataFrame(linhas)


def main() -> None:
    leitor = argparse.ArgumentParser(description="Reproduz a avaliação antiga.")
    leitor.add_argument("qual", choices=["pipelines", "m0", "m0_publicado"])
    leitor.add_argument("--saida", default=str(RAIZ / "artifacts" / "etapa_0" / "legado"))
    args = leitor.parse_args()

    if args.qual == "pipelines":
        tabela = rodar_pipelines()
    else:
        tabela = rodar_m0(CODIGOS_QUE_VINHAM_DE_2025 if args.qual == "m0_publicado" else ())
    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)
    resumo = comparar(args.qual, tabela)
    tabela.to_csv(saida / f"{args.qual}_por_gp.csv", index=False)
    resumo.to_csv(saida / f"{args.qual}_comparacao.csv", index=False)
    print(resumo.to_string(index=False))


if __name__ == "__main__":
    main()
