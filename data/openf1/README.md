# Camada de dados OpenF1

Esta pasta é a **única origem de dados OpenF1** do projeto. Nenhum modelo chama
a API diretamente: só o sincronizador, em `src/f1_prediction/data/openf1/sync.py`, faz isso.

```
OpenF1 API ──► sincronizador central ──► raw/<ano>/ ──► processed/
                (src.f1_prediction.data.openf1.sync)                     ▲
                                                           └── manifests/
```

## Cobertura

Os arquivos vão de 2023 a 2025. A OpenF1 começa em 2023. Para as temporadas
anteriores, use os CSVs de `data/formula1-datasets/Season<ano>/`.

**Temporadas reservadas.** 2025 só serve para conferir o modelo depois que as
escolhas forem congeladas. 2026 é o teste final: não baixe nem abra os
resultados desse ano antes disso.

## Estrutura

```
data/openf1/
├── raw/
│   └── <ano>/<endpoint>/<endpoint>_<chave>.csv   # como veio da API
├── processed/
│   └── <tabela>/<tabela>_<ano>.parquet (+ .csv)  # tabelas padronizadas
├── manifests/
│   └── sync_<ano>.json                           # relatório de cada sincronização
└── README.md
```

Tabelas que existem hoje: `meetings`, `sessions`, `drivers`, `race_results`,
`starting_grid`, `race_control` e `race_control_summary` (SC, VSC e bandeiras).
O sincronizador também cria `sprint_results`, `qualifying_results`, `weather`,
`pit`, `stints`, `laps`, `position`, `intervals`, `championship_drivers` e
`championship_teams`, quando os dados brutos existirem.

`race_results` guarda os campos de status da API: posição oficial,
`classified`, `dnf`, `dns`, `dsq`, `number_of_laps`, `gap_to_leader`, `points`,
sigla do piloto e equipe.

`race_context_2023_2025.csv` tem uma linha por corrida, com grid, abandonos e
eventos da direção de prova. Abandonos e eventos só são conhecidos depois da
corrida e não podem entrar na previsão dela.

## Como sincronizar

```bash
# Sincronização completa de um intervalo (precisa de rede)
python -m src.f1_prediction.data.openf1.sync --start-year 2023 --end-year 2024 --profile core

# Perfil full (acrescenta laps, position e intervals, que têm alto volume)
python -m src.f1_prediction.data.openf1.sync --start-year 2024 --end-year 2024 --profile full

# Baixar somente o que falta
python -m src.f1_prediction.data.openf1.sync --start-year 2023 --end-year 2024 --incremental

# Baixar tudo de novo
python -m src.f1_prediction.data.openf1.sync --start-year 2024 --end-year 2024 --force-refresh

# Refazer as tabelas com os arquivos locais, sem rede
python -m src.f1_prediction.data.openf1.sync --start-year 2023 --end-year 2024 --from-local-cache

# Refazer também a tabela de contexto das corridas
python -m src.f1_prediction.data.openf1.sync --start-year 2023 --end-year 2024 --from-local-cache --rebuild-context
```

Perfis: `core` = drivers, session_result, starting_grid, race_control,
weather, pit, stints e classificações de campeonato; `full` = core + laps,
position, intervals. Endpoints de altíssimo volume (car_data, location,
team_radio) ainda não são expostos pelo cliente e estão registrados nos
manifests como `unsupported_endpoints`.

## Manifests

Cada execução grava `manifests/sync_<ano>.json` com: data/hora, modo
(online/offline), perfil, endpoints consultados, registros por endpoint,
corridas encontradas × com resultado, arquivos criados/atualizados/reutilizados,
respostas vazias, erros e o **status da temporada** (`completo`/`parcial`).
Uma temporada em andamento fica `parcial` e pode ser atualizada com
`--incremental`.

## Modo offline

Com `OPENF1_OFFLINE=1`, qualquer chamada à API é bloqueada no cliente
(`src/f1_prediction/data/openf1/client.py`) e registrada em log. Os testes rodam sempre assim.
