# Dados · Como auditar uma previsão

[Início](../README.md) · [Notebook de conferência](../notebooks/02_data_sources.ipynb)

## Entradas e procedência

| Arquivo | Granularidade | Função |
| --- | --- | --- |
| `data/SeasonAAAA/*raceResults.csv` | Piloto por corrida | Seis arquivos de 2019–2024. Preservar todas as colocações e a capitalização original dos nomes |
| [corridas.csv](../data/etapa_0/corridas.csv) | Ano e rodada | Horários UTC, indicadores de reconstrução, links e datas de consulta |
| [casos_etapa_0.csv](../data/etapa_0/casos_etapa_0.csv) | Ocorrência | Valor original, verificação, tratamento, fonte e momento da decisão |
| [casos_chatgpt.csv](../data/etapa_0/casos_chatgpt.csv) | Caso da triagem inicial | Permite rastrear a lista preliminar. Não somar aos 165 tratamentos |
| [controle_por_gp.csv](../data/etapa_0/controle_por_gp.csv) | GP | Valores independentes de conferência. Não usar como preditores |

O catálogo anterior menciona [toUpperCase78](https://github.com/toUpperCase78/formula1-datasets) e [Kaggle](https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2020). A origem individual dos seis arquivos, a data de extração e os termos de reutilização ainda precisam de evidência. Usar os hashes de `entradas.json` para identificar a cópia efetivamente lida. Não inferir a coleta a partir da data de consulta de uma correção.

A FIA documenta o grid final. A Fórmula 1 fornece classificações, grids e notas. A Jolpica auxilia na conferência de calendário e divergências. Em conflito, preservar o CSV, registrar a fonte da decisão e distinguir o que já era conhecido no corte. OpenF1 é uma fonte a avaliar no P3, com pareamento de eventos de 2023–2024. Não usar telemetria, clima observado depois do corte nem incidentes do próprio GP como entrada.

## Dicionário de tabela_por_piloto_e_gp.csv

| Campos | Leitura e restrições |
| --- | --- |
| `ano`, `rodada`, `gp` | Ano e rodada identificam o evento. GP é o rótulo |
| `piloto`, `nome`, `numero`, `equipe` | Sigla completa a chave. Número auxilia a conciliação dentro da prova |
| `candidato_antes`, `candidato_depois`, `status_no_corte` | Filtrar pelo cenário antes de calcular N. Retiradas continuam auditáveis |
| `grid_csv`, `grid_publicado`, `largada_boxes`, `grid_modelo` | Distinguir valor bruto, publicação, largada dos boxes e ordem usada pelo modelo. Boxes ficam após o grid |
| `posicao_csv`, `status_csv`, `voltas_csv`, `voltas` | Resultado original e voltas tratadas. Disponíveis após a prova |
| `posicao_oficial`, `tem_posicao`, `alvo` | Na base, zero indica ausência numérica. No alvo e na tabela de previsões aparece S. Nunca interpretar zero como vitória |
| `status_resultado`, `dnf`, `entra_no_ritmo` | Resultado e indicador de abandono. Apenas posições sem DNF entram no ajuste de ritmo posterior |
| `casos`, `arquivo`, `fonte_do_caso` | Tipos de intervenção, arquivo de origem e evidências |
| `publicado_em_utc`, `consultado_em`, `reconstruido` | Publicação, consulta e reconstrução. Conferir o horário do evento em cortes_por_gp |

## Saídas e junções

- `cortes_por_gp.csv` contém uma linha por ano e rodada. Compare `corte_antes_utc` e `corte_depois_utc` com a publicação. A classificação de 2019–2021 usa início do dia quando falta a hora.
- `conciliacao_dos_casos.csv` admite várias ocorrências para o mesmo piloto. Verifique ano, GP e número antes de juntar. Agregue as ocorrências por participante para evitar multiplicar previsões.
- `resultados_por_gp.csv` usa cenário, referência, ano e rodada. Registra candidatos, S, métricas, cobertura e parâmetros aplicáveis. O [manual](etapa_0.md) descreve escala, meia-vida e multiplicador.
- `resultados_por_piloto.csv` acrescenta piloto à chave. Somar p1 até pN e p_s deve resultar em 1. Posições além de N podem ficar vazias. p_vitoria e p_podio já estão incluídos na distribuição. Não somar novamente.

## Exemplo de auditoria

Em 2024, rodada 21, localize ALB e STR. Confira `RETIRADO_ANTES` e `DNS` no arquivo de casos e a hora em `corridas.csv`. No cenário principal, a previsão do grid tem 19 linhas. STR aparece com S e ALB fica fora. Antes da classificação os dois continuam elegíveis. O arquivo `inspecao_2024.md`, gravado em cada execução, mostra o previsto e o oficial lado a lado.
