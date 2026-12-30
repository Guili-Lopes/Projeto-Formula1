# Dados — fontes, contrato e dicionário

[Visão do projeto](projeto.md) · [Protocolo de previsão](protocolo.md)

Este documento mostra de onde vêm os dados, como eles são tratados e o que significa cada coluna da tabela única, em `data/processed/`. Ela é a única base que os modelos leem.

## 1. Organização

~~~text
data/
├── formula1-datasets/   Season2019 a Season2025, nomes da fonte, e a licença dela
├── openf1/              Dados da API, de 2023 a 2025, um arquivo por tipo e ano
├── reference/           Informações reunidas pelo projeto: horários, classificação oficial e 108 correções
├── processed/           Tabela única por piloto e GP, a única lida pelos modelos
└── manifest.json        Origem, data e impressão digital de cada arquivo baixado
~~~

| Camada | Regra |
| --- | --- |
| `formula1-datasets/` | Preservar os arquivos de [Formula1 Datasets](https://github.com/toUpperCase78/formula1-datasets) com os nomes da origem, organizados por temporada. Não editar valores brutos. |
| `openf1/` | Preservar os registros retornados pela API; consolidar por tipo de dado e ano, sem perder identificadores de reuniões, sessões e participantes, campos originais e evidências da coleta. |
| `reference/` | Horários, classificação oficial, correções e demais informações reunidas ou conciliadas pelo projeto. Toda intervenção precisa identificar origem, valor observado e motivo. |
| `processed/` | Tabela única em CSV, com uma linha por piloto e GP, refeita por um comando a partir das outras pastas. De 2019 a 2024, em `race_table.csv`; 2025, em `race_table_2025.csv`. Não editar à mão. Os modelos calculam suas features com o passado disponível no corte. |
| `manifest.json` | Inventário dos arquivos baixados, com uma linha para cada um: fonte, endereços, data, número de linhas e impressão digital (SHA-256, calculada com fim de linha LF). Registrar lacunas, sem inventar informações. |

As fontes de pequeno volume ficam versionadas para permitir a reprodução quando uma API externa mudar. A inclusão futura de telemetria volumosa exigirá outra política de armazenamento. Não duplicar a tabela tratada em formatos diferentes sem necessidade nem criar camadas intermediárias permanentes se o tratamento puder ser reproduzido rapidamente.

**Nenhum arquivo de dados é automaticamente elegível para uso no modelamento.** As restrições de [acesso às temporadas reservadas](registro_acesso_reservados.md) e de temporalidade do [protocolo](protocolo.md) valem também para a coleta e para a montagem da tabela.

## 2. Fontes e proveniência

| Fonte | Conteúdo e utilização |
| --- | --- |
| [Formula1 Datasets](https://github.com/toUpperCase78/formula1-datasets) | Histórico de resultados e outros registros por temporada, primeira fonte usada pelo projeto |
| [OpenF1](https://openf1.org/) | Informações obtidas por API sobre eventos e sessões, de 2023 em diante. Coleta refeita em 29/12/2026, de 2023 a 2025, e comparada com os CSVs. O site permite uso pessoal, de estudo e de pesquisa, sem fim comercial |
| FIA | Grid final, documentos e regulamentos oficiais |
| Fórmula 1 | Horários das sessões, classificações, grids e notas oficiais |

Em 29/12/2026, os 34 arquivos de 2019 a 2024 foram comparados com os da Formula1 Datasets: o conteúdo é igual, e só muda o fim de linha. No mesmo dia, os oito arquivos de 2025 foram trocados pelos da fonte, na versão de 19/12/2026 (commit `6800e53`), e [conferidos com a FIA](#conferência-de-2025). A fonte usa a licença GPL-3.0, e uma cópia fica junto dos arquivos, em [`LICENSE.md`](../data/formula1-datasets/LICENSE.md). A data da extração original não foi registrada. O catálogo anterior também mencionava [Kaggle](https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2020), que nenhum arquivo atual usa. Os hashes de `entradas.json` identificam a cópia efetivamente lida em cada execução.

Em caso de divergência, conservar o valor original, registrar a decisão e sua evidência, indicar a diferença entre horário do evento, publicação e consulta, e distinguir o que já era conhecido no corte. Consulta posterior não prova disponibilidade prévia. A cobertura da OpenF1 usada no P3 deve ser medida após conciliação dos eventos e não pressuposta. Preservar sessões distintas: o arquivo histórico `sprintQualifyingResults.csv`, por exemplo, tem semântica diferente conforme o ano (resultado da Sprint em 2021, classificação para a Sprint em 2024); o tratamento não deve presumir que o nome define a mesma sessão em toda temporada.

### Arquivos da OpenF1

Cada temporada tem seis arquivos em `data/openf1/<ano>/`, com todas as sessões: testes de pré-temporada, treinos, classificações, Sprint e corrida. Os valores ficam como a API devolve; só as linhas são agrupadas por sessão.

| Arquivo | Uma linha representa | Chave |
| --- | --- | --- |
| `meetings.csv` | Evento do calendário | `meeting_key` |
| `sessions.csv` | Sessão de um evento | `session_key` |
| `drivers.csv` | Piloto inscrito em uma sessão | `session_key` e `driver_number` |
| `session_result.csv` | Resultado de um piloto em uma sessão | `session_key` e `driver_number` |
| `starting_grid.csv` | Posição de um piloto no grid | `session_key` e `driver_number` |
| `race_control.csv` | Mensagem da direção de prova | `session_key` e `date`, sem garantia de ser única |

- O grid fica na sessão que o define: o da corrida, em `Qualifying`; o da Sprint, em `Sprint Qualifying`.
- Nas classificações, `duration` e `gap_to_leader` são listas com Q1, Q2 e Q3.
- Eventos cancelados continuam na lista, com `is_cancelled` verdadeiro, como a Emilia-Romagna de 2023.
- A API não tem o grid da Sprint de São Paulo de 2025. A lacuna está marcada em `manifest.json`.

Para baixar de novo:

~~~bash
python -m src.f1_prediction.data.openf1 2023 2024 2025
~~~

O comando para com erro, sem gravar o ano, se vier sessão sem resultado, piloto repetido ou linha de outra temporada. O download de 2026 é recusado enquanto o ano não estiver no [registro de acesso](registro_acesso_reservados.md).

### Conferência de 2025

Em 29/12/2026, as duas fontes foram comparadas linha a linha, e as diferenças foram levadas aos documentos da FIA. Nenhuma previsão ou métrica de 2025 foi calculada.

| Dado | Formula1 Datasets | OpenF1 | O que vale |
| --- | --- | --- | --- |
| Grid da corrida | 1 erro em 479 linhas: Hülkenberg no Brasil, com o grid e as voltas trocados | 17 erros, em seis corridas com largada dos boxes | Formula1 Datasets, com as correções |
| Resultado da corrida | Só voltas: Hülkenberg no Brasil e Sainz em Singapura | Hadjar na Austrália como DNS; a FIA registra DNF | Formula1 Datasets |
| Resultado da Sprint | Sem erro | 4 erros em São Paulo, sem a punição de Lawson | Formula1 Datasets |
| Grid da Sprint | Bélgica inteira errada | Sem erro, mas falta São Paulo | Nenhum: a coluna não entra na tabela |
| Tempos de classificação | 19 erros de digitação, 5 deles na da Sprint | Sem erro nos 18 que a FIA permite conferir | [Página oficial](#classificação-oficial), igual à OpenF1 |

- **O grid da Sprint da Bélgica na Formula1 Datasets traz a ordem de chegada da corrida de domingo.** A Sprint é no sábado: usar essa coluna levaria o resultado para dentro da previsão.
- Os erros continuam nos arquivos originais. Em `corrections.csv` entram só os que mudam a tabela: Hülkenberg, as 22 largadas dos boxes do grid final da FIA e a retirada de Stroll na Espanha.
- Lawson também largou dos boxes na Austrália, mas o aviso da FIA foi publicado às 14:07, seis minutos depois do grid final. Pela regra do corte, ele conta em 18º. Nas outras 23 corridas, a FIA não publicou nada entre o grid final e a largada.
- A hora do grid final é a da [lista de documentos da FIA](https://www.fia.com/documents/championships/fia-formula-one-world-championship-14/season/season-2025-2071). A hora impressa no documento pode ser até um minuto menor.
- Em 2025, o grid final saiu cerca de uma hora antes da largada. De 2022 a 2024, saía cerca de duas horas antes.
- O documento da FIA com o resultado da Áustria não tem texto legível. Nessa corrida, vale a concordância entre as duas fontes.

### Horários das sessões

`race_times.csv` tem uma linha por GP, de 2019 a 2025, com os horários em UTC. A coluna `circuito` traz a pista: dois GPs podem usar a mesma, como Áustria e Estíria.

| Coluna | De onde vem |
| --- | --- |
| `classificacao_utc` e `largada_utc` | Página do GP no site oficial da Fórmula 1, com endereço em `url_horarios`, lida em 30/12/2026 |
| `grid_final_publicado_utc` | Hora em que a FIA publicou o grid final, com endereço em `url_grid` e data da consulta em `consultado_em` |

- De 2023 a 2025, os horários do site batem com os da OpenF1, menos a classificação da Austrália de 2023. Nela, a OpenF1 erra por uma hora: usa o fuso de domingo, já sem o horário de verão.
- Quando há atraso, o site nem sempre mostra a hora real. Em Singapura 2022, mostra; em Mônaco 2022, mostra a prevista, embora a largada tenha [atrasado mais de uma hora](https://www.formula1.com/en/latest/article/perez-wins-a-captivating-wet-dry-monaco-grand-prix-as-leclerc-falls-from.6yHJvJE5nHmj4X5loFpxnn). Isso não muda as previsões do cenário principal, porque o corte é a publicação do grid.

### Classificação oficial

`qualifying_results.csv` traz a posição e os tempos de Q1, Q2 e Q3 de cada piloto, de 2019 a 2025. Os valores foram copiados das páginas da Fórmula 1 em 30/12/2026; o endereço de cada GP está em `url_classificacao`, no `race_times.csv`.

- A Formula1 Datasets só tem a classificação de 2022 em diante e traz 36 tempos com erro de digitação. De 2023 a 2025, todos os tempos da página oficial são iguais aos da OpenF1.
- Quando não há posição numérica, fica o código da página: `NC`, `DQ` ou `RT`. No lugar de um tempo, `DNF` e `DNS` indicam que o piloto não marcou volta naquela fase.
- São 3.033 linhas. Em seis casos, o piloto correu sem ter linha ali: não participou da classificação ou, como Ocon em Miami 2022, falta na página.

### Correções

`corrections.csv` guarda só o que muda a tabela. O que o CSV já traz certo, como um DNF com posição, fica de fora.

| Tipo | Linhas | O que corrige |
| --- | ---: | --- |
| `BOXES_NO_GRID` | 83 | O piloto largou dos boxes e fica atrás de todo o grid |
| `GRID_DIVERGENTE` | 9 | O CSV traz uma posição de largada diferente da oficial |
| `RETIRADO_ANTES` | 5 | O piloto saiu da prova antes do corte e não entra na previsão |
| `GRID_REVISADO_APOS_CORTE` | 4 | No Japão, em 2022, a FIA mudou o grid depois do corte; vale a primeira versão |
| `DNS` | 3 | O piloto não largou, e isso foi publicado entre o grid final e a largada; só pesa em um corte mais tarde |
| `EQUIPE_DIVERGENTE` | 2 | O CSV traz a equipe errada: Russell na Itália e Räikkönen no Japão, em 2019 |
| `ABANDONO_SEM_DNF` | 2 | O piloto abandonou, mas a página oficial só mostra voltas a menos |

São 108 ocorrências, 84 de 2019 a 2024 e 24 de 2025. Cada linha traz o valor original, a fonte e, quando importa para o corte, a hora da publicação. Stroll, na Espanha de 2025, se classificou, foi retirado antes do grid final e nem aparece no resultado do CSV; a linha dele nasce da correção.

### Montagem da tabela

~~~bash
python -m src.f1_prediction.data.build_race_table
~~~

O comando lê os arquivos abaixo, aplica as correções e grava os dois arquivos de `data/processed/`. Só é preciso rodar de novo se algum deles mudar.

| Arquivo de origem | Uma linha representa | O que vai para a tabela |
| --- | --- | --- |
| `formula1-datasets/SeasonAAAA/*raceResults.csv` | Piloto na corrida | Equipe, grid, posição, status e pontos |
| `formula1-datasets/SeasonAAAA/*sprint*Results.csv` | Piloto na Sprint | Posição e pontos. O nome muda: `sprintQualifyingResults` em 2021, `sprintRaceResults` em 2022 e `sprintResults` de 2023 em diante |
| `reference/qualifying_results.csv` | Piloto na classificação | Posição e tempos |
| `reference/race_times.csv` | GP | Rodada, circuito e o corte de cada GP |
| `reference/corrections.csv` | Correção | O valor certo, com a fonte |

A OpenF1 ainda não entra na tabela: serve para conferir os horários, os tempos de classificação e a Sprint. Os controles de `tests/fixtures/expected_values_by_race.csv` são lidos só pelos testes; nunca usar como preditor.

A montagem para com erro se houver piloto repetido, linha sem posição e sem status, posição com falha ou repetição, candidato sem grid, piloto sem linha na corrida ou correção que não bate com o valor original.

**2025 é montado, mas continua bloqueado.** `carregar_tabela` recusa o arquivo de 2025 enquanto o ano não estiver no [registro de acesso](registro_acesso_reservados.md). Montar e conferir os dados não é prever nem medir.

Conferências da tabela, em 30/12/2026:

- Corrida e Sprint somadas dão os pontos oficiais de todos os pilotos e equipes, de 2019 a 2025. A exceção é a Racing Point de 2020, com 210 pontos na pista e 195 no campeonato, por uma punição de 15.
- A equipe é a mesma da página oficial da classificação nas 3.033 linhas dela.
- De 2023 a 2025, os tempos de classificação são iguais aos da OpenF1, e a Sprint também, menos a de São Paulo de 2025, em que falta à OpenF1 a punição de Lawson.
- As Sprints de 2021 e 2022 foram comparadas com a página oficial, sem diferença de posição ou de pontos.

## 3. Chaves e convenções

O evento é identificado por `ano` e `rodada`, e a sigla do piloto completa a chave da linha. Na montagem, as fontes são ligadas por ano, GP e sigla. O número do carro não serve de ligação: o CSV da Sprint da Áustria de 2022 repete o de Albon na linha de Tsunoda.

O conjunto de candidatos depende do instante da previsão. Antes da classificação, contam todas as linhas do GP; depois do grid, só as que têm `elegivel` verdadeiro. Calcular N com os candidatos do cenário. Resultados são conhecidos posteriormente e servem à avaliação e à atualização do histórico; nunca são entradas da mesma prova.

- **S:** ausência de posição oficial numérica. Na tabela, `posicao` fica vazia.
- **DNF:** abandono após largar; pode existir mesmo com uma posição oficial.
- **DNS:** não largou; se ainda era elegível no corte, continua na avaliação.
- **DSQ:** desclassificado; respeitar a classificação oficial e a elegibilidade no corte.

## 4. Dicionário da tabela única

`race_table.csv` tem 2.559 linhas, de 128 GPs entre 2019 e 2024. `race_table_2025.csv` tem 480 linhas, de 24 GPs, com as mesmas 19 colunas.

### Identificação

| Coluna | Significado |
| --- | --- |
| `ano`, `rodada` | Temporada e número da rodada; juntos, identificam o GP |
| `gp` | Nome do GP, sempre com a mesma grafia |
| `circuito` | Pista. São 32; GPs diferentes podem usar a mesma, e o Bahrein tem dois traçados |
| `piloto` | Sigla de três letras, que completa a chave da linha |
| `equipe` | Nome da equipe naquele ano, sem patrocinador nem motor |
| `equipe_2025` | Nome da mesma equipe em 2025, para seguir quem mudou: Toro Rosso, AlphaTauri e RB são a Racing Bulls; Racing Point, a Aston Martin; Renault, a Alpine; Alfa Romeo, a Kick Sauber |

### Antes da largada

| Coluna | Significado |
| --- | --- |
| `elegivel` | Falso para quem foi retirado antes do corte; esse piloto não entra na previsão depois do grid |
| `posicao_classificacao` | Posição na classificação, sem contar punições de grid. Vazia quando a página oficial não dá número |
| `q1`, `q2`, `q3` | Melhor volta de cada fase, em segundos. Vazio quer dizer que o piloto não participou ou não marcou tempo; nunca trocar por zero |
| `posicao_sprint`, `pontos_sprint` | Resultado da Sprint. Os dois vazios: não houve Sprint ou o piloto não correu |
| `grid` | Posição de largada usada pelo modelo. Quem larga dos boxes fica atrás de todo o grid, e dois nos boxes empatam |
| `largada_boxes` | Verdadeiro para quem larga dos boxes |

**Nem tudo desse grupo existe antes da classificação.** O grid, os boxes e a própria classificação só servem ao cenário depois do grid. Na Sprint, depende do ano: em 2024 e 2025 ela vem antes da classificação; de 2021 a 2023, depois. Em 2021 e 2022, era a Sprint que formava o grid da corrida.

### Depois da corrida

| Coluna | Significado |
| --- | --- |
| `posicao` | Posição oficial. Vazia é o S do protocolo |
| `status` | `TERMINOU`, `DNF`, `DNS` ou `DSQ`. Um `DNF` pode ter posição |
| `pontos` | Pontos da corrida, com o da volta mais rápida quando havia, sem os da Sprint |

Essas três colunas só servem para avaliar e para compor o histórico das provas seguintes; nunca entram na previsão do próprio GP. No ajuste de ritmo, ficam fora os pilotos sem posição e os que abandonaram.

Os valores originais, as fontes e as horas de publicação ficam em `corrections.csv` e em `race_times.csv`, não na tabela.

## 5. Saídas da avaliação

| Arquivo | Granularidade e uso |
| --- | --- |
| `resultados_por_gp.csv` | Cenário, previsão, ano e rodada; candidatos, S, métricas, cobertura e parâmetros aplicáveis. A coluna `referencia` traz a previsão: `uniforme` (todos iguais), `media_5`, `grid` ou `pl_global` (o primeiro modelo). Os parâmetros são `peso_posicao` e `peso_logaritmo`, na média das cinco e no grid; `meia_vida` e `multiplicador`, no Plackett–Luce; e `taxa_s`, em todas |
| `resultados_por_piloto.csv` | Acrescenta piloto à chave anterior; distribuição prevista e resultado |
| `resumo_por_temporada.csv` | Métricas agregadas por temporada e no total |
| `comparacoes.csv` | Cenário, modelo, adversário e métrica; médias dos dois, ganho do modelo com intervalo de 95%, GPs em que ele foi melhor, ganho por temporada e `decisao` (`vence_rps`, `vence_vitoria` ou `nao_vence`). `oficial` é falso no cenário em que o modelo não disputa |
| `calibracao.csv` | Cenário, previsão, evento e faixa de chance; casos, chance média dita (`previsto`) e frequência real (`observado`) |
| `entradas.json` e `manifest.json` | Identificação da execução, da tabela lida e do código, por impressão digital |
| `relatorio.md` e `inspecao_2024.md` | Resumos e inspeção das previsões e do oficial lado a lado |

Cada tabela é gravada em CSV e também em Parquet, com o mesmo nome.

Em `resultados_por_piloto.csv`, as colunas `p1` até `pN` representam probabilidades individuais das posições, enquanto `p_s` indica S. A soma das N posições e S deve ser 1, dentro da tolerância numérica. Colunas de posições acima de N podem ficar vazias. `p_vitoria` e `p_podio` são probabilidades derivadas da mesma distribuição e não devem ser somadas novamente. As convenções de agregação estão no [protocolo](protocolo.md#4-métricas-da-corrida).

### Exemplo de auditoria

Na rodada 21 de 2024, ALB e STR estavam entre os candidatos antes da classificação. No cenário após grid, a retirada conhecida de ALB o exclui e STR permanece elegível, com resultado S. A previsão desse cenário tem 19 linhas. A retirada de ALB está em `corrections.csv` como `RETIRADO_ANTES`; confrontar seu horário com o do grid final, em `race_times.csv`. O DNS de STR aconteceu depois do corte e já vem no CSV. Esse exemplo ilustra por que a elegibilidade no corte é diferente do resultado observado.

## 6. Qualidade, disponibilidade e limites

- O corte da Grã-Bretanha de 2021 é o único reconstruído: uma hora antes da volta de apresentação, porque a FIA não lista o grid final desse GP. Por isso, `grid_final_publicado_utc` fica vazio em `race_times.csv`. A avaliação histórica registra a sensibilidade a essa limitação.
- Entre 2020 e 2022, onze largadas dos boxes surgiram só depois do grid final, como a de Pérez no Bahrein em 2021. Pela regra do corte, esses pilotos contam na posição do grid, e os casos não entram em `corrections.csv`.
- Os rótulos DNF, DNS e DSQ devem ser auditados antes de criar modelos individuais de risco. Um DNF classificado não deve virar S.
- Preservar as chaves de evento, sessão e participante ao consolidar OpenF1 e manter diferenciação entre corrida, Sprint, treinos e classificações. Não usar medições, clima observado ou incidentes posteriores ao corte.
- Verificar duplicatas, tipos, nulidade, fusos, junções, cobertura, normalização de probabilidades, disponibilidade temporal e conciliação de casos. Registrar as exclusões.
- Toda coleta registra data, endereços e lacunas em `manifest.json`. Qualquer informação indisponível ou com procedência incerta deve permanecer sinalizada.
- O [notebook 02](../notebooks/02_data_sources.ipynb) apresenta as fontes e ainda não explica a tabela única.
