# Dados — fontes, contrato e dicionário

[Visão do projeto](projeto.md) · [Protocolo de previsão](protocolo.md)

Este documento descreve a organização acordada para os dados e as convenções da tabela de auditoria já em uso. As pastas `formula1-datasets/`, `openf1/` e `reference/` e o `manifest.json` já estão no lugar. Ainda falta a camada `processed/`; os caminhos e campos finais dela serão conferidos quando essa parte for implementada.

## 1. Organização acordada

~~~text
data/
├── formula1-datasets/   Season2019 a Season2025, nomes da fonte
├── openf1/              Dados da API, de 2023 a 2025, um arquivo por tipo e ano
├── reference/           Informações produzidas pelo projeto: horários e 105 correções
├── processed/           Tabela canônica tratada, única camada lida pelos novos modelos
└── manifest.json        Origem, data e impressão digital de cada arquivo baixado
~~~

| Camada | Regra |
| --- | --- |
| `formula1-datasets/` | Preservar os arquivos de [Formula1 Datasets](https://github.com/toUpperCase78/formula1-datasets) com os nomes da origem, organizados por temporada. Não editar valores brutos. |
| `openf1/` | Preservar os registros retornados pela API; consolidar por tipo de dado e ano, sem perder identificadores de reuniões, sessões e participantes, campos originais e evidências da coleta. |
| `reference/` | Horários, correções e demais informações produzidas ou conciliadas pelo projeto. Toda intervenção precisa identificar origem, valor observado e motivo. |
| `processed/` | Tabela canônica em CSV, uma linha por piloto e GP, com tratamento reproduzível e rastreável. Os modelos calculam suas features com o passado disponível no corte, não a partir de tabelas de features desatualizadas. |
| `manifest.json` | Inventário dos arquivos baixados, com uma linha para cada um: fonte, endereços, data, número de linhas e impressão digital (SHA-256, calculada com fim de linha LF). Registrar lacunas, sem inventar informações. |

As fontes de pequeno volume ficam versionadas para permitir a reprodução quando uma API externa mudar. A inclusão futura de telemetria volumosa exigirá outra política de armazenamento. Não duplicar a tabela tratada em formatos diferentes sem necessidade nem criar camadas intermediárias permanentes se o tratamento puder ser reproduzido rapidamente.

**Nenhum arquivo de dados é automaticamente elegível para uso no modelamento.** As restrições de [acesso às temporadas reservadas](registro_acesso_reservados.md) e de temporalidade do [protocolo](protocolo.md) valem também para a nova estrutura, para a coleta e para a geração da base.

## 2. Fontes e proveniência

| Fonte | Conteúdo e utilização |
| --- | --- |
| [Formula1 Datasets](https://github.com/toUpperCase78/formula1-datasets) | Histórico de resultados e outros registros por temporada, primeira fonte usada pelo projeto |
| [OpenF1](https://openf1.org/) | Informações obtidas por API sobre eventos e sessões, de 2023 em diante. Coleta refeita em 29/12/2026, de 2023 a 2025, e comparada com os CSVs. O site permite uso pessoal, de estudo e de pesquisa, sem fim comercial |
| FIA | Grid final, documentos e regulamentos oficiais |
| Fórmula 1 | Horários das sessões, classificações, grids e notas oficiais |

Em 29/12/2026, os 34 arquivos de 2019 a 2024 foram comparados com os da Formula1 Datasets: o conteúdo é igual, e só muda o fim de linha. No mesmo dia, os oito arquivos de 2025 foram trocados pelos da fonte, na versão de 19/12/2026 (commit `6800e53`), e [conferidos com a FIA](#conferência-de-2025). A fonte declara licença GPL-3.0; a data da extração original não foi registrada. O catálogo anterior também mencionava [Kaggle](https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2020), que nenhum arquivo atual usa. Os hashes de `entradas.json` identificam a cópia efetivamente lida em cada execução.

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
| Grid da Sprint | Bélgica inteira errada | Sem erro, mas falta São Paulo | Conferir antes de usar |
| Tempos de classificação | 19 erros de digitação, 5 deles na da Sprint | Sem erro nos 18 que a FIA permite conferir | OpenF1 |

- **O grid da Sprint da Bélgica na Formula1 Datasets traz a ordem de chegada da corrida de domingo.** A Sprint é no sábado: usar essa coluna levaria o resultado para dentro da previsão.
- Os erros continuam nos arquivos originais. Em `corrections.csv` entram só os que mudam o grid: Hülkenberg e as 22 largadas dos boxes do grid final da FIA.
- Lawson também largou dos boxes na Austrália, mas o aviso da FIA foi publicado às 14:07, seis minutos depois do grid final. Pela regra do corte, ele conta em 18º. Nas outras 23 corridas, a FIA não publicou nada entre o grid final e a largada.
- A hora do grid final é a da [lista de documentos da FIA](https://www.fia.com/documents/championships/fia-formula-one-world-championship-14/season/season-2025-2071). A hora impressa no documento pode ser até um minuto menor.
- Em 2025, o grid final saiu cerca de uma hora antes da largada. De 2022 a 2024, saía cerca de duas horas antes.
- O documento da FIA com o resultado da Áustria não tem texto legível. Nessa corrida, vale a concordância entre as duas fontes.

### Horários das sessões

Os horários de `race_times.csv` estão em UTC, com uma linha por GP de 2019 a 2025.

| Coluna | De onde vem |
| --- | --- |
| `classificacao_utc` e `largada_utc` | Página do GP no site oficial da Fórmula 1, com endereço em `url_horarios`, lida em 30/12/2026 |
| `grid_final_publicado_utc` | Hora em que a FIA publicou o grid final, com endereço em `url_grid` e data da consulta em `consultado_em` |

- De 2023 a 2025, os horários do site batem com os da OpenF1, menos a classificação da Austrália de 2023. Nela, a OpenF1 erra por uma hora: usa o fuso de domingo, já sem o horário de verão.
- Quando há atraso, o site nem sempre mostra a hora real. Em Singapura 2022, mostra; em Mônaco 2022, mostra a prevista, embora a largada tenha [atrasado mais de uma hora](https://www.formula1.com/en/latest/article/perez-wins-a-captivating-wet-dry-monaco-grand-prix-as-leclerc-falls-from.6yHJvJE5nHmj4X5loFpxnn). Isso não muda as previsões do cenário principal, porque o corte é a publicação do grid.

### Correções

`corrections.csv` guarda só o que muda a tabela. O que o CSV já traz certo, como um DNF com posição, fica de fora.

| Tipo | Linhas | O que corrige |
| --- | ---: | --- |
| `BOXES_NO_GRID` | 83 | O piloto largou dos boxes e fica atrás de todo o grid |
| `GRID_DIVERGENTE` | 9 | O CSV traz uma posição de largada diferente da oficial |
| `RETIRADO_ANTES` | 4 | O piloto saiu da prova antes do corte e não entra na previsão |
| `GRID_REVISADO_APOS_CORTE` | 4 | No Japão, em 2022, a FIA mudou o grid depois do corte; vale a primeira versão |
| `DNS` | 3 | O piloto não largou, e isso foi publicado entre o grid final e a largada; só pesa em um corte mais tarde |
| `ABANDONO_SEM_DNF` | 2 | O piloto abandonou, mas a página oficial só mostra voltas a menos |

São 105 ocorrências, 82 de 2019 a 2024 e 23 de 2025. Cada linha traz o valor original, a fonte e, quando importa para o corte, a hora da publicação.

### Arquivos lidos hoje

Os caminhos abaixo são os que o código lê hoje. Não indicam que todas as temporadas existentes nesses diretórios foram autorizadas.

| Arquivo de origem | Granularidade | Função |
| --- | --- | --- |
| `data/formula1-datasets/SeasonAAAA/*raceResults.csv` | Piloto por corrida | Seis arquivos lidos entre 2019–2024; preservar colocações e capitalização |
| `data/reference/race_times.csv` | Ano e rodada, com 2025 | Horários UTC, documento do grid final, endereços e data de consulta |
| `data/reference/corrections.csv` | Ocorrência, com 2025 | Valor original, verificação, tratamento, fonte e momento da decisão |
| `tests/fixtures/expected_values_by_race.csv` | GP | Referências independentes de conferência, lidas só pelos testes; nunca usar como preditor |

As linhas de 2025 das tabelas de referência ficam de fora enquanto o ano estiver bloqueado.

## 3. Chaves e convenções

O evento é identificado por `ano` e `rodada`. A sigla de piloto completa a chave de uma linha da tabela de auditoria. Nome e número ajudam a conciliar participantes entre fontes, mas o número isolado não é identificador universal do piloto. O nome do GP é rótulo, não chave primária.

O conjunto de candidatos depende do instante da previsão. Uma linha presente na base de auditoria pode não ser elegível em determinado cenário. Antes de prever, filtrar o cenário e calcular N com os candidatos elegíveis. Resultados são conhecidos posteriormente e servem à avaliação e à atualização do histórico; nunca são entradas da mesma prova.

- **S:** ausência de posição oficial numérica. O zero da tabela tratada original representa essa ausência; não é vitória.
- **DNF:** abandono após largar; pode existir mesmo com uma posição oficial.
- **DNS:** não largou; se ainda era elegível no corte, continua na avaliação.
- **DSQ:** desclassificado; respeitar a classificação oficial e a elegibilidade no corte.

## 4. Dicionário da tabela por piloto e GP

A tabela `tabela_por_piloto_e_gp.csv`, gerada a cada execução, contém os campos abaixo. Eles documentam a semântica a preservar na evolução da camada processada; nomes, tipos e schema final serão verificados quando ela for criada. Informações posteriores à prova podem existir na tabela tratada para avaliação, mas devem ser excluídas das entradas da previsão do próprio GP.

### Identificação

| Coluna | Significado |
| --- | --- |
| `ano` | Ano da temporada |
| `rodada` | Número da rodada na temporada |
| `gp` | Nome do Grande Prêmio |
| `piloto` | Código de três letras do piloto, parte da chave da linha |
| `nome` | Nome do piloto; auxilia leitura e conciliação |
| `numero` | Número utilizado pelo piloto, útil na conciliação dentro da prova |
| `equipe` | Equipe associada ao piloto no GP; não substituir pela equipe de uma temporada futura |

### Elegibilidade e grid

| Coluna | Significado |
| --- | --- |
| `candidato_antes` | Elegibilidade no cenário anterior à classificação |
| `candidato_depois` | Elegibilidade no cenário após o grid final |
| `status_no_corte` | Situação conhecida do participante no corte |
| `grid_csv` | Posição do grid no CSV de origem |
| `grid_publicado` | Posição conforme publicação de referência |
| `largada_boxes` | Indicador de largada do pit lane |
| `grid_modelo` | Ordem tratada usada pelo modelo; largadas dos boxes após o grid |

Esses campos exigem verificação de disponibilidade. O grid não pode entrar no cenário anterior à classificação para a própria corrida. Uma retirada conhecida exclui o piloto no corte posterior, mantendo a linha disponível para auditoria de outros cenários.

### Resultado e alvo

| Coluna | Significado |
| --- | --- |
| `posicao_csv` | Posição original no CSV, sem reinterpretação |
| `status_csv` | Status original do resultado |
| `voltas_csv` | Voltas registradas originalmente |
| `voltas` | Voltas tratadas após a conciliação |
| `posicao_oficial` | Posição oficial numérica, ou zero quando ausente na implementação inicial |
| `tem_posicao` | Indicador de existência de posição numérica |
| `alvo` | Posição oficial ou S, desfecho usado na avaliação |
| `status_resultado` | Status tratado do resultado |
| `dnf` | Indicador de abandono após a largada |
| `entra_no_ritmo` | Elegibilidade para ajustar o ritmo de provas futuras; hoje exige posição e ausência de DNF |

Todos os campos desse grupo descrevem o resultado conhecido após a prova. A tabela deve permitir separar logicamente o alvo e os campos de auditoria das informações fornecidas ao modelo. Não usar status, voltas, classificação final ou incidentes da corrida a prever como features.

### Auditoria e procedência

| Coluna | Significado |
| --- | --- |
| `casos` | Tipos de intervenção aplicados à linha |
| `arquivo` | Arquivo de origem |
| `fonte_do_caso` | Evidência da intervenção |
| `publicado_em_utc` | Data e horário UTC de publicação da informação |
| `consultado_em` | Data de consulta à fonte |
| `reconstruido` | Indicador de horário ou informação reconstruída |

Comparar esses horários com os do arquivo de cortes, não tratar campos de auditoria como preditores automaticamente.

## 5. Saídas da avaliação

| Arquivo | Granularidade e uso |
| --- | --- |
| `cortes_por_gp.csv` | Uma linha por ano e rodada; `corte_antes_utc` e `corte_depois_utc` |
| `conciliacao_dos_casos.csv` | Uma linha por correção, com o efeito dela na tabela |
| `resultados_por_gp.csv` | Cenário, referência, ano e rodada; candidatos, S, métricas, cobertura e parâmetros aplicáveis |
| `resultados_por_piloto.csv` | Acrescenta piloto à chave anterior; distribuição prevista e resultado |
| `resumo_por_temporada.csv` | Métricas agregadas por temporada e no total |
| `entradas.json` e `manifest.json` | Identificação da execução e de suas entradas |
| `relatorio.md` e `inspecao_2024.md` | Resumos e inspeção das previsões e do oficial lado a lado |

Cada tabela é gravada em CSV e também em Parquet, com o mesmo nome.

Ao juntar as ocorrências com a tabela de previsões, verificar ano, GP e número/código do piloto; `conciliacao_dos_casos.csv` não traz a rodada. Agregar os casos por participante para evitar multiplicar linhas de previsão.

Em `resultados_por_piloto.csv`, as colunas `p1` até `pN` representam probabilidades individuais das posições, enquanto `p_s` indica S. A soma das N posições e S deve ser 1, dentro da tolerância numérica. Colunas de posições acima de N podem ficar vazias. `p_vitoria` e `p_podio` são probabilidades derivadas da mesma distribuição e não devem ser somadas novamente. As convenções de agregação estão no [protocolo](protocolo.md#4-métricas-da-corrida).

### Exemplo de auditoria

Na rodada 21 de 2024, ALB e STR estavam entre os candidatos antes da classificação. No cenário após grid, a retirada conhecida de ALB o exclui e STR permanece elegível, com resultado S. A previsão desse cenário tem 19 linhas. A retirada de ALB está em `corrections.csv` como `RETIRADO_ANTES`; confrontar seu horário com `race_times.csv` e `cortes_por_gp.csv`. O DNS de STR aconteceu depois do corte e já vem no CSV. Esse exemplo ilustra por que a elegibilidade no corte é diferente do resultado observado.

## 6. Qualidade, disponibilidade e limites

- O corte da Grã-Bretanha de 2021 é o único reconstruído: uma hora antes da volta de apresentação, porque a FIA não lista o grid final desse GP. A reconstrução deve continuar marcada. A avaliação histórica registra a sensibilidade a essa limitação.
- Entre 2020 e 2022, onze largadas dos boxes surgiram só depois do grid final, como a de Pérez no Bahrein em 2021. Pela regra do corte, esses pilotos contam na posição do grid, e os casos não entram em `corrections.csv`.
- Os rótulos DNF, DNS e DSQ devem ser auditados antes de criar modelos individuais de risco. Um DNF classificado não deve virar S.
- Preservar as chaves de evento, sessão e participante ao consolidar OpenF1 e manter diferenciação entre corrida, Sprint, treinos e classificações. Não usar medições, clima observado ou incidentes posteriores ao corte.
- Verificar duplicatas, tipos, nulidade, fusos, junções, cobertura, normalização de probabilidades, disponibilidade temporal e conciliação de casos. Registrar as exclusões.
- Toda coleta registra data, endereços e lacunas em `manifest.json`. Qualquer informação indisponível ou com procedência incerta deve permanecer sinalizada.
- Não atualizar o notebook de fontes como se a nova camada estivesse pronta. O [notebook 02](../notebooks/02_data_sources.ipynb) já usa os caminhos novos, mas o conteúdo permanece na versão anterior até que o schema final seja conferido.

O carregador e os testes já usam as pastas novas. A atualização da base e a tabela tratada serão feitas junto do código, preservando os controles e a separação temporal.
