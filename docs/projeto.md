# Projeto Formula 1 — da previsão de corrida à disputa pelo título

[README](../README.md) · [Protocolo de previsão](protocolo.md) · [Dados e dicionário](dados.md) · [Referências bibliográficas](../artigos/)

## 1. O propósito

A Fórmula 1 é um problema de previsão particularmente interessante: o resultado depende da competitividade dos pilotos e das equipes, das características do circuito e de circunstâncias que não podem ser conhecidas com antecedência. Mesmo uma excelente previsão precisa admitir incerteza.

Este projeto pessoal de pesquisa e desenvolvimento busca construir o melhor modelo possível, dentro das evidências disponíveis, para **prever de forma confiável a classificação de cada Grande Prêmio de Fórmula 1 e, a partir dela, atualizar as chances de título mundial de pilotos e construtores ao longo da temporada**.

A pergunta que orienta o trabalho é: com que precisão podemos prever a ordem de chegada utilizando apenas informações que estariam disponíveis antes da largada? E como converter essas previsões em uma projeção da classificação final do campeonato a cada GP?

O produto da pesquisa é o modelo validado. As comparações de algoritmos, fontes e variáveis são meios para melhorá-lo, não um fim em si mesmas. Nenhum método tem lugar garantido na solução final: sua inclusão depende dos resultados obtidos sob o mesmo protocolo.

## 2. O que o modelo deve entregar

| Previsão de corrida | Projeção de campeonato |
| --- | --- |
| Probabilidade de cada piloto terminar em cada posição ou ficar sem posição oficial | Probabilidade de cada piloto e construtor conquistar o título |
| Classificação prevista, obtida pela posição esperada | Distribuição das posições e dos pontos ao fim da temporada |
| Chances de vitória, pódio, Top-5 e Top-10 | Evolução das chances de título à medida que os resultados se tornam conhecidos |
| Medidas de incerteza e de calibração | Cenários coerentes para as corridas restantes |

Essas entregas são objetivos de desenvolvimento, não funcionalidades já disponíveis. A avaliação das corridas é a primeira prioridade. A extensão para campeonato será construída e validada posteriormente.

Por exemplo, um piloto pode ter a maior chance de vitória sem apresentar a melhor posição esperada, se também tiver um risco alto de não ser classificado. Mostrar somente uma ordem de chegada ocultaria essa diferença.

## 3. Como a previsão é construída

~~~mermaid
flowchart TD
    A["Histórico e informações disponíveis antes do GP"] --> B["Preparação e corte temporal"]
    B --> C["Forças relativas e risco de ficar sem posição"]
    C --> D["Distribuição probabilística da corrida"]
    D --> E["Registro da previsão"]
    E --> F["Comparação com o resultado oficial"]
    F --> G["Avaliação e atualização do histórico"]
    G --> B
    D --> H["Cenários de campeonato"]
    H --> I["Chances de títulos de pilotos e construtores"]
~~~

1. A coleta preserva a origem dos dados. O tratamento concilia chaves, horários, elegibilidade e resultados.
2. Para cada corrida, o modelo recebe uma fotografia dos dados no corte temporal definido. O ajuste e a escolha de parâmetros utilizam exclusivamente o passado permitido.
3. Os modelos de ranking estimam forças relativas, a partir das quais calculam uma distribuição de posições. Na etapa inicial, o risco de ausência de posição oficial é comum a todos os candidatos; modelos de risco individual serão avaliados.
4. A previsão é registrada antes de incorporar o resultado da corrida no histórico. Ela é comparada ao desfecho oficial por métricas probabilísticas, de ordem e de calibração.
5. Para projetar o campeonato, as previsões alimentarão cenários das provas restantes, respeitando o calendário, a pontuação e as regras de cada temporada.

O protocolo completo, inclusive a regra de adoção de alternativas, está em [protocolo.md](protocolo.md). Os modelos não devem aprender com o resultado, o abandono, as voltas ou outros acontecimentos da própria prova que estão tentando prever.

### Fundamentos metodológicos

- **Plackett–Luce (PL):** modela rankings por escolhas sucessivas, com probabilidade proporcional à força de cada participante ainda disponível. É a referência probabilística central.
- **Mallows:** representa rankings em torno de uma ordem de referência, com dispersão relacionada à distância entre rankings. Será testado no P1, inclusive quanto à utilidade de agrupamentos.
- **Monte Carlo:** gera amostras de cenários possíveis. Permite simular ordens completas e, futuramente, temporadas. Para obter probabilidades marginais, será comparado ao cálculo determinístico.
- **Modelos de risco, regularização e contexto:** são alternativas para incorporar diferenças entre participantes e situações sem perder o controle de sobreajuste.
- **Otimização e aprendizado de ranking:** estratégias como CLONALG e RankGAM são candidatas a experimentos, não componentes já escolhidos.

A fundamentação bibliográfica está catalogada em [artigos/](../artigos/). Os efeitos estimados indicam associações úteis para previsão; não constituem estimativas causais.

## 4. Dados e avaliação temporal

| Fonte | Papel no projeto |
| --- | --- |
| [Formula1 Datasets](https://github.com/toUpperCase78/formula1-datasets) | Primeiro conjunto histórico utilizado e base de referência |
| [OpenF1](https://openf1.org/) | Fonte de dados para atualizar e enriquecer o projeto, de 2023 em diante; coleta refeita em 29/12/2026 e comparada com os CSVs |
| [FIA](https://www.fia.com/) e [Fórmula 1](https://www.formula1.com/) | Evidências oficiais para horários, classificação, grid, regulamentos e correções |

A organização acordada preserva o histórico de origem em `data/formula1-datasets/`, os dados da API em `data/openf1/`, informações reunidas pelo projeto em `data/reference/` e uma tabela única em `data/processed/`. Os modelos leem somente essa última, que um comando refaz a partir das outras. A organização e o dicionário estão em [dados.md](dados.md).

O desenho da avaliação evita embaralhar corridas entre treino e teste:

| Período | Finalidade |
| --- | --- |
| 2019–2020 | Histórico inicial |
| 2021–2024 | Desenvolvimento, comparações e seleção temporal |
| 2025 | Avaliação retrospectiva após congelamento das escolhas |
| 2026 | Teste reservado, uma única execução, condicionado à auditoria de exposição prévia |

A existência dos arquivos de um ano não autoriza seu uso. O [registro de acesso](registro_acesso_reservados.md) faz parte da proteção implementada no carregador dos dados. O recorte de OpenF1 para comparações durante o desenvolvimento é 2023–2024, limitado aos GPs efetivamente conciliados. Os períodos reservados não servem para ajustar o método.

## 5. Plano de desenvolvimento dos modelos

O primeiro passo é uma base de avaliação reproduzível: dados conferidos, métricas e previsões simples. Os pipelines seguintes são experimentos controlados. Cada um mede uma mudança antes de construir sobre ela.

| Etapa | Pergunta central | Evidência esperada |
| --- | --- | --- |
| Base de avaliação | Dados, alvos, métricas e referências estão corretos? | Conciliação dos casos, testes, comparação das referências |
| P1 — Ranking e agrupamento | Qual abordagem de ranking e contextualização funciona melhor? | Comparação pareada contra o PL global, antes da classificação, e contra o grid, depois dele |
| P2 — Probabilidades | Como obter probabilidades com precisão, estabilidade e custo adequados? | Cálculo determinístico vs. Monte Carlo, convergência e custo |
| P3 — Fonte e informação | A OpenF1 e novas informações melhoram a previsão? | Comparação de fontes nas mesmas provas, seguida de adições e ablações de variáveis |
| P4 — Modelo evoluído | Quais combinações de informações, risco e regularização melhoram o modelo escolhido? | Comparações controladas, com seleção pela regra de adoção |
| Avaliação reservada | O modelo congelado generaliza para períodos não utilizados na seleção? | Avaliações de 2025 e 2026 separadas, conforme o protocolo |
| Campeonato | Como transformar previsões de corrida em chances de título confiáveis? | Simulação e validação temporal de temporadas e pontuação |
| Entrega | Terceiros conseguem reproduzir os resultados e utilizar o modelo? | Código, configuração, testes, experimentos e documentação coerentes |

A extensão para campeonato pode ser desenvolvida sem abrir períodos reservados; seu protocolo precisa estar congelado antes de qualquer uso desses períodos para avaliá-la. O caminho abaixo orienta os experimentos; não prescreve resultados.

### P1 — Ranking e agrupamento

Comparar os modelos sem alterar simultaneamente a fonte, o período, o conjunto de candidatos e as métricas. Testar PL global, regra de agrupamento em uso e alternativas de contextualização (mistura global, por circuito com frequências históricas suavizadas e por histórico recente). Um agrupamento obtido conhecendo o resultado em avaliação serve apenas como diagnóstico, nunca como preditor.

O teste de sensibilidades deverá usar pelo menos 20 sementes pareadas quando houver aleatoriedade. Sementes repetidas não equivalem a novos GPs nem a estudos independentes.

**Mallows será avaliado apenas no P1.** Só deverá seguir para P2 e P3 se vencer a comparação prevista no P1.

### P2 — Cálculo das probabilidades

Fixar forças, risco e parâmetros selecionados no P1. Comparar marginais calculadas de forma determinística às estimadas por simulação, medindo a diferença numérica, o comportamento por semente, a convergência e o tempo de execução. Conferir casos extremos e enumerar ordens em exemplos pequenos.

Priorizar o cálculo determinístico de marginais quando aplicável. Uma recorrência combinatória exata pode envolver integração por quadratura, cujo erro numérico precisa ser controlado; não confundir essa aproximação numérica com erro de Monte Carlo. A geração de rankings completos por simulação permanece útil para o campeonato.

### P3 — Evolução dos dados

Primeiro, comparar as duas fontes isoladamente com o mesmo conjunto de GPs, participantes, corte, desfecho e variáveis equivalentes. Mapear os identificadores de GPs e sessões. A cobertura máxima de 2023–2024 no desenvolvimento é de 46 GPs; a cobertura válida depende da conciliação.

Somente depois testar a inclusão de novas famílias de variáveis (por exemplo, informações de classificação e grid, se disponíveis no corte), separando a mudança de fonte do efeito da nova informação. Registrar discrepâncias e perdas de cobertura. Se Mallows for elegível pelo P1, sua comparação adicional precisa manter a fonte e as demais condições fixas.

### P4 — Evolução do modelo

O ponto de partida a avaliar é um PL log-linear com histórico, piloto, equipe e grid, incluindo versões sem grid. A força de um participante pode combinar efeitos e variáveis disponíveis; a regularização e a escolha de escala do grid (linear ou logarítmica) são hipóteses a testar, não resultados presumidos.

Outras linhas de investigação:

- **Risco:** comparar a taxa comum de S ao risco individual; distinguir ausência de posição oficial de abandono após largar. Auditar DNS, DSQ e DNF classificados antes de modelar causas diferentes. Ajustar o ritmo apenas com os rótulos admitidos no protocolo.
- **Piloto e equipe:** separar efeitos com restrições de identificação e regularização adequadas; verificar mudanças de equipe e desempenho fora da amostra.
- **Variáveis:** avaliar cada família no mesmo corte, com adições ou ablações e comparação pareada.
- **CLONALG:** avaliar a busca de variáveis e hiperparâmetros frente a buscas aleatória e bayesiana com o mesmo orçamento. Não impor sinais de coeficientes sem justificativa e teste.
- **RankGAM e contexto:** distinguir um método de ranking independente de uma extensão não linear ou contextual do PL. Definir função objetivo e validar a conversão em probabilidades comparáveis.

A referência em cada passo e as comparações primárias devem ser registradas antes de examinar resultados. Uma alternativa só permanece quando satisfaz a [regra de adoção](protocolo.md#6-regra-de-adoção).

## 6. O que já existe: base de avaliação

A implementação está em [src/f1_prediction/](../src/f1_prediction/). Ela monta a tabela única por piloto e GP, aplica as correções e mede as três previsões simples e o primeiro modelo em 2021–2024. Trata-se da infraestrutura inicial, não do modelo final de corrida ou campeonato.

### Evidência histórica da implementação

O registro da reprodução de 24/12/2026 documentou 128 GPs (38 de histórico inicial e 90 de desenvolvimento), 165 ocorrências conciliadas em 86 GPs e uma diferença máxima de 0,00000101 nos controles, abaixo da tolerância de 0,00001.

| Previsão | RPS antes da classificação | RPS após grid |
| --- | ---: | ---: |
| Todos iguais | 0,17725 | 0,17695 |
| Média das cinco últimas | 0,14073 | 0,14060 |
| Grid | — | 0,13064 |
| Primeiro modelo: PL global | 0,13499 | 0,13485 |

Havia uma quarta previsão simples, pela posição no GP anterior (0,15441 e 0,15421). Ela saiu em 30/12/2026, porque perde da média das cinco últimas nas quatro temporadas e em 68 dos 90 GPs.

O grid obteve o menor RPS médio no cenário principal, enquanto o PL global obteve Brier de vitória menor (0,7396 contra 0,8005). Esses são números da reprodução da v1.9. Novas execuções repetiram exatamente as mesmas previsões em 29/12/2026, já com as pastas novas, e em 30/12/2026, lendo só a tabela única.

A documentação integral dessa entrega permanece no [histórico anterior à consolidação](https://github.com/Guili-Lopes/Projeto-Formula1/tree/88e277623844e30bc131d3b4cba217df959f1064/docs). As tags de legado também estão listadas no [README](../README.md). Comparações antigas que utilizaram universos de pilotos diferentes ou informações de temporadas posteriores não são evidência válida para seleção no protocolo atual.

### A conta do grid e da média das cinco últimas

Na v1.9, as duas previsões davam o mesmo valor a todo degrau: a diferença entre o 1º e o 2º era igual à diferença entre o 15º e o 16º. Isso deixava a frente tímida. Quem largou em 1º venceu 51% das corridas de 2021–2024, mas recebia 19% de chance, em média.

Em 30/12/2026, a conta passou a usar a posição e o logaritmo dela, que dá mais peso à frente. A troca seguiu a [regra de adoção](protocolo.md#6-regra-de-adoção), nos mesmos 90 GPs:

| Previsão | RPS | Ganho médio de RPS e intervalo de 95% | GPs em que melhorou | Brier de vitória | Decisão |
| --- | ---: | ---: | ---: | ---: | --- |
| Grid | 0,13064 → 0,12924 | +0,0014 (+0,0008 a +0,0020) | 70 de 90 | 0,8005 → 0,7132 | Adotar por RPS |
| Média das cinco últimas, antes da classificação | 0,14073 → 0,14076 | −0,00003 (−0,00019 a +0,00014) | 47 de 90 | 0,7937 → 0,7717 | Adotar pela melhora de vitória |

A ordem prevista não muda em nenhum GP, só as chances. Quem larga em 1º passa a receber 35%: mais perto do que acontece, mas ainda abaixo. As previsões novas foram refeitas GP a GP em outra linguagem (Node), e os valores ficam em `tests/fixtures/expected_values_by_race.csv`. A conta anterior continua no histórico do Git.

### O primeiro modelo contra as previsões simples

Em 30/12/2026, o PL global foi comparado com cada previsão simples, já com a conta nova e pela mesma regra, nos 90 GPs de 2021–2024. É o primeiro passo do P1; o agrupamento e o Mallows ainda não foram comparados.

| Cenário | Adversário | Ganho médio de RPS e intervalo de 95% | GPs em que foi melhor | Resultado |
| --- | --- | ---: | ---: | --- |
| Antes da classificação | Todos iguais | +0,0423 (+0,0374 a +0,0469) | 85 de 90 | Vence |
| Antes da classificação | Média das cinco últimas | +0,0058 (+0,0038 a +0,0077) | 70 de 90 | Vence |
| Depois do grid | Grid | −0,0056 (−0,0101 a −0,0013) | 36 de 90 | Não vence |

O PL global é, portanto, o adversário a vencer antes da classificação. Depois do grid, o adversário continua sendo o grid; ali a comparação só informa, porque o PL global não usa a posição de largada. Com a conta nova, o grid passa a ter também o menor Brier de vitória: 0,7132, contra 0,7396 do PL global. São resultados do período de desenvolvimento e não demonstram o desempenho em temporadas reservadas.

### Como executar

Com o ambiente descrito no [README](../README.md), na raiz do repositório:

~~~bash
python -m src.f1_prediction.pipelines.baselines
python -m pytest
~~~

A tabela única já vem pronta. Para refazê-la, depois de mudar algum dado:

~~~bash
python -m src.f1_prediction.data.build_race_table
~~~

A tabela usa o corte `grid_final`. Para diagnóstico de outro corte, montar em outra pasta e medir a partir dela:

~~~bash
python -m src.f1_prediction.data.build_race_table --corte minutos:30 --saida artifacts/corte_30
python -m src.f1_prediction.pipelines.baselines --tabela artifacts/corte_30
~~~

Se algum grid ainda não tinha sido publicado no corte escolhido, a montagem para e informa o GP. Não usar esse diagnóstico como substituto silencioso do cenário principal.

Esses comandos deverão ser atualizados junto do código se a interface mudar. Não liberar anos reservados para reproduzir o desenvolvimento.

| Módulo em `src/f1_prediction/` | Responsabilidade |
| --- | --- |
| `data/build_race_table.py`, `data/drivers.py` e `data/teams.py` | Montagem da tabela única: fontes, correções, cortes, siglas e nomes de equipe |
| `data/race_table.py` | Leitura da tabela, separação entre entrada e resultado e proteção das temporadas reservadas |
| `data/openf1.py` e `data/manifest.py` | Coleta da OpenF1 e registro da origem dos arquivos baixados |
| `models/plackett_luce.py` | Plackett–Luce, base do primeiro modelo: ajuste usando o passado, probabilidades e simulação |
| `models/baselines.py` | As três previsões simples e a conta da posição |
| `evaluation/metrics.py` | Métricas probabilísticas e de ordem |
| `evaluation/backtest.py` | Percurso cronológico da avaliação |
| `evaluation/comparison.py` | Ganho de um modelo sobre o adversário, com intervalo e regra de adoção |
| `evaluation/calibration.py` | Chance dita e frequência real, por faixa |
| `evaluation/report.py` e `pipelines/baselines.py` | Relatórios e comando principal |
| `experiments/` | Identificação de cada execução: configuração, ambiente e arquivos gerados |

A verificação contra os valores de referência fica em `tests/regression/`.

A execução cria um diretório em `artifacts/desenvolvimento/baselines/`, ignorado pelo Git. Nele ficam os resultados por GP, piloto e temporada, as comparações e a calibração; `relatorio.md` resume os números e diz quem vence, `inspecao_2024.md` permite conferir provas individualmente, `entradas.json` identifica os arquivos por hash e `manifest.json` registra o contexto da execução. O [dicionário](dados.md) detalha as saídas.

A montagem da tabela para diante de correções que não batem com o valor original e de linhas ambíguas. Divergências nos valores de controle acima da tolerância fazem os testes falharem. Existem limitações de reconstrução de horários e de procedência dos CSVs que devem continuar visíveis.

## 7. Organização e reprodução dos experimentos

A estrutura evolui com o projeto; não é necessário criar diretórios vazios.

| Caminho | Conteúdo |
| --- | --- |
| `artigos/` | Catálogo de referências e BibTeX, sem PDFs |
| `data/` | Fontes originais, referência, tabela única e procedência |
| `docs/` | Visão do projeto, protocolo, dicionário e controle de acesso |
| `notebooks/` | Introdução, fundamentos, fontes e análises que acompanham a pesquisa |
| `src/`, `tests/` | Implementação modular e testes automatizados |
| `configs/` | Configurações reproduzíveis, quando necessárias |
| `experiments/index.csv` | Índice de todas as execuções, inclusive as não escolhidas (planejado) |
| `experiments/<id>/` | Configuração, métricas e previsões das execuções que sustentam conclusões (planejado) |
| `artifacts/` | Saídas completas de execução, mantidas localmente fora do Git |

Para cada experimento, registrar:

- **Antes:** hipótese, referência, única alteração principal, corte, período, chaves pareadas, métrica, critério de decisão, parâmetros, orçamento e sementes.
- **Durante:** identificador, commit e estado do Git, comando, configuração, ambiente, versões e hashes dos dados, cobertura, duração e controles.
- **Depois:** resultados agregados e por temporada, diferença pareada e intervalo, diagnósticos de calibração, melhores/piores casos, limitações e decisão.

Nem toda execução será versionada com todos os arquivos. O índice preserva também falhas e resultados desfavoráveis; execuções que sustentam uma conclusão terão suas previsões, métricas e configuração versionadas para permitir reanálise. Artefatos locais precisam de cópia de segurança.

Os notebooks devem oferecer leitura fluida: uma pergunta clara por seção, explicação curta e visualizações quando acrescentarem entendimento. Lógicas reutilizáveis pertencem ao código, e cada análise deve identificar a execução que está interpretando. Os notebooks introdutórios não dependem dos dados. O notebook de fontes já aponta para as pastas novas, e seu conteúdo será revisto com o tratamento dos dados; os de modelos e resultados evoluirão conforme a implementação.

## 8. Previsão de campeonato

A projeção combina pontos já conquistados com cenários conjuntos das provas restantes. As ordens de chegada não são eventos independentes entre pilotos: uma posição só pode ser ocupada por um deles. Portanto, não basta sortear posições independentemente a partir das probabilidades marginais de cada piloto ou somar pontos esperados para obter uma chance de título.

A metodologia deverá escolher uma distribuição conjunta coerente, aplicar as regras de pontuação e desempate vigentes (incluindo Sprints e regras especiais), tratar disponibilidade futura de pilotos, calendário e incerteza sobre informações ainda desconhecidas. Cada cenário deve produzir uma classificação possível de pilotos e construtores. As probabilidades de título resultarão das frequências desses cenários.

O corte de divulgação, a forma de atualizar forças em temporadas simuladas, as regras de projeção de sessões futuras, a política de validação e os critérios de adoção dessa extensão **ainda precisam ser definidos**. O [protocolo](protocolo.md#7-campeonato) registra essa fronteira.

Uma aplicação pública que atualize automaticamente as chances ao longo de uma temporada é uma possibilidade futura. A prioridade é garantir a qualidade e a confiabilidade do modelo antes de construir essa camada.

## 9. Confiabilidade e documentação

Os riscos mais relevantes são vazamento temporal, seleção excessiva de modelos, discrepâncias de fontes, poucos anos de avaliação independente, rótulos de abandono inconsistentes e mudanças de regulamento ou competitividade entre temporadas. As medidas de controle são teste cronológico, congelamento de escolhas, registro de disponibilidade das variáveis, comparação pareada, controles automatizados, calibração, transparência sobre cobertura e separação entre análise exploratória e confirmatória.

O GitHub mantém o que é necessário para entender, executar, auditar e reproduzir o modelo. O Notion funciona como caderno de pesquisa: fichamentos, hipóteses, decisões, diário, justificativas detalhadas e interpretação dos experimentos. A síntese aqui reúne os conteúdos relevantes sobre objetivos, fluxo da previsão, validação temporal, dados, decisões metodológicas e plano dos pipelines, sem duplicar o diário nem as tarefas internas.

A documentação acompanha a implementação. Métodos propostos, decisões adotadas e resultados já verificados devem ser identificados como tais. O desempenho de um modelo só será declarado após avaliação apropriada e rastreável.

---

Projeto independente, para estudo e pesquisa, sem vínculo oficial com a Fórmula 1, a FIA ou suas equipes.
