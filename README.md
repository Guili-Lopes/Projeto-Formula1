# Previsão probabilística na Fórmula 1

**Da classificação de cada corrida à disputa pelos títulos mundiais.**

Projeto pessoal de [Guilherme Lourenço Lopes](https://github.com/Guili-Lopes), estudante de Engenharia de Computação.

## Sobre o projeto

O objetivo é construir o melhor modelo possível para prever, de forma confiável e probabilística, os resultados das corridas de Fórmula 1 e os campeonatos de **pilotos e construtores**. A cada Grande Prêmio, o modelo deverá produzir uma nova previsão da corrida e atualizar as chances de título conforme o campeonato evolui.

Uma previsão não se limita a indicar quem deverá vencer: ela quantifica diferentes resultados possíveis, como terminar em determinada posição, conquistar um pódio ou ficar sem classificação oficial. A projeção da temporada combina esses resultados possíveis com a pontuação acumulada e o calendário restante.

| Previsão da corrida | Projeção do campeonato |
| --- | --- |
| Classificação prevista dos pilotos | Classificação final prevista de pilotos e construtores |
| Probabilidade de cada posição | Probabilidade de conquistar cada título |
| Chances de vitória, pódio, Top-5 e Top-10 | Distribuição de posições e pontos ao fim da temporada |
| Probabilidade de ficar sem classificação oficial | Evolução das chances de título a cada GP |

Essas são as saídas que o projeto pretende alcançar, não resultados já validados.

## Metodologia

O projeto combina modelagem estatística de rankings, métodos de estimação e otimização, cálculo de probabilidades e dados históricos. Novas abordagens são comparadas com referências simples e com a melhor alternativa disponível; nenhum método candidato tem presença garantida no modelo final.

A avaliação respeita a ordem cronológica: para prever uma prova, só se utiliza informação disponível no instante definido. Depois da previsão, o resultado oficial é usado para avaliação e, quando permitido, passa a integrar o histórico. As comparações priorizam a qualidade da distribuição de probabilidades, a calibração e a precisão da ordem prevista.

| Fonte | Finalidade |
| --- | --- |
| [Formula1 Datasets](https://github.com/toUpperCase78/formula1-datasets) | Histórico de temporadas e fonte de referência |
| [OpenF1](https://openf1.org/) | Fonte principal para evolução dos modelos e ampliação das informações disponíveis |
| [FIA](https://www.fia.com/) | Regulamentos, classificação oficial e verificação de casos específicos |

As pastas de dados já seguem a nova organização; a nova coleta da OpenF1 e a tabela tratada ainda serão feitas. A [visão completa do projeto](docs/projeto.md) reúne os objetivos, as decisões e o plano de evolução. O [protocolo](docs/protocolo.md) define as regras de previsão e avaliação, o [dicionário](docs/dados.md) descreve os dados e o [registro de acesso às temporadas reservadas](docs/registro_acesso_reservados.md) documenta as restrições de uso.

## Explore o projeto

| Material | Conteúdo |
| --- | --- |
| [00 · Visão geral](notebooks/00_projeto_overview.ipynb) | Objetivo, funcionamento e exemplos de previsão |
| [01 · Introdução à Fórmula 1](notebooks/01_F1_regras_basicas.ipynb) | Guia das corridas, dos pontos, da estratégia e dos campeonatos |
| [02 · Fontes de dados](notebooks/02_data_sources.ipynb) | Dados e seus campos — versão anterior, a atualizar após a reorganização |
| [03 · Modelos e algoritmos](notebooks/03_modelo_algoritmo.ipynb) | Material da versão anterior, a reconstruir |
| [Acervo bibliográfico](artigos/) | Obras de referência, links de origem e BibTeX |
| [Documentação técnica](docs/projeto.md) | Visão completa, protocolo e dados |

Os notebooks 00 e 01 podem ser lidos diretamente no GitHub e não dependem dos datasets nem dos pipelines.

## Estrutura do repositório

| Diretório | Responsabilidade |
| --- | --- |
| [artigos/](artigos/) | Catálogo e referências bibliográficas |
| [data/](data/) | Dados de origem, referências e camada tratada |
| [docs/](docs/) | Documentação técnica e regras de reprodução |
| [notebooks/](notebooks/) | Introdução, fundamentos e análise de resultados |
| [src/](src/) | Implementação em Python |
| [tests/](tests/) | Testes automatizados |

A refatoração é incremental. Configurações, índice de experimentos e resultados selecionados serão incorporados conforme a infraestrutura evoluir. Artefatos volumosos e execuções não publicadas são mantidos fora do Git.

## Ambiente local

A base do projeto foi testada com **Python 3.12**.

```bash
git clone https://github.com/Guili-Lopes/Projeto-Formula1.git
cd Projeto-Formula1
python -m venv .venv
```

Ative o ambiente:

- Windows (PowerShell): `.\.venv\Scripts\Activate.ps1`
- Linux/macOS: `source .venv/bin/activate`

```bash
python -m pip install -r requirements.txt
python -m notebook
```

Para executar os testes da implementação disponível:

```bash
python -m pytest
```

Para medir as previsões simples, que servem de comparação para os modelos:

```bash
python -m src.f1_prediction.pipelines.baselines
```

Os detalhes estão em [como executar](docs/projeto.md#como-executar). Os novos pipelines serão documentados conforme forem implementados.

## Versões anteriores

As tags preservam implementações e referências históricas anteriores à refatoração:

- [legado/pipelines-1-a-3](https://github.com/Guili-Lopes/Projeto-Formula1/tree/legado/pipelines-1-a-3)
- [legado/etapa-0-v1.9](https://github.com/Guili-Lopes/Projeto-Formula1/tree/legado/etapa-0-v1.9)
- [legado/reestruturacao-julho](https://github.com/Guili-Lopes/Projeto-Formula1/tree/legado/reestruturacao-julho)

---

Projeto independente, para estudo e pesquisa. Não possui vínculo oficial com a Fórmula 1, a FIA ou suas equipes.
