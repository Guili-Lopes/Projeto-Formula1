# Previsão probabilística na Fórmula 1

Projeto pessoal de [Guilherme Lourenço Lopes](https://github.com/Guili-Lopes).

**Objetivo:** construir o melhor modelo possível para prever, com probabilidades confiáveis, o resultado de cada corrida e do campeonato de Fórmula 1.

Para cada piloto, a previsão traz a chance de terminar em cada posição e a chance de ficar sem classificação oficial.

## O que torna a previsão confiável

- **Calibrada:** quando o modelo dá 30% de chance, o evento acontece em cerca de 30% das vezes.
- **Melhor que as referências:** supera métodos simples, como repetir a ordem do grid, em corridas que não foram usadas para construir o modelo.
- **Reproduzível:** os mesmos dados e a mesma configuração dão a mesma previsão.

## Como o projeto funciona

1. Os dados de cada corrida são reunidos por piloto, com a posição oficial e as correções documentadas.
2. A previsão de uma corrida usa só o que já se sabia antes dela.
3. O resultado oficial mede a previsão e só depois entra no histórico.
4. Cada ideia nova é testada em separado e só fica no modelo se melhorar as previsões.

| Temporadas | Uso |
| --- | --- |
| 2019 e 2020 | Histórico inicial |
| 2021 a 2024 | Desenvolvimento, corrida a corrida |
| 2025 | Conferência do modelo, depois de congeladas as escolhas |
| 2026 | Teste final, feito uma única vez |

Os modelos estão sendo refeitos sobre essa base. O código atual calcula as referências que eles precisam superar.

## Por onde começar

| Notebook | Pergunta |
| --- | --- |
| [00 · Visão geral](notebooks/00_projeto_overview.ipynb) | Qual é o objetivo e como o projeto está organizado? |
| [01 · Regras da Fórmula 1](notebooks/01_F1_regras_basicas.ipynb) | Como funcionam os treinos, a classificação, a corrida e os campeonatos? |
| [02 · Fontes de dados](notebooks/02_data_sources.ipynb) | Quais datasets estão disponíveis e como interpretar seus campos? |

Os três podem ser lidos direto no GitHub. A parte técnica está em [docs](docs/): [dados](docs/dados.md), [métricas e regras de avaliação](docs/protocolo.md), [manual de execução](docs/etapa_0.md) e [leituras](docs/leituras.md).

## Como rodar

O projeto foi testado com Python 3.12.

```bash
git clone https://github.com/Guili-Lopes/Projeto-Formula1.git
cd Projeto-Formula1
python -m venv .venv
```

Ative o ambiente com `.\.venv\Scripts\Activate.ps1` no PowerShell ou `source .venv/bin/activate` no Linux e no macOS. Depois instale as dependências:

```bash
python -m pip install -r requirements.txt
```

| Comando | O que faz |
| --- | --- |
| `python -m pytest` | Roda os testes |
| `python -m src.etapa0.executar` | Calcula as referências e grava o relatório em `artifacts/` |
| `python -m notebook` | Abre os notebooks |

## Estrutura

| Pasta | Conteúdo |
| --- | --- |
| [src](src/) | Preparação dos dados, coleta da OpenF1, métricas, referências e registro das execuções |
| [data](data/) | Dados históricos, correções documentadas e [dados da OpenF1](data/openf1/README.md) |
| [tests](tests/) | Testes automatizados |
| [notebooks](notebooks/) | Explicações para ler |
| [docs](docs/) | Documentação técnica |
| [artigos](artigos/) | Links dos artigos |

## Versões anteriores

O código e os resultados antigos ficam guardados em tags:

| Tag | Conteúdo |
| --- | --- |
| [legado/pipelines-1-a-3](https://github.com/Guili-Lopes/Projeto-Formula1/tree/legado/pipelines-1-a-3) | Primeiros pipelines, com os notebooks de resultados e os PDFs dos artigos |
| [legado/etapa-0-v1.9](https://github.com/Guili-Lopes/Projeto-Formula1/tree/legado/etapa-0-v1.9) | Origem da base atual e o comando que refaz a avaliação antiga |
| [legado/reestruturacao-julho](https://github.com/Guili-Lopes/Projeto-Formula1/tree/legado/reestruturacao-julho) | Reestruturação anterior, de onde veio a coleta da OpenF1 |
