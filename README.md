# Previsão probabilística de resultados na Fórmula 1

**TCC · Guilherme Lourenço Lopes · Protocolo v1.9**

Quando a FIA publica o grid final, quanto o histórico de pilotos e equipes e o risco de ficar sem posição oficial acrescentam à previsão de cada piloto?

**Etapa 0 implementada, em revisão para aceite local.** Em 90 GPs de 2021 a 2024, a referência baseada no grid obteve RPS médio de **0,13064** e o Plackett–Luce global, **0,13485**. Menor é melhor. Essa comparação ainda não mede o ganho de combinar grid e histórico.

## Comece pelos notebooks

| Ordem | Pergunta | O que conferir |
| --- | --- | --- |
| [00 · Pesquisa](notebooks/00_projeto_overview.ipynb) | Qual referência prevê melhor? | Cinco referências, diferenças anuais e extremos por GP |
| [01 · Regras](notebooks/01_F1_regras_basicas.ipynb) | Quem deve entrar na previsão? | Albon e Stroll em São Paulo, abandonos classificados e RPS |
| [02 · Dados](notebooks/02_data_sources.ipynb) | Como conferir a base? | Chaves, horários, 165 tratamentos e probabilidades |

As saídas incorporadas permitem leitura direta no GitHub. Os notebooks 03–07 preservam análises anteriores. O antigo M0, em [pipeline científico comparativo](src/pipeline_cientifico_comparativo/README.md), tem outro protocolo. Use os comandos abaixo para a Etapa 0 atual.

## Reprodução local

Na raiz do repositório, com Python 3.12, em PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-etapa0.txt
python -m unittest discover -s tests -p "test_etapa0*.py"
python -m src.etapa0.executar
python -m notebook
```

No Linux ou macOS, use `python3 -m venv .venv` e `source .venv/bin/activate`. Para o conjunto completo do legado, instale também `python -m pip install -r requirements.txt` e rode `python -m unittest discover -s tests`.

Abra a pasta `notebooks/` no Jupyter. A execução grava uma pasta por rodada em `artifacts/etapa_0/desenvolvimento/referencias/seed_42/`. Guarde o nome da pasta e o `manifest.json`. Para comparar os cadernos, fixe o mesmo `RUN_ID` nos três. Se não houver execução compatível, rode o comando da Etapa 0 antes de abrir as análises. Nenhum notebook precisa baixar dados.

## Documentação

| Para | Consulte |
| --- | --- |
| Entender o alvo, as métricas e o critério de adoção | [Protocolo científico](docs/protocolo.md) |
| Rastrear uma linha e conferir exclusões | [Fontes e dicionário](docs/dados.md) |
| Localizar módulos, opções de corte e saídas | [Manual da Etapa 0](docs/etapa_0.md) |
| Conferir a reprodução e as pendências | [Evidências e aceite](docs/validacao_etapa0.md) |
| Relacionar os 13 artigos às hipóteses | [Guia de leitura](docs/leituras.md) |
| Preparar a etapa seguinte | [Etapas 0–8](docs/etapas.md) · [Ficha de experimento](docs/experimento.md) |

## Organização

- `data/SeasonAAAA/` contém os CSVs originais. A Etapa 0 lê apenas resultados de 2019–2024. [Entradas de auditoria](data/etapa_0/) ficam separadas.
- [src/etapa0](src/etapa0/) monta a base, prevê e avalia. [Leitor dos notebooks](src/etapa0_leitura.py) abre saídas prontas.
- [tests](tests/) reúne testes atuais e anteriores. [notebooks](notebooks/) apresenta os resultados. [artigos](artigos/) preserva o acervo.
- O caderno de pesquisa no Notion reúne as decisões, os fichamentos completos e o aceite do autor. Aqui ficam a versão executável e as instruções de reprodução.

**Separação temporal.** 2025 é retrospectivo após congelamento. 2026 é reservado para uma avaliação única. O [registro de acesso](docs/registro_acesso_reservados.md) permanece vazio no desenvolvimento.
