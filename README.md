# Previsão probabilística de resultados na Fórmula 1

Trabalho de Conclusão de Curso em Engenharia de Computação de [Guilherme Lourenço Lopes](https://github.com/Guili-Lopes).

**Quanto o histórico de pilotos e equipes acrescenta à informação do grid de largada?** O projeto investiga essa pergunta estimando, para cada piloto, a probabilidade de ocupar cada posição na classificação oficial de um Grande Prêmio e a chance de ficar sem posição oficial.

## Como a pesquisa funciona

A previsão principal usa as informações disponíveis quando a FIA publica o grid final. Os experimentos seguem a ordem das corridas. Primeiro o modelo prevê o resultado do GP, depois o resultado observado pode integrar o histórico das próximas provas.

O estudo compara referências simples e modelos estatísticos de ordenação, como Plackett–Luce e Mallows. A avaliação considera a distribuição completa das posições, a probabilidade de eventos como vitória e pódio e a concordância entre as ordens prevista e observada.

## Por onde começar

| Notebook | Pergunta |
| --- | --- |
| [00 · Visão geral](notebooks/00_projeto_overview.ipynb) | O que queremos prever e como comparamos os modelos? |
| [01 · Regras da Fórmula 1](notebooks/01_F1_regras_basicas.ipynb) | Como retiradas, abandonos e desclassificações afetam a previsão? |
| [02 · Fontes de dados](notebooks/02_data_sources.ipynb) | Como os registros históricos se transformam em observações por piloto e GP? |

Os [notebooks](notebooks/) apresentam as análises e seus resultados. Consulte o próprio caderno para identificar o cenário, o período avaliado e os arquivos necessários à reprodução.

## Ambiente local

Para ler os notebooks, abra os links acima no GitHub. Para executar as análises localmente, clone o projeto e crie um ambiente virtual.

```bash
git clone https://github.com/Guili-Lopes/Projeto-Formula1.git
cd Projeto-Formula1
python -m venv .venv
```

Ative o ambiente com `.\.venv\Scripts\Activate.ps1` no PowerShell ou `source .venv/bin/activate` no Linux e macOS. Na raiz do repositório, execute

```bash
python -m pip install -r requirements.txt
python -m notebook
```

## Estrutura do repositório

| Diretório | Conteúdo |
| --- | --- |
| [artigos](artigos/) | Acervo bibliográfico |
| [data](data/) | Dados históricos e arquivos de apoio |
| [src](src/) | Preparação dos dados, modelos, métricas e execução de experimentos |
| [tests](tests/) | Testes automatizados |
| [notebooks](notebooks/) | Explicações, exemplos e análises dos experimentos |
