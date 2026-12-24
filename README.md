# Previsão probabilística de resultados na Fórmula 1

Trabalho de Conclusão de Curso em Engenharia de Computação de [Guilherme Lourenço Lopes](https://github.com/Guili-Lopes).

O objetivo deste TCC é **prever a classificação final dos pilotos em corridas de Fórmula 1 usando modelos estatísticos**. O projeto combina resultados de corridas anteriores com informações disponíveis antes de cada Grande Prêmio.

## Como a pesquisa funciona

Os resultados históricos permitem construir variáveis que descrevem o desempenho recente de pilotos e equipes. A pesquisa explora diferentes combinações dessas variáveis com informações do circuito e do fim de semana de corrida.

O estudo investiga modelos de ranking, como Plackett–Luce e Mallows, para estimar a ordem final e a probabilidade de cada piloto ocupar cada posição ou ficar sem classificação oficial. As previsões são avaliadas em ordem cronológica, comparando a classificação prevista com o resultado observado em provas posteriores às usadas no ajuste.

## Por onde começar

| Notebook | Pergunta |
| --- | --- |
| [00 · Visão geral](notebooks/00_projeto_overview.ipynb) | Qual é a pergunta do TCC e como a pesquisa está organizada? |
| [01 · Regras da Fórmula 1](notebooks/01_F1_regras_basicas.ipynb) | Como funcionam os treinos, a classificação, a corrida e os campeonatos? |
| [02 · Fontes de dados](notebooks/02_data_sources.ipynb) | Quais datasets estão disponíveis e como interpretar seus campos? |

Os três cadernos introdutórios podem ser lidos diretamente no GitHub. Os demais [notebooks](notebooks/) aprofundam os métodos e as análises do projeto.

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
