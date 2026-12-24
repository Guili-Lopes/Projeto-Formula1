# Etapa 0 | Dados, alvo e métricas

Esta etapa monta a base por piloto e GP de 2019 a 2024, com as correções aplicadas, e mede cinco referências em 2021–2024. Ela não tem modelo novo. As regras vêm das decisões D1 a D14, versão 1.9.

## Como rodar

Na raiz do repositório, siga a [preparação do ambiente](../README.md). Os tempos abaixo são estimativas da entrega original:

| Comando | O que faz | Tempo |
| --- | --- | --- |
| `python -m src.etapa0.executar` | Roda a etapa inteira | menos de 1 min |
| `python -m src.etapa0.executar --corte minutos:30` | Troca o corte por 30 minutos antes da largada | menos de 1 min |
| `python -m unittest discover -s tests` | Roda todos os testes | cerca de 2 min |
| `python -m src.etapa0.legado pipelines` | Reproduz a avaliação antiga dos Pipelines 1 e 2 | cerca de 4 min |
| `python -m src.etapa0.legado m0` | Reproduz o M0 em 2024 | cerca de 4 min |
| `python -m src.etapa0.legado m0_publicado` | Repete o M0 com os pilotos da execução publicada | cerca de 4 min |

Testado com Python 3.12.10, numpy 2.5.5, pandas 3.1.2 e PyYAML 6.0.5.

## O que cada execução grava

Cada execução do comando principal cria uma pasta nova em `artifacts/etapa_0/`, que o Git ignora. Os comandos de legado reutilizam nomes de arquivo. Use `--saida` com uma pasta diferente em cada reprodução do legado.

| Arquivo | Conteúdo |
| --- | --- |
| `relatorio.md` | Resumo com as referências, as temporadas, os controles e os casos |
| `inspecao_2024.md` | Previsto e oficial lado a lado nos 24 GPs de 2024 |
| `resultados_por_gp.csv` | Métricas de cada GP, por referência e cenário |
| `resultados_por_piloto.csv` | Chance de cada posição e de S, posição prevista e oficial |
| `resumo_por_temporada.csv` | Médias por temporada e no total |
| `tabela_por_piloto_e_gp.csv` | A base, com o valor original e o corrigido |
| `conciliacao_dos_casos.csv` | Os 165 casos, com o efeito de cada um e a fonte |
| `cortes_por_gp.csv` | Os dois cortes de cada GP, em UTC |
| `controles.csv` | Comparação com os valores calculados antes em Node |
| `entradas.json` e `manifest.json` | Hash dos arquivos usados, commit, versões e corte |

**A execução para com erro** se um controle passar de 0,00001 de diferença em algum GP, se um caso não for conciliado ou se houver linha sem posição e sem status. Se essas verificações falharem antes da gravação das tabelas, a pasta fica só com o `manifest.json`, que registra o erro.

## Onde está cada parte

| Arquivo em `src/etapa0/` | Responsabilidade |
| --- | --- |
| `dados.py` | Base, casos, corte e bloqueio de 2025 e 2026 |
| `metricas.py` | RPS, Briers e métricas de ordem |
| `modelos.py` | Probabilidades, ajuste no passado e simulação |
| `avaliacao.py` | Previsão e medida de cada GP, em ordem cronológica |
| `controles.py` | Comparação com os valores de controle |
| `relatorio.py` | Relatórios em Markdown |
| `executar.py` | Comando principal |
| `legado.py` | Avaliação antiga, com a definição original |

Os dados da etapa ficam em `data/etapa_0/`. Os CSVs históricos não foram alterados.

## Escolhas de implementação

As decisões não fixavam estes pontos.

**Antes da classificação**
- Mazepin, Schumacher, Stroll e Albon continuam na lista desse cenário. Os quatro foram retirados depois da classificação, então ainda eram candidatos no corte.

**Abandono com posição**
- O piloto mantém a posição e fica fora do ajuste de ritmo. A marca de DNF vem da página oficial da F1.
- Essa marca falta para Zhou (França 2022) e Norris (Áustria 2024), que abandonaram e aparecem lá só com voltas a menos. Os dois estão no arquivo de casos. Na comparação com a Wikipedia, não há outros.

**Largada dos boxes**
- O piloto fica atrás de todo o grid, mesmo quando há uma vaga vazia no meio (Brasil 2024).

**GP anterior e média das últimas cinco**
- Quem ficou em S conta como último lugar mais um.
- Quem não correu o GP anterior também recebe último lugar mais um nessa referência.
- A média usa as últimas cinco participações do piloto, em qualquer temporada desde 2019. Estreante recebe último lugar mais um.

**De posição para probabilidade**
- GP anterior, média das últimas cinco e grid usam um Plackett–Luce com uma escala só, entre 0 e 1.
- A escala e a taxa de S são recalculadas a cada GP, sempre com as provas anteriores.

**PL global**
- Cada piloto tem uma força, e as provas antigas pesam menos.
- A meia-vida (5, 10, 20, 40 ou 80 GPs) e o multiplicador (0,1 a 2,0) são escolhidos uma vez por temporada, só com temporadas anteriores.
- Estreante começa com a força média e sai previsto entre o 7º e o 11º lugar. São 12 estreias em 2021–2024.

**Uniforme com S**
- Trata todos como iguais, então não prevê ordem. Kendall, Top-3, Top-5 e erro de posição não se aplicam a ele.

**Probabilidades**
- São exatas, sem Monte Carlo. A simulação existe para conferência e para usos que precisem da ordem completa.

## Limites

- **Horário da classificação de 2019 a 2021:** a fonte só traz o dia, então o corte antes da classificação está marcado como reconstruído, no início do dia. Nenhuma previsão depende dessa hora.
- **Grã-Bretanha 2021:** é o único GP sem hora de publicação do grid final. Vale uma hora antes da volta de apresentação, marcada como reconstruída.
- **Outro corte:** com `--corte minutos:N`, os casos que dependem do horário mudam de tratamento e aparecem como não conferidos na conciliação. Se algum grid ainda não tinha sido publicado, a execução para e lista os GPs.
