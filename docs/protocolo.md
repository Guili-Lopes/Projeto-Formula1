# Protocolo de previsão e validação

[Visão do projeto](projeto.md) · [Dados e dicionário](dados.md) · [Registro de acesso](registro_acesso_reservados.md)

Este documento define as regras que permitem comparar modelos de corrida sem alterar o problema entre experimentos. Consolida o protocolo v1.9 com as decisões posteriores de dezembro de 2026, incluindo a regra revisada de adoção. O código atual mede as previsões simples e o primeiro modelo e aplica a regra de adoção; as extensões dos pipelines serão implementadas e testadas incrementalmente.

## 1. Cenários, participantes e alvo

O objeto da previsão é a classificação oficial de um GP de Fórmula 1. Não se trata da classificação de uma Sprint nem exclusivamente da ordem física de chegada.

| Cenário | Instante do corte | Uso |
| --- | --- | --- |
| Antes da classificação | Antes da sessão de classificação para a corrida principal | Prever com antecedência e projetar o campeonato, porque as corridas futuras ainda não têm grid |
| Após o grid final | Primeira publicação do grid final pela FIA | Cenário principal: a previsão final da corrida, que também pode usar a posição de largada |
| Outro corte | Instante UTC explicitamente definido | Diagnóstico ou cenário separado |

Os dois primeiros cenários têm disputas separadas, cada uma com o próprio vencedor. Resultados de cenários diferentes não são comparados entre si.

Fixar ano, rodada, cenário e instante UTC antes da previsão. Revisões posteriores ao corte ficam no histórico de auditoria, mas não nas entradas desse cenário. Um horário reconstruído deve permanecer identificado como tal.

Selecionar os **N candidatos elegíveis no instante do corte**. Uma retirada conhecida antes do corte exclui o piloto. Um piloto elegível que não largar posteriormente (DNS) ou for desclassificado (DSQ) permanece no denominador. A largada dos boxes fica depois do grid; manter o valor bruto e a ordem utilizada pelo modelo.

Para cada candidato, prever uma distribuição sobre as posições **1, …, N e S**, em que S significa ausência de posição oficial numérica:

- Se o piloto receber uma posição oficial, mantê-la mesmo quando houver DNF.
- Se não receber uma posição, o alvo é S.
- DNF (abandono depois de largar) é informação distinta de S. Nem todo DNF é S, nem todo S é DNF.

As probabilidades de todos os desfechos de um piloto devem ser não negativas e somar 1. Vitória e pódio são eventos derivados da distribuição: P(1º) e P(1º a 3º). Top-5 e Top-10 são obtidos pela soma das posições correspondentes. Uma posição esperada é calculada atribuindo N+1 a S apenas para esse resumo, sem transformar S em posição oficial.

A ordem pontual é a ordem crescente das posições esperadas; desempates usam grid, quando conhecido, e código do piloto. A referência uniforme não prevê ordem. Para uma distribuição conjunta de resultados, nenhuma ordem simulada pode atribuir a mesma posição a dois classificados.

## 2. Disponibilidade dos dados e separação temporal

A previsão deve usar apenas dados cuja disponibilidade seja anterior ou igual ao corte. É necessário distinguir o horário do evento, o da publicação da informação e o da consulta à fonte. A data de uma consulta retrospectiva não prova quando uma informação se tornou disponível.

1. Determinar candidatos, corte, histórico permitido e informações conhecidas.
2. Estimar parâmetros e construir variáveis usando exclusivamente o passado permitido.
3. Registrar e preservar a previsão.
4. Comparar com o resultado oficial.
5. Incorporar o resultado no histórico apenas depois da avaliação e segundo a política de atualização prevista.

| Fase | Período | Restrição |
| --- | --- | --- |
| Histórico inicial | 2019–2020 | Inicialização das referências |
| Desenvolvimento | 2021–2024 | Avaliação progressiva em ordem cronológica; nenhum resultado da própria corrida entra na previsão |
| Avaliação de conferência | 2025 | Retrospectiva, somente após congelamento das escolhas |
| Teste reservado | 2026 | Uma única execução de avaliação, após registro e auditoria que sustente a ausência de exposição relevante durante a seleção |

Escolher hiperparâmetros dentro do histórico disponível no momento previsto pela política do modelo, não pela média dos GPs que serão usados como avaliação externa. A seleção do método ocorre no desenvolvimento. Antes de abrir 2025, congelar código, configuração, features, métrica, referência, regra de comparação, política de atualização e recortes. Depois da conferência, 2025 pode integrar o histórico conforme a política congelada; não pode servir para retomar a seleção do modelo que será testado em 2026.

As temporadas são usadas nesta ordem, e cada passo só começa quando o anterior termina:

1. Escolher e congelar o modelo com 2021–2024.
2. Conferir em 2025.
3. Baixar e conferir os dados de 2026 e testar uma única vez.
4. Depois do teste, juntar 2026 ao histórico para prever 2027.

O acesso às duas temporadas requer [registro](registro_acesso_reservados.md). Se houver conhecimento prévio que tenha influenciado as escolhas, documentar sua extensão e não apresentar a avaliação afetada como teste independente; definir outra validação se necessário. O preenchimento do registro é condição de acesso implementada no carregador, não garantia por si só de independência científica.

O cuidado com o conhecimento prévio vale para pessoas e para os assistentes de IA usados no projeto. O treinamento do Claude vai até outubro de 2026 e pode incluir notícias da temporada. Por isso, toda escolha do modelo precisa vir de uma conta feita com 2021–2024 e registrada no projeto, nunca da lembrança do que aconteceu em 2026.

Uma avaliação retrospectiva não é uma previsão prospectiva. Para afirmar que uma previsão foi feita antes de uma prova real, é necessário registrar a previsão e sua versão antes do evento.

## 3. Referências de comparação

As previsões simples são o primeiro adversário de todo modelo. São três, e cada uma usa no máximo uma informação:

| Previsão | Informação |
| --- | --- |
| Todos iguais | Nenhuma: todos os candidatos têm a mesma chance, sem ordem prevista |
| Média das cinco últimas | Média das posições nas cinco últimas participações do piloto, desde 2019 |
| Grid | Posição de largada; só existe no cenário depois do grid |

A mais forte antes da classificação é a média das cinco últimas; depois do grid, é o grid.

**O modelo precisa vencer cada previsão simples, uma por uma.** Elas não se juntam em um adversário só.

- O modelo sem grid disputa antes da classificação; o que usa o grid, depois dele. O modelo sem grid também é medido depois do grid, mas ali os números só informam.
- Quem vence pela [regra de adoção](#6-regra-de-adoção) vira o adversário seguinte no mesmo cenário.

O **primeiro modelo** é o PL global: uma força por piloto, ajustada sobre o histórico disponível, com decaimento temporal. No P1, o agrupamento e o Mallows precisam vencê-lo.

Na implementação inicial, o risco de S é comum. Para o ajuste de ritmo, exigir posição oficial numérica e ausência de DNF; na avaliação, conservar todos os candidatos elegíveis e todos os DNF classificados.

Na média das cinco últimas, S e estreantes recebem último lugar mais um. A média e o grid transformam a posição *x* em força PL pela mesma conta: exp(−*a*·*x* − *b*·log *x*). O logaritmo dá mais peso à frente: passar de 2º para 1º vale mais do que passar de 16º para 15º. Os pesos *a* e *b* e a taxa comum de S são recalculados a cada GP, só com provas anteriores.

O PL global usa força inicial média para estreantes e seleciona sua meia-vida (5, 10, 20, 40 ou 80 GPs) e multiplicador (0,1 a 2,0) uma vez por temporada, utilizando apenas temporadas anteriores.

Essas convenções descrevem a referência existente, não limitam o que poderá ser testado nos próximos pipelines. Variantes de risco, histórico, escala, agrupamento e fonte devem ser comparadas de maneira controlada. Mallows só entra no P2 e no P3 caso vença o teste do P1.

## 4. Métricas da corrida

### Métrica principal: Ranked Probability Score (RPS)

O RPS penaliza a distribuição prevista levando em conta a ordem das categorias. Um erro de probabilidade que desloca a previsão para posições distantes tende a ser mais penalizado do que um erro para posições próximas.

Para cada piloto i, seja F_i(k) a soma da probabilidade de terminar entre 1º e kº. Seja I_i(k) igual a 1 quando há uma posição oficial até k e 0 nos demais casos. Quando o resultado é S, I_i(k) vale 0 em todos os limiares.

```text
RPS_i = (1/N) × soma de (F_i(k) − I_i(k))², para k = 1, …, N
RPS_GP = média dos RPS_i entre todos os candidatos do GP
RPS_final = média dos RPS_GP entre todos os GPs avaliados
```

São N limiares para N+1 categorias; F_i(N) = 1 − P_i(S). Menor RPS é melhor. Cada GP recebe o mesmo peso no agregado, evitando uma média direta de todas as linhas ou uma média simples de médias anuais com números diferentes de corridas.

### Indicadores complementares

| Métrica | Convenção | Direção | Papel |
| --- | --- | --- | --- |
| Brier de vitória | Soma dos erros quadráticos de P(1º) entre os candidatos | Menor | Desempata |
| Brier de pódio | Soma dos erros quadráticos de P(1º a 3º), dividida por 3 | Menor | Pode vetar o desempate |
| Kendall τ-b | Associação entre ordem prevista e oficial; S empatados após os classificados | Maior | Medida oficial da ordem; não decide |
| Brier de S | Média dos erros quadráticos de P(S) entre os candidatos | Menor | Explica |
| Top-3 e Top-5 | Tamanho da interseção dos conjuntos previstos e oficiais dividido por k | Maior | Explica |
| Erro absoluto médio de posição | Média do erro da ordem pontual somente entre classificados; reportar cobertura | Menor | Explica |
| Faixa central de 80% | Quantis de 10% e 90% da posição, condicionados à classificação | Comparar cobertura observada e nominal | Explica |

O Kendall aparece em toda comparação, mas não decide, porque só vê a ordem. Duas previsões com a mesma ordem têm o mesmo Kendall, mesmo que uma dê 20% de chance ao favorito e a outra, 50%.

Avaliar calibração comparando as probabilidades previstas com frequências observadas. O relatório de cada execução faz isso para vitória, pódio e S, em seis faixas de chance, com o número de casos de cada uma, e para a vitória do favorito de cada GP. Uma faixa com poucos casos diz pouco. Boa ordenação não implica boa calibração. A cobertura das faixas condicionais deve indicar quantos classificados foram considerados.

As métricas estão em [metrics.py](../src/f1_prediction/evaluation/metrics.py), as comparações em [comparison.py](../src/f1_prediction/evaluation/comparison.py) e a calibração em [calibration.py](../src/f1_prediction/evaluation/calibration.py). As distribuições estão em [plackett_luce.py](../src/f1_prediction/models/plackett_luce.py) e [baselines.py](../src/f1_prediction/models/baselines.py). Diagnósticos adicionais exigem implementação e validação próprias.

## 5. Comparações controladas e incerteza

Para atribuir diferenças a uma mudança, comparar referências e alternativas nos mesmos GPs, candidatos, corte, desfecho e informações comuns. Se uma fonte ou variante perder cobertura, registrar as exclusões, apresentar o resultado no conjunto pareado e não comparar médias de universos diferentes como se fossem equivalentes.

- Definir a referência e a comparação primária antes de ver os resultados. Alterar um componente principal por vez quando a pergunta for seu efeito.
- Manter o mesmo histórico inicial, restrições, critério de ajuste e orçamento de busca quando pertinente.
- Registrar sementes, configuração e repetições. Em comparações estocásticas, usar sementes pareadas; elas medem sensibilidade à aleatoriedade, não criam observações independentes.
- Reportar o agregado, as temporadas separadamente, as diferenças por GP, diagnósticos de calibração, cobertura e tempo de execução.
- Distinguir análises exploratórias de comparações confirmatórias. Em famílias de muitos testes, definir antecipadamente a comparação principal e a estratégia para multiplicidade; não selecionar conclusões apenas por intervalos favoráveis.

Para cada indicador em que menor é melhor, o ganho por GP é **referência − alternativa**. No Kendall, em que maior é melhor, a conta se inverte. Ganho positivo sempre favorece a alternativa.

Estimar o intervalo de 95% para o ganho médio por reamostragem pareada em blocos cronológicos dentro de cada temporada, porque corridas próximas se parecem. A convenção é:

- blocos de cinco GPs seguidos, sorteados dentro da própria temporada;
- o bloco que passa do fim da temporada continua no começo dela, e o último é cortado para manter o número de GPs do ano;
- um milhão de reamostragens, com a semente 20261224 e os mesmos sorteios para todas as métricas.

Qualquer alteração precisa ser justificada e registrada antes de ver o resultado. Os intervalos representam incerteza no desenho escolhido, não garantia de desempenho em qualquer temporada futura.

## 6. Regra de adoção

Usar os valores antes do arredondamento e aplicar os passos abaixo na ordem. Seja LI o limite inferior e LS o limite superior do intervalo pareado de 95% do ganho do respectivo indicador.

| Passo | Condição | Decisão |
| --- | --- | --- |
| 1. Prioridade ao RPS | Ganho médio de RPS ≥ 0,001 **e** LI do RPS > 0 | Adotar por RPS |
| 2. Vitória como desempate | Se o passo 1 não ocorreu: LI do RPS > −0,001 **e** LI do Brier de vitória > 0 **e** LS do Brier de pódio ≥ 0 | Adotar pela melhora de vitória |
| 3. Caso restante | Qualquer condição anterior não satisfeita | Manter a referência |

No passo 1, relatar explicitamente eventuais perdas em outros indicadores; a regra dá prioridade ao RPS. No passo 2, o pódio veta a adoção quando o limite superior do ganho é estritamente negativo. A ausência desse veto não prova ausência de prejuízo. Se não houver evidência suficiente, manter a referência não significa declarar equivalência.

O limiar de 0,001 é um critério prático sobre o ganho médio observado; a condição LI > 0 não demonstra que o ganho populacional é de pelo menos 0,001. A regra substitui a tabela anterior de equivalência da v1.9. Não reclassificar resultados históricos como aprovados sem aplicar a regra às diferenças pareadas.

Registrar a decisão, o motivo, os intervalos, as perdas, as limitações e o identificador da execução. O método candidato só integra a referência seguinte após a decisão. A regra está em [comparison.py](../src/f1_prediction/evaluation/comparison.py), e o relatório de cada execução mostra o resultado.

## 7. Campeonato

A previsão de campeonato tem o mesmo compromisso temporal, mas um objeto distinto: a classificação final de pilotos e construtores e a chance de cada título a partir do ponto atual da temporada.

É necessário partir dos pontos realmente conhecidos no instante da projeção e gerar cenários conjuntos para os eventos restantes, respeitando as regras de pontuação, Sprints, desempate, calendário e participantes. A distribuição marginal da próxima corrida não determina sozinha uma distribuição conjunta de campeonato. As simulações deverão respeitar a exclusividade das posições, a soma de pontos das equipes e as incertezas sobre eventos ainda desconhecidos.

**Protocolo específico a desenvolver e congelar antes de utilizar anos reservados para essa finalidade:** instante de divulgação ao longo do GP, tratamento do calendário futuro e de mudanças de escalação, evolução de forças, dependências entre corridas, número de simulações, regras especiais, métricas e critério de adoção. São candidatos de avaliação o Brier de título para pilotos e construtores separadamente, a qualidade das distribuições de pontos e posições finais e a calibração em temporadas distintas. Projeções de uma mesma temporada são dependentes e não equivalem a observações independentes. A regra numérica da seção 6 aplica-se à previsão da corrida, não constitui ainda uma regra aprovada para campeonato.

## 8. Rastreabilidade e testes

Cada comparação deve identificar o commit, a configuração, a versão e os hashes das entradas, o recorte e o corte UTC, o universo elegível, o método, o ambiente, as sementes, as previsões e as métricas. O plano de registro está em [projeto.md](projeto.md#7-organização-e-reprodução-dos-experimentos).

Priorizar testes automatizados para:

- chaves, elegibilidade, horários e disponibilidade de variáveis;
- distinção de posição numérica, S, DNS, DSQ e DNF;
- normalização e consistência das distribuições, inclusive casos extremos;
- cálculos das métricas e agregação por GP;
- ajuste cronológico e ausência de informação futura;
- conciliação de fontes, controles de reproduções e bloqueio de acesso a anos reservados.

O PL global e a previsão de todos iguais são os da v1.9. A média das cinco últimas e o grid [mudaram de conta](projeto.md#a-conta-do-grid-e-da-média-das-cinco-últimas) em 30/12/2026, pela regra de adoção. O protocolo deve evoluir junto com o código, de maneira explícita, sem mudar as regras silenciosamente em resposta a resultados desfavoráveis.
