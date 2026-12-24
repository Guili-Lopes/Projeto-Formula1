# Protocolo v1.9 · Da previsão à decisão

[Início](../README.md) · [Dicionário](dados.md) · [Plano](etapas.md)

> **Este é o protocolo da v1.9.** As decisões de 24/12/2026 mudaram a regra de adoção e incluíram a previsão do campeonato. O texto abaixo ainda será atualizado.

## Participantes e tempo · D1, D2, D4 e D8

1. Fixar ano, rodada, cenário e instante UTC. Antes da classificação, usar somente informação anterior à sessão. No cenário principal, usar a primeira publicação do grid final da FIA. Revisões posteriores ficam no histórico de auditoria.
2. Selecionar os N elegíveis naquele instante. Uma retirada conhecida antes do corte exclui o piloto. DNS posterior e DSQ continuam no denominador.
3. Prever uma distribuição sobre 1, …, N e **S** (sem posição oficial). Após a corrida, preservar toda posição numérica oficial, mesmo em caso de abandono. Usar S quando a posição faltar.
4. Medir o GP e só depois incorporar seu resultado. Os anos 2019–2020 formam o histórico inicial. Durante 2021–2024, ajustes e escolha de parâmetros usam apenas dados anteriores à previsão.
5. Congelar as escolhas antes de avaliar retrospectivamente 2025. Só depois o ano pode integrar o histórico. Executar 2026 uma única vez, com [registro de acesso](registro_acesso_reservados.md). Uma previsão prospectiva exige registro anterior ao evento.

## Métricas · D3

Para um piloto, F(k) soma as probabilidades da primeira até a k-ésima posição. O indicador I(k) vale 1 quando há posição oficial até k e 0 nos demais casos. Em S, todos os indicadores são zero.

**RPS individual** = soma de (F(k) − I(k))² para k de 1 a N, dividida por N. A categoria S fica depois de N. A probabilidade de S é 1 − F(N). Fazer a média entre elegíveis de cada GP e depois entre GPs. Evitar a média direta de todas as linhas e a média simples das médias anuais.

| Indicador | Convenção do projeto | Direção |
| --- | --- | --- |
| Brier de vitória | Soma dos erros quadráticos individuais de P(1º) | Menor |
| Brier de pódio | Soma para P(1º a 3º), dividida por três | Menor |
| Brier de S | Média dos erros quadráticos de P(S) | Menor |
| Kendall τ-b | Empatar S depois dos classificados | Maior |
| Top-3 e Top-5 | Tamanho da interseção dos conjuntos dividido por k | Maior |
| Erro de posição | Média do erro absoluto entre classificados, com cobertura reportada | Menor |
| Faixa central de 80% | Quantis 10% e 90% condicionados à classificação | Comparar cobertura observada e nominal |

A ordem prevista vem da posição esperada com S valendo N+1 nesse cálculo. O desempate usa grid quando disponível e código do piloto. O uniforme não tem ordem. Consulte [métricas](../src/etapa0/metricas.py) e [modelos](../src/etapa0/modelos.py).

## Referências e extensões · D5 a D7 e D9 a D13

As quatro referências anteriores à classificação são uniforme com S, GP anterior, média de cinco participações e PL global. O cenário principal acrescenta grid. Na Etapa 0 o risco de S é comum. Para ajustar ritmo, exigir posição e ausência de DNF. Manter DNF classificado na avaliação. Escalas e histórico estão no [manual](etapa_0.md).

O [plano](etapas.md) separa efeito do agrupamento, simulação, fonte, grid, risco, regularização e contexto. Eventos da própria corrida não são preditores. Os efeitos estimados de piloto e equipe descrevem associação, sem interpretação causal.

## Regra de adoção

Comparar os mesmos GPs e candidatos. Ganho = RPS da referência − RPS da alternativa em cada GP. Estimar intervalo de 95% para a média com reamostragem pareada em blocos de cinco GPs dentro de cada temporada. Usar um milhão de reamostragens na análise definitiva, registrar semente e tratamento dos blocos nas bordas.

| Resultado | Condição | Decisão |
| --- | --- | --- |
| Melhora | Ganho médio ≥ 0,001 e intervalo todo acima de zero | Adotar |
| Equivalência | Intervalo inteiro em [−0,001, +0,001] | Usar Briers de vitória e pódio. Em empate, manter o mais simples |
| Piora | Intervalo todo negativo e fora da condição de equivalência | Rejeitar |
| Inconclusivo | Demais situações | Só usar Briers se o limite inferior for estritamente maior que −0,001. Caso contrário, manter a referência |

Para o desempate, exigir também intervalo de 95% que exclua zero. Registrar divergências entre Briers. As médias descritivas da Etapa 0 não constituem um teste de adoção.

## Rastreabilidade · D14

Registrar decisões e fichas no caderno de pesquisa. Versionar código, configurações, testes e instruções no GitHub. Vincular cada conclusão ao commit, à execução e às entradas, seguindo a [ficha](experimento.md).
