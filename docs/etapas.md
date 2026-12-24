# Plano de pesquisa · Etapas 0 a 8

[Início](../README.md) · [Protocolo](protocolo.md) · [Modelo de registro](experimento.md)

> **Este é o plano da v1.9.** As decisões de 24/12/2026 mudaram o objetivo e as etapas. O texto abaixo ainda será atualizado.

**Situação atual.** A Etapa 0 prepara a medição e aguarda aceite local. A Etapa 1 compara três pipelines. O Pipeline 4 é desenvolvido nas Etapas 2–6. O número do notebook indica ordem de leitura.

| Etapa | Pergunta e comparação | Evidência de saída |
| --- | --- | --- |
| 0 · Referências | A base e as métricas reproduzem os controles? | [Conferência](validacao_etapa0.md), execução local e aceite |
| 1 · P1–P3 | Qual componente explica a mudança de desempenho? | Comparações pareadas, cobertura e referência escolhida para P4 |
| 2 · Risco | Risco individual de S supera a taxa comum? | Brier de S, calibração e RPS. Investigar causas e sobrevivência só após auditar rótulos |
| 3 · Piloto e equipe | Separar efeitos centrados melhora o PL regularizado? | Penalização selecionada no passado, conexão entre equipes e desempenho por temporada |
| 4 · Variáveis | O que cada família acrescenta ao grid? | Inventário de disponibilidade UTC e retirada de uma família por vez |
| 5 · CLONALG | A busca supera alternativas com o mesmo orçamento? | Comparação aleatória e bayesiana, avaliações, tempo e variabilidade. Buscar variáveis, meia-vida e penalizações |
| 6 · RankGAM | O contexto melhora o PL aditivo? | Comparação com PL contextual e gráficos de efeitos. Variante independente exige perda ou treino distinto |
| 7 · Avaliação | As escolhas congeladas se sustentam? | Protocolo registrado, retrospectiva de 2025 e teste único de 2026 relatados separadamente |
| 8 · Entrega | Terceiros conseguem reproduzir cada conclusão? | Manuscrito, mapa de tabelas e figuras, reprodução limpa e defesa |

## Primeira tarefa após o aceite

Criar uma configuração comum que fixe corte, lista de GPs, participantes, histórico, sementes e métricas. Gerar a tabela de chaves antes de rodar os modelos e comparar a cobertura de cada variante. Explicar perdas de cobertura antes de interpretar diferenças.

1. **P1 · Mallows e PL.** Ligar e desligar somente o agrupamento, com pelo menos 20 sementes pareadas. Comparar cada variante ao grid e ao PL global.
2. **P2 · Monte Carlo.** Manter forças e parâmetros de P1 fixos. Comparar simulação ao cálculo exato, medir erro numérico, variação por semente e tempo.
3. **P3 · OpenF1.** Mapear ano e rodada para a sessão correspondente. Nas provas comuns, variar apenas a fonte. Depois, na mesma fonte e instante, medir a inclusão do grid. Publicar discrepâncias e exclusões.

Repetir os controles A0/A1 (ajuste global), B0/B1 (com posição) e C1 (com posição sem DNF). O sufixo 1 indica risco comum de S. Preservar posições oficiais na avaliação. Comparar grid linear e logarítmico com e sem histórico. Relatar ambos, inclusive em resultado inconclusivo.

## Evolução dos notebooks

00–02 documentam o protocolo atual. O próximo, 03, deverá ler o identificador da execução e descobrir modelos e saídas disponíveis, apontando arquivos ausentes. Antes de alterar 04–07, preservar os resultados históricos. Em cada análise, registrar pergunta, versão, parâmetros, comparação agregada, exemplo por GP, incerteza e limites. Reutilizar as métricas de [src/etapa0](../src/etapa0/).

O estudo aprofundado das [13 leituras](leituras.md) acompanha a entrada no P4. Henderson e Kirrane (2018) e van Kesteren e Bergkamp (2023) são leituras complementares pendentes.
