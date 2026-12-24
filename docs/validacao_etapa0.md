# Etapa 0 · Evidências e aceite

[Início](../README.md) · [Comandos e artefatos](etapa_0.md)

## Reprodução de desenvolvimento · 24/12/2026

Base Git `659ae5c` com os 19 arquivos da entrega v1.9 incorporados em `bef42f4`. A execução ocorreu em uma cópia de trabalho fora do Git, por isso o campo de commit do manifesto local é nulo. As saídas incorporadas aos cadernos da v1.9, guardados na tag `legado/etapa-0-v1.9`, correspondem a `referencias_desenvolvimento_seed42_20261224T173035348683Z`. O diretório de artefatos é local e deve ser regenerado.

- Linux, Python 3.12.16, NumPy 2.3.5, pandas 2.2.3 e PyYAML 6.0.3. Corte grid_final, semente 42.
- 51 testes da Etapa 0 e 16 testes anteriores passaram. Os 15 controles tiveram desvio máximo de 0,00000101, abaixo da tolerância de 0,00001.
- 165 ocorrências conciliadas em 86 GPs. Cinco retiradas documentadas. Sargeant já faltava no CSV da Austrália de 2024, o que explica as quatro exclusões efetivas.
- A execução de referência recebida foi `referencias_desenvolvimento_seed42_20261224T155411037201Z`. A diferença máxima absoluta de RPS por GP entre as duas execuções ficou abaixo de 0,000000002.

| Período | GPs | Linhas | Elegíveis após grid | Com posição | S |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2019–2020 | 38 | 760 | 760 | 659 | 101 |
| 2021–2024 | 90 | 1.799 | 1.795 | 1.585 | 210 |
| Total | 128 | 2.559 | 2.555 | 2.244 | 311 |

## RPS médio por GP

| Referência | Antes da classificação | Após grid |
| --- | ---: | ---: |
| Uniforme com S | 0,17725 | 0,17695 |
| GP anterior | 0,15441 | 0,15421 |
| Cinco participações | 0,14073 | 0,14060 |
| PL global | 0,13499 | 0,13485 |
| Grid | Indisponível | 0,13064 |

O grid obteve o menor RPS médio após sua publicação. O PL global teve Brier de vitória menor (0,7396 contra 0,8005). A pergunta sobre combinar informações segue aberta.

**Sensibilidade ao horário reconstruído.** Excluindo apenas a contribuição da Grã-Bretanha de 2021 da média, os 89 GPs restantes dão 0,13070 para grid e 0,13475 para PL. A ordem permanece. Esse diagnóstico mantém o histórico de ajuste e não testa outro horário de publicação.

## Legado e pendências

O relatório da entrega anterior aponta RPS de 0,1412 para M0 em 2024 e 0,1271 ao reconstruir o universo de pilotos da execução publicada. O valor publicado era 0,1270. O universo incluía códigos de uma temporada posterior. O comando `m0_publicado` usa códigos fixos para investigar esse efeito. Esses números pertencem ao protocolo antigo e não entram na tabela acima.

- [ ] Conferir a referência anterior à mudança e a tag local de preservação. Registrar commit, estado do Git e identificador da execução no PC.
- [x] Repetir os testes e os três comandos de legado em separado. Feito em 24/12/2026, com os comandos de legado rodados pela tag `legado/etapa-0-v1.9`. Resultados e ambiente na [conferência da limpeza](refatoracao/02_limpeza_da_main.md).
- [ ] Conferir os totais, os casos sobrepostos e os 24 GPs de `inspecao_2024.md` com a versão local.
- [ ] Completar ou explicitar lacunas de procedência, datas e termos de uso dos CSVs. Confirmar o mapeamento de eventos para P3 antes de mudar a fonte.
- [ ] Registrar a decisão do autor no caderno de pesquisa antes de iniciar a Etapa 1.
