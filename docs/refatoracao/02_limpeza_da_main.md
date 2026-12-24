# Refatoração — etapa 02: limpeza da main

Data: 24/12/2026. Continua a [etapa 01](01_preservacao_e_inventario.md).

## O que mudou

| Área | Mudança |
| --- | --- |
| Base e métricas | Entram `src/etapa0`, `data/etapa_0`, os testes e os documentos da v1.9. O dicionário de siglas dos pilotos passou, sem alteração, para `src/etapa0/pilotos.py` |
| OpenF1 | Entra a coleta central de julho. Saem 357 arquivos soltos, idênticos aos das pastas por ano, e `cache.py` passa a ler essas pastas |
| Código antigo | Saem `src/engine`, `src/models`, `src/evaluation`, `src/data`, as pastas `src/pipeline_*`, `src/Teste MCMC` e os testes que só cobriam esse código |
| Notebooks | Saem o 04, o 05, o 06 e o 07 |
| Artigos | Saem os 16 PDFs e ficam os links |
| Dependências | Uma lista só, sem PyTorch |

A `main` passou de 28,5 MB para 4,3 MB. Tudo o que saiu continua no histórico e nas tags listadas no [README](../../README.md#versões-anteriores).

## Conferência

| Verificação | Resultado |
| --- | --- |
| Arquivos que saíram | Os 464 estão, idênticos, na tag `legado/pipelines-1-a-3` |
| Testes | 60 passaram: 51 da base, 5 da OpenF1 e 4 do registro de execuções |
| Referências | RPS de 0,13064 para o grid e 0,13485 para o Plackett–Luce, iguais aos da v1.9 |
| Antes e depois da limpeza | As sete tabelas, em CSV e Parquet, e a inspeção de 2024 saíram idênticas byte a byte |
| Coleta da OpenF1 sem rede | As tabelas de 2023 e 2024 e o contexto das 46 corridas foram refeitos com os mesmos valores |
| Pipelines 1 e 2, pela tag `legado/etapa-0-v1.9` | RPS de 0,1354 em 2023 e 0,1382 em 2024. O publicado era 0,1354 e 0,1384 |
| M0 em 2024, pela mesma tag | RPS de 0,1412 e, com os pilotos da execução publicada, 0,1271. O publicado era 0,1270 |
| Cópia independente | Pacote Git com todos os branches e pull requests, restaurado e conferido. SHA-256 `7db182be781aace2eb8345cc0df41082ca56f47692f632f5be909732233afa4f` |

Ambiente: Windows 11, Python 3.12.10, numpy 2.5.5, pandas 3.1.2, PyYAML 6.0.5, pyarrow 27.0.0 e pytest 9.2.0. Nenhuma métrica foi calculada em 2025, e nenhum resultado de 2026 foi aberto.

## Pendências

- [ ] O notebook 02 dá erro no Windows. Em 2022, a busca por `*raceResults.csv` encontra também o arquivo das Sprints. O erro é anterior à limpeza.
- [ ] A lista de links não tem os artigos 05 a 09, que estão em [leituras](../leituras.md). Dos 11 links externos, 7 abriram e 4 não responderam ao teste automático (AMS, Microsoft e Newcastle).
- [ ] O sincronizador da OpenF1 ainda aceita baixar 2026. Falta uma trava.
- [ ] O plano e o protocolo em `docs/` e o notebook 03 descrevem versões anteriores às decisões de 24/12/2026.
