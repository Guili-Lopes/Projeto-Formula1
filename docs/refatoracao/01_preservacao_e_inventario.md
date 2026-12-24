# Refatoração — etapa 01: preservação e inventário

Data de referência: 24/12/2026.

Objetivo: preservar o histórico recuperável antes de reorganizar o projeto pessoal de previsão probabilística de corridas e do campeonato da Fórmula 1. A etapa não altera algoritmos, resultados ou dados.

## Referências históricas do GitHub

Inventário obtido das árvores completas dos commits, sem leitura dos resultados reservados de 2025/2026. Os números abaixo contam arquivos versionados (blobs), não diretórios.

| Branch na data de referência | Commit | Arquivos | Papel |
| --- | --- | ---: | --- |
| `main` | [45a7453](https://github.com/Guili-Lopes/Projeto-Formula1/tree/45a7453981bb68ef1d9c787afb55995724c6ebd2) | 523 | Estado anterior à nova refatoração |
| `feature/fase-0-pipeline-cientifico` | [c2ccda8](https://github.com/Guili-Lopes/Projeto-Formula1/tree/c2ccda87309f229722cbabd55fa02537eb8f52d2) | 523 | Referência histórica do pipeline científico |
| `reestruturacao/etapa-1-inventario-e-protecao` | [eb3f4a3](https://github.com/Guili-Lopes/Projeto-Formula1/tree/eb3f4a34c96d3a15d57a90babc6e66113107dc78) | 526 | Inventário anterior |
| `reestruturacao/etapas-2-a-8` | [3de44c0](https://github.com/Guili-Lopes/Projeto-Formula1/tree/3de44c0ec29ddcf699a331ab7b54b081576e1018) | 965 | Implementação da reestruturação anterior |
| `tcc/etapa-0-documentacao-v1.9` | [ae8c501](https://github.com/Guili-Lopes/Projeto-Formula1/tree/ae8c501eb70fba7c8f22376c5a38d90f499a0397) | 550 | Protocolo, controle por GP e reprodutor da v1.9 |

A branch `backup/pre-refatoracao-2026-12-24` aponta para o mesmo commit inicial da `main` (45a7453981bb68ef1d9c787afb55995724c6ebd2). Por decisão do autor, toda a refatoração será realizada diretamente na `main`, sem pull requests ou branches novas. As demais branches serão excluídas pelo autor; a exclusão deve ocorrer somente após validação de cópia independente que preserve as respectivas referências. Os hashes listados identificam as versões, mas não garantem recuperação futura no GitHub após exclusão das referências. Uma branch de backup no mesmo repositório não substitui uma cópia independente.

## Inventário da main anterior

| Área | Arquivos | Encaminhamento |
| --- | ---: | --- |
| artigos/ | 17 (16 PDFs) | Criar catálogo autor, título, ano, versão e link de origem; conservar referência histórica, respeitando direitos de distribuição. |
| data/ | 397 | Inventariar fontes, versões, cobertura, proveniência e dependências; não abrir janelas reservadas para escolher modelos. |
| notebooks/ | 8 | Preservar versões originais e identificar o que será reaproveitado. |
| src/ | 93 | Mapear dependências e reutilização; não apagar o reprodutor antes de verificar a recuperação. |
| tests/ | 5 | Preservar testes e baselines antes de definir os novos critérios de regressão. |
| Raiz | 3 | Revisar README, dependências e gitignore na nova estrutura. |

Na v1.9, foram identificados `data/etapa_0/controle_por_gp.csv`, os demais arquivos de controle, os módulos de `src/etapa0/`, os testes `tests/test_etapa0_*.py`, `requirements-etapa0.txt` e os documentos `docs/protocolo.md` e `docs/etapa_0.md`. A árvore histórica também inclui as dependências legadas. A presença no Git não equivale à confirmação de reprodução local.

## Antes de qualquer retirada da main

- [x] Confirmar os commits e árvores das cinco branches históricas.
- [x] Criar e conferir a referência de backup da main.
- [ ] Gerar e validar cópia Git independente, incluindo as referências históricas; verificar restauração.
- [ ] Conferir dependências e reprodutibilidade do legado e da v1.9, inclusive artefatos ignorados pelo Git.
- [ ] Consolidar o catálogo bibliográfico com links de origem e confirmar as versões consultadas.
- [ ] Registrar o plano de migração e suas verificações antes de remover arquivos da main.

A tentativa de acesso Git local não pôde concluir por falha na validação TLS; a verificação acima ocorreu via API do GitHub. Ainda não houve restauração local nem execução de testes nesta etapa.

## Direção científica acordada

O foco é a qualidade e confiabilidade do modelo para previsão de corridas e do campeonato. Nenhum método candidato é obrigatório no modelo final: permanece se vencer segundo o protocolo. Mallows será testado inicialmente somente no Pipeline 1 e, caso vença, será habilitado para comparação nos Pipelines 2 e 3. A referência sem agrupamento permanece como controle. O protocolo consolidado deverá ser registrado antes de abrir a conferência reservada.
