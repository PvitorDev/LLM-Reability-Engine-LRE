# Fase 3 — progresso das etapas 1 e 2

## Escopo executado

Implementadas somente as etapas 1 e 2 aprovadas:

1. **Contratos e isolamento tenant/sessão**
   - As operações de sessão exigem `tenant_id` e `session_id`.
   - O armazenamento usa a chave composta `(tenant_id, session_id)`.
   - O mesmo `session_id` pode existir em tenants distintos sem compartilhar mensagens.
   - IDs vazios ou com espaços externos são rejeitados.
   - Testes cobrem leitura, escrita, remoção e isolamento entre tenants.

2. **Token budget**
   - `TokenCounter` recebe a tupla completa de mensagens candidatas, incluindo papéis, em vez de contar cada mensagem separadamente.
   - A contagem continua fornecida pelo consumidor; não há tokenizer ou estimativa genérica no LRE.
   - A seleção determinística por prioridade aceita uma mensagem apenas quando a contagem do contexto candidato cabe no orçamento.
   - Mensagens críticas que, sozinhas, excedem o orçamento causam erro sem alterar a sessão.
   - Contagens inválidas são rejeitadas.

## Arquivos

Alterados nesta execução:

- `src/lre/context.py`
- `tests/unit/test_context.py`
- `docs/fase3-progresso.md` (novo)

Já estavam modificados ou não rastreados antes desta execução e não foram alterados por estas etapas:

- `README.md`
- `src/lre/__init__.py`
- `src/lre/core/__init__.py`
- `src/lre/core/exceptions.py`

## Comandos e resultados reais

Todos os comandos abaixo foram executados com Python 3.13.17, Pytest 8.4.2 e pytest-asyncio 0.26.0. O teste de contrato Embedded é pulado intencionalmente quando o extra `server` está instalado.

### Etapa 1 — tenant/sessão

Comandos:

```text
python -m pytest -p no:cacheprovider -q
python -m ruff check .
python -m mypy src tests
```

A primeira execução falhou por uma importação `uuid4` removida acidentalmente durante a alteração: **5 failed, 56 passed, 1 skipped**; Ruff apontou `F821 Undefined name uuid4` e MyPy reportou dois erros (`name-defined` e `no-any-return`). A importação foi restaurada e os três comandos foram executados novamente:

- Pytest: **61 passed, 1 skipped, 1 warning**.
- Ruff: **All checks passed!**
- MyPy: **Success: no issues found in 32 source files**.

### Etapa 2 — token budget

Os mesmos três comandos foram executados após a alteração do contador para o contexto completo:

- Pytest: **62 passed, 1 skipped, 1 warning**.
- Ruff: **All checks passed!**
- MyPy: **Success: no issues found in 32 source files**.

O aviso em ambas as execuções foi `StarletteDeprecationWarning` sobre o uso de HTTPX com `starlette.testclient`; não causou falha.

## Pendências — etapas 3 em diante não iniciadas

- Modelar itens críticos estruturados e preservar/verificar identificadores, estado, obrigações, restrições e decisões.
- Cobrir conteúdo de usuário/documentos/modelos como dado não confiável, inclusive testes de prompt injection.
- Mudar a compactação atual, que ainda remove do histórico as mensagens não selecionadas; implementar retenção, purge/TTL e razões de descarte sem registrar conteúdo.
- Definir e implementar persistência opcional com o modo em memória como padrão e sem gravação automática.
- Integrar o contexto ao `ReliabilityEngine` sem criar event loop próprio.
- Executar os critérios de aceite completos da Fase 3 e emitir o PHASE REPORT final.

O isolamento depende de o chamador fornecer um `tenant_id` confiável; o SDK não autentica tenants. O limite de tokens é relativo ao contador injetado, que deve corresponder ao provider/modelo usado. Nenhum benchmark de desempenho foi executado.

Nenhuma atividade da Fase 4 foi iniciada. Os itens de endurecimento dos providers e distribuição permanecem separados. A suíte em Python 3.12 continua pendente porque esse interpretador não está instalado; os resultados acima não afirmam compatibilidade testada com Python 3.12.

Nenhum commit, push, checkout, switch, stash, reset ou clean foi executado.
