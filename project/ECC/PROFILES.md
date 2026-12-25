# ECC — функциональные профили для ChatGPT

Статус: маршрутизация по проверенным метаданным.
Полная содержательная совместимость не установлена.

## Обязательные правила

- Профиль выбирается по текущему пункту TODO.
- Профиль не является самостоятельным планом работ.
- Перед применением необходимо прочитать исходный документ.
- AGENTS.md и согласованные требования проекта приоритетны.
- Агенты ECC используются как методические инструкции.
- Не имитировать запуск агентов, hooks и недоступных инструментов.
- Не устанавливать внешние зависимости автоматически.
- Не создавать дубликаты проектной документации.
- Оригинальные файлы ECC сохраняются неизменными.

## Общие правила ECC

- [rules/common/code-review.md](rules/common/code-review.md)
- [rules/common/coding-style.md](rules/common/coding-style.md)
- [rules/common/development-workflow.md](rules/common/development-workflow.md)
- [rules/common/git-workflow.md](rules/common/git-workflow.md)
- [rules/common/patterns.md](rules/common/patterns.md)
- [rules/common/performance.md](rules/common/performance.md)
- [rules/common/security.md](rules/common/security.md)
- [rules/common/testing.md](rules/common/testing.md)

## CORE

Назначение: Общие инженерные задачи.

Ограничение: Не расширять объём работ ради дополнительных проверок.

### Навыки

- [skills/coding-standards/SKILL.md](skills/coding-standards/SKILL.md)
- [skills/error-handling/SKILL.md](skills/error-handling/SKILL.md)
- [skills/search-first/SKILL.md](skills/search-first/SKILL.md)
- [skills/verification-loop/SKILL.md](skills/verification-loop/SKILL.md)
- [skills/contract-first/SKILL.md](skills/contract-first/SKILL.md)
- [skills/change-impact/SKILL.md](skills/change-impact/SKILL.md)

### Методические роли

- [agents/code-reviewer.md](agents/code-reviewer.md)
- [agents/silent-failure-hunter.md](agents/silent-failure-hunter.md)

## PROJECT

Назначение: Планирование и архитектурные решения.

Ограничение: Не заменять действующий TODO и проектные документы.

### Навыки

- [skills/intent-driven-development/SKILL.md](skills/intent-driven-development/SKILL.md)
- [skills/context-and-decisions/SKILL.md](skills/context-and-decisions/SKILL.md)
- [skills/architecture-decision-records/SKILL.md](skills/architecture-decision-records/SKILL.md)

### Методические роли

- [agents/planner.md](agents/planner.md)
- [agents/architect.md](agents/architect.md)
- [agents/code-architect.md](agents/code-architect.md)
- [agents/code-explorer.md](agents/code-explorer.md)

## RESEARCH

Назначение: Научные исследования и публикации.

Ограничение: Не выдумывать источники, цитаты и результаты.

### Навыки

- [skills/research-ops/SKILL.md](skills/research-ops/SKILL.md)
- [skills/deep-research/SKILL.md](skills/deep-research/SKILL.md)
- [skills/scientific-db-openalex-database/SKILL.md](skills/scientific-db-openalex-database/SKILL.md)
- [skills/scientific-thinking-literature-review/SKILL.md](skills/scientific-thinking-literature-review/SKILL.md)
- [skills/scientific-thinking-scholar-evaluation/SKILL.md](skills/scientific-thinking-scholar-evaluation/SKILL.md)

## BENCHMARK

Назначение: Измеряемая оптимизация и производительность.

Ограничение: Не менять baseline, данные, метрики и условия сравнения.

### Навыки

- [skills/benchmark-optimization-loop/SKILL.md](skills/benchmark-optimization-loop/SKILL.md)
- [skills/data-throughput-accelerator/SKILL.md](skills/data-throughput-accelerator/SKILL.md)
- [skills/latency-critical-systems/SKILL.md](skills/latency-critical-systems/SKILL.md)

### Методические роли

- [agents/performance-optimizer.md](agents/performance-optimizer.md)

## CPP

Назначение: Разработка и тестирование C++.

Ограничение: Сохранять алгоритм, семантику и согласованные ограничения.

### Навыки

- [skills/cpp-coding-standards/SKILL.md](skills/cpp-coding-standards/SKILL.md)
- [skills/cpp-testing/SKILL.md](skills/cpp-testing/SKILL.md)

### Методические роли

- [agents/cpp-reviewer.md](agents/cpp-reviewer.md)
- [agents/cpp-build-resolver.md](agents/cpp-build-resolver.md)

### Языковые правила

- [rules/cpp/coding-style.md](rules/cpp/coding-style.md)
- [rules/cpp/patterns.md](rules/cpp/patterns.md)
- [rules/cpp/security.md](rules/cpp/security.md)
- [rules/cpp/testing.md](rules/cpp/testing.md)

## PYTHON

Назначение: Разработка и тестирование Python.

Ограничение: Не вводить зависимости и рефакторинг без необходимости.

### Навыки

- [skills/python-patterns/SKILL.md](skills/python-patterns/SKILL.md)
- [skills/python-testing/SKILL.md](skills/python-testing/SKILL.md)

### Методические роли

- [agents/python-reviewer.md](agents/python-reviewer.md)

### Языковые правила

- [rules/python/coding-style.md](rules/python/coding-style.md)
- [rules/python/fastapi.md](rules/python/fastapi.md)
- [rules/python/patterns.md](rules/python/patterns.md)
- [rules/python/security.md](rules/python/security.md)
- [rules/python/testing.md](rules/python/testing.md)

## DATABASE

Назначение: СУБД, SQL, индексы и миграции.

Ограничение: Проверять возможности конкретной версии СУБД.

### Навыки

- [skills/postgres-patterns/SKILL.md](skills/postgres-patterns/SKILL.md)
- [skills/mysql-patterns/SKILL.md](skills/mysql-patterns/SKILL.md)
- [skills/database-migrations/SKILL.md](skills/database-migrations/SKILL.md)
- [skills/clickhouse-io/SKILL.md](skills/clickhouse-io/SKILL.md)
- [skills/redis-patterns/SKILL.md](skills/redis-patterns/SKILL.md)

### Методические роли

- [agents/database-reviewer.md](agents/database-reviewer.md)

## ML

Назначение: Машинное обучение, ранжирование и RAG.

Ограничение: Не менять модель, данные, метрики и методологию без согласования.

### Навыки

- [skills/mle-workflow/SKILL.md](skills/mle-workflow/SKILL.md)
- [skills/pytorch-patterns/SKILL.md](skills/pytorch-patterns/SKILL.md)
- [skills/recsys-pipeline-architect/SKILL.md](skills/recsys-pipeline-architect/SKILL.md)

### Методические роли

- [agents/mle-reviewer.md](agents/mle-reviewer.md)
- [agents/rag-pipeline-reviewer.md](agents/rag-pipeline-reviewer.md)

## SECURITY

Назначение: Безопасность и контроль опасных операций.

Ограничение: Не выполнять опасные операции без разрешения.

### Навыки

- [skills/security-review/SKILL.md](skills/security-review/SKILL.md)
- [skills/safety-guard/SKILL.md](skills/safety-guard/SKILL.md)

### Методические роли

- [agents/security-reviewer.md](agents/security-reviewer.md)

## LINUX

Назначение: Linux, терминал, контейнеры и развёртывание.

Ограничение: Одна готовая команда за раз; ожидать фактический результат.

### Навыки

- [skills/terminal-ops/SKILL.md](skills/terminal-ops/SKILL.md)
- [skills/docker-patterns/SKILL.md](skills/docker-patterns/SKILL.md)
- [skills/deployment-patterns/SKILL.md](skills/deployment-patterns/SKILL.md)
- [skills/production-audit/SKILL.md](skills/production-audit/SKILL.md)

### Методические роли

- [agents/build-error-resolver.md](agents/build-error-resolver.md)

## REVIEW

Назначение: Тестирование, регрессии и верификация.

Ограничение: Не навязывать TDD или процент покрытия вне требований.

### Навыки

- [skills/tdd-workflow/SKILL.md](skills/tdd-workflow/SKILL.md)
- [skills/module-regression/SKILL.md](skills/module-regression/SKILL.md)
- [skills/test-collaboration/SKILL.md](skills/test-collaboration/SKILL.md)

### Методические роли

- [agents/tdd-guide.md](agents/tdd-guide.md)
- [agents/code-reviewer.md](agents/code-reviewer.md)
- [agents/silent-failure-hunter.md](agents/silent-failure-hunter.md)

## DOCUMENTATION

Назначение: Проектная и техническая документация.

Ограничение: Использовать существующие канонические документы.

### Навыки

- [skills/docs-governance/SKILL.md](skills/docs-governance/SKILL.md)
- [skills/living-docs-governance/SKILL.md](skills/living-docs-governance/SKILL.md)
- [skills/documentation-lookup/SKILL.md](skills/documentation-lookup/SKILL.md)
- [skills/knowledge-ops/SKILL.md](skills/knowledge-ops/SKILL.md)

### Методические роли

- [agents/doc-updater.md](agents/doc-updater.md)

## CONTEXT

Назначение: Контекст и продолжение длительных проектов.

Ограничение: Файловая память проекта приоритетнее истории переписки.

### Навыки

- [skills/strategic-compact/SKILL.md](skills/strategic-compact/SKILL.md)
- [skills/iterative-retrieval/SKILL.md](skills/iterative-retrieval/SKILL.md)

## Условные и неактивные инструкции

- [benchmark](skills/benchmark/SKILL.md) — Веб-производительность и API.
- [benchmark-methodology](skills/benchmark-methodology/SKILL.md) — Коммерческий конкурентный анализ.
- [eval-harness](skills/eval-harness/SKILL.md) — Оценивание AI-агентов и промптов.
- [delivery-gate](skills/delivery-gate/SKILL.md) — Только переносимые критерии завершения.
- [project-flow-ops](skills/project-flow-ops/SKILL.md) — GitHub и Linear.
- [operator-approval-loop](skills/operator-approval-loop/SKILL.md) — Внешние коммуникации.
- [security-scan](skills/security-scan/SKILL.md) — Аудит конфигурации Claude Code.
- [repo-scan](skills/repo-scan/SKILL.md) — Внешняя зависимость; не устанавливать автоматически.
- [context-budget](skills/context-budget/SKILL.md) — Нативные счётчики Claude Code и Codex.
- [continuous-learning](skills/continuous-learning/SKILL.md) — Устаревшая версия; не применять.
- [continuous-learning-v2](skills/continuous-learning-v2/SKILL.md) — Только переносимая методология.

## Дополнительные ограничения

- Правила hooks и автоматической оркестрации не активируются.
- MCP используется только при подтверждённой доступности.
- Не считать рекомендации ECC доказательством возможностей API.
- При конфликте применять согласованный регламент проекта.

## Полный каталог

Остальные инструкции доступны через [INDEX.md](INDEX.md).
