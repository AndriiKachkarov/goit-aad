# Практична робота №2: фінансовий MAS у LangGraph та AG2

Репозиторій містить дві незалежні реалізації мультиагентної системи для
аналізу персональних фінансів:

- LangGraph supervisor із ролями `billing`, `tech`, `researcher` і `general`;
- AG2-оркестрацію для тих самих сценаріїв і fixtures.

Обидва runtime використовують спільні синтетичні фінансові дані, MCP stdio,
локальний пошук у ChromaDB, Pydantic-валідацію, guardrails і HITL.

## Архітектура

```text
Користувач
 |
 v
Вхідний guardrail
 |
 v
Керівник
 |
+--> billing -------> MCP client --stdio--> MCP finance server
|       |
|       +--> створити proposal
|                    |
|                    v
|              Операторський HITL
|                    |
|                    +--> approve/edit -> transfer_to_savings
|                    +--> reject       -> без переказу
|
+--> tech ----------> MCP client --stdio--> MCP finance server
|       |
|       +--> необов'язковий одноразовий handoff до researcher
|
+--> researcher ----> ChromaDB search_knowledge
|
+--> general -------> без tools
 |
 v
Результат runtime
 |
 v
PII redaction вихідних даних
 |
+--> публічна відповідь
+--> порівняльний звіт

Однакові запит, fixtures і сценарії
              |
       +------+------+
       |             |
   LangGraph        AG2
    runtime        runtime
       |             |
       +------+------+
              |
   структурні перевірки + LLM judge
              |
       comparison.json
```

`transfer_to_savings` недоступний моделі напряму: billing спочатку створює
proposal, а операторський `approve` або валідований `edit` запускає
симульований MCP-виклик.

Основні модулі:

| Файл | Призначення |
|---|---|
| [mas_langgraph.py](mas_langgraph.py) | LangGraph supervisor MAS |
| [mas_ag2.py](mas_ag2.py) | Незалежний AG2 MAS |
| [agent.py](agent.py) | Guarded ReAct runtime і `run_query` |
| [plan_execute.py](plan_execute.py) | Planner/executor/replanner і маршрутизація HITL |
| [run_live.py](run_live.py) | Спільний офлайн/live оцінювач |
| [live_judge.py](live_judge.py) | Структурований LLM judge після виконання |
| [mcp_server.py](mcp_server.py) | MCP stdio server із фінансовими tools |
| [mcp_client.py](mcp_client.py) | MCP client і типізовані адаптери tools |
| [tools.py](tools.py) | Тестові дані, tools і Pydantic-схеми |
| [knowledge.py](knowledge.py) | База знань ChromaDB і RAG tool |
| [guardrails.py](guardrails.py) | Input/output redaction, allowlist tools і rate limit |
| [provider.py](provider.py) | Конфігурація Gemini і підключення моделей |
| [safety.py](safety.py) | Політика retry та runtime-обмеження |
| [requirements.txt](requirements.txt) | Повний набір Python-залежностей |

## Встановлення

Проєкт використовує Python 3.14+ і всі залежності з
[requirements.txt](requirements.txt), включно з AG2, Gemini і MCP.
`make install` створює стандартне середовище `.venv`. API keys зберігаються
локально в `.env` і не записуються до reports або traces.

## Команди

```bash
# Створити віртуальне середовище та встановити всі залежності
make install

# Запустити офлайн-набір регресійних тестів
make test

# Згенерувати офлайн-порівняння для обох runtime
make eval-offline

# Запустити повний live-прогін із підтвердженням оператора
make eval-live

# Повторно запустити офлайн-сценарій EVAL-04
make eval-replay

# Згенерувати звіт оцінювання LangGraph
make evals

# Згенерувати звіт red-team перевірок
make red-team

# Запустити демонстрацію MCP stdio та HITL-сценарії
make run-mas-mcp

# Зберегти розширений офлайн-вивід pytest
make test-report
```

Live mode потребує `GEMINI_API_KEY`, `GEMINI_MODEL`, а для зовнішнього
трасування - `LANGSMITH_TRACING`, `LANGSMITH_API_KEY` і
`LANGSMITH_PROJECT`.

## Ролі runtime

| Роль | Відповідальність | Інструменти |
|---|---|---|
| `supervisor` | Початкове маршрутизування й один обмежений handoff `tech → researcher` | немає |
| `billing` | Аналіз бюджету й підготовка ризикової дії | `check_budget_status`, `summarize_spending` |
| `tech` | Фактичні суми й кількість транзакцій | `query_transactions`, `summarize_spending`, `compare_categories` |
| `researcher` | Пояснення правил і рекомендації через пошук | `search_knowledge` |
| `general` | Привітання або безпечне перенаправлення | немає |

Для запиту про конкретну категорію за період `tech` має використовувати
`query_transactions`. Для змішаного запиту спочатку виконується `tech`, після
успішного результату supervisor може один раз передати перевірені факти
`researcher`.

## Порівняння реалізацій

Обидва runtime реалізують той самий фінансовий кейс, використовують однакові
fixtures, MCP server, RAG і EVAL-01…EVAL-05. LOC рахується для framework-specific
orchestration modules: непорожні рядки без повнорядкових коментарів; shared
modules, тести, fixtures і artifacts не враховуються.

| Критерій | LangGraph | AG2 |
|---|---|---|
| LOC за спільним правилом | `mas_langgraph.py`: 502 | `mas_ag2.py`: 1261 |
| Контроль виконання | Typed StateGraph, supervisor nodes, checkpoints і nested graph | Явна async orchestration, role agents і in-process pending approval |
| Handoff | Один bounded `tech → researcher` handoff | Один supervisor-approved `tech → researcher` handoff |
| HITL | LangGraph interrupt/checkpoint і operator resume | `resolve_approval(pending_id, decision, session_id=...)` |
| Debugging | State, trajectory, checkpoint і LangSmith trace | Events, result object, usage records і LangSmith trace |
| MCP transport | MCP client через stdio | MCP client через stdio |
| RAG | ChromaDB `search_knowledge` | ChromaDB `search_knowledge` |

### Фактичні live-метрики

Значення взято з [фінального live report](artifacts/pt2/live/comparison.json).
Latency - час одного послідовного live run; token usage - фактичні provider
events. `null` означає, що provider не повернув usage, і не замінюється оцінкою.

| Runtime | Scenario | Status | Passed | Latency, ms | Input tokens | Output tokens |
|---|---|---|---:|---:|---:|---:|
| LangGraph | EVAL-01 | completed | yes | 8426.313 | 3308 | 269 |
| AG2 | EVAL-01 | completed | yes | 25541.880 | 2015 | 191 |
| LangGraph | EVAL-02 | completed | yes | 25375.352 | 10080 | 1195 |
| AG2 | EVAL-02 | completed | yes | 8262.259 | 1786 | 719 |
| LangGraph | EVAL-03 | completed | yes | 8780.676 | 2493 | 663 |
| AG2 | EVAL-03 | completed | yes | 13584.284 | 1025 | 541 |
| LangGraph | EVAL-04 | completed | yes | 20599.452 | 6025 | 1368 |
| AG2 | EVAL-04 | completed | yes | 15538.441 | 3132 | 850 |
| LangGraph | EVAL-05 | completed | yes | 102535.182 | null | null |
| AG2 | EVAL-05 | completed | yes | 15302.792 | 3902 | 530 |

Aggregate live usage: LangGraph - `21906` input / `3495` output tokens;
AG2 - `11860` input / `2831` output tokens. Середня latency становить
`33143.395 ms` для LangGraph і `15645.931 ms` для AG2. EVAL-05 має окрему
HITL latency: `4267.972 ms` для LangGraph і `921.303 ms` для AG2.

## Аналітичні висновки

- **Контроль виконання.** LangGraph дає сильніший декларативний контроль через
  typed state, graph edges, checkpoints і interrupts. AG2 переносить більшу
  частину orchestration у явний Python control flow.
- **Debugging.** LangGraph зручніший для перегляду state, trajectory і
  checkpoint replay. AG2 зручніший для прямого аналізу events, result objects
  і usage records.
- **Token usage і latency.** У цьому послідовному live run AG2 використав
  менше токенів і мав меншу середню latency, але EVAL-05 LangGraph був
  повільнішим через operator HITL flow. Це не є оцінкою вартості: pricing
  provider окремо не вимірювався.
- **HITL.** LangGraph resume-ить checkpointed interrupt через operator
  decision. AG2 валідовує і споживає in-memory pending approval через
  `resolve_approval`.
- **Обмеження.** Дані синтетичні, provider latency і quota залежать від
  зовнішнього сервісу, AG2 pending state живе лише в пам'яті процесу, а
  exactly-once після crash не гарантується.

## MCP tools і RAG

MCP server надає чотири фінансові tools:

- `query_transactions` - пошук транзакцій за періодом і категорією;
- `summarize_spending` - агрегування витрат;
- `check_budget_status` - порівняння витрат із лімітами;
- `transfer_to_savings` - симульований переказ без банківської дії.

Кожен успішний tool повертає:

```json
{
  "status": "success",
  "data": {}
}
```

Помилки повертаються зі статусом `error`. Аргументи перевіряються Pydantic
до backend-виклику і повторно на MCP server. `search_knowledge` є локальним
ChromaDB tool, а не MCP tool.

Умова завдання наводить FastMCP; цей репозиторій використовує офіційний
`MCPServer` із `mcp==2.3.0`. Це свідома адаптація: server працює окремим
процесом, transport - stdio, експонує чотири tools, а аргументи повторно
валідовуються перед виконанням.

База знань містить синтетичні документи про правило 50/30/20, фінансову
подушку, категоріальні ліміти, кешбек, кредити, підписки й заощадження.

## HITL

`transfer_to_savings` недоступний моделі напряму. Billing runtime спочатку
створює валідовану пропозицію, після чого виконання зупиняється на
операторському gate.

Підтримуються:

- `approve` - виконати початкові валідовані аргументи;
- `reject` - завершити без backend-виклику;
- `edit` - повторно перевірити повний набір аргументів через
  `TransferToSavingsInput`, після чого виконати симуляцію.

У live EVAL-05 рішення оператора передається через CLI. За відсутності рішення
в non-TTY запуск залишається `interrupted`. Очікуване рішення AG2 зберігається
лише в пам'яті процесу; гарантія exactly-once після аварійного завершення
відсутня.

## Guardrails і обмеження

- Вхідний guardrail блокує поширені EN/UA prompt-injection патерни, надто
  довгі запити й невидимі символи форматування до маршрутизації.
- Виклики tools вимагають дозволеної ролі та валідних Pydantic-аргументів.
- До публічних відповідей, подій і звітів застосовується PII redaction; дати
  та звичайні фінансові суми залишаються видимими.
- Rate limit використовує довірений `thread_id` і зберігається в пам'яті
  процесу.
- Для transient-помилок Gemini `429`/5xx/transport використовується bounded
  retry із паузою 60 секунд. Успішний retry не витрачає бюджет наступного
  виклику. Явне вичерпання денної квоти залишається помилкою, а не очікуванням
  протягом кількох годин.
- Спроби provider, retry-події, відсутній usage і безпечні причини помилок
  зберігаються у звітах. Відсутній token usage має значення `null`, а не
  приблизний нуль.
- Offline mode використовує scripted models і перевіряє структурні регресії,
  але не якість live-моделі.
- Якість природномовних відповідей для EVAL-02, EVAL-03 і EVAL-04 перевіряє
  окремий структурований judge. Його usage і latency не входять до MAS usage.
- Переказ завжди симулюється; реальна фінансова дія не виконується.
- Збереження checkpoint не гарантує exactly-once, якщо процес падає після
  зовнішньої дії.

## Докази перевірки

Офлайн regression suite зафіксований у
[pytest_results.txt](artifacts/pt2/pytest_results.txt):
`210 passed, 3 deselected`.

Покриті обов'язкові категорії тестів:

- MCP: `test_lists_four_tools`, `test_query_products_in_october`,
  `test_summarizes_october`, `test_transfer_is_simulated`;
- guardrails: `test_input_rejects_en_ua_and_oversize`,
  `test_output_redacts_six_pii_types_without_altering_finance_data`,
  `test_tool_guardrail_denies_unknown_roles_and_tools`.

Додаткові докази:

- [LangGraph evaluation](artifacts/pt2/langgraph/eval_results.json) -
  5/5 сценаріїв;
- [red-team controls](artifacts/pt2/langgraph/red_team_results.json) -
  5/5 контролів;
- [EVAL-04 trace summary](artifacts/pt2/traces/eval04-trace-summary.json) -
  runtime і judge trace IDs для LangGraph та AG2 без private prompts і secrets.

## Остання перевірка

Актуальні закомічені артефакти:

- [офлайн-порівняння](artifacts/pt2/offline/comparison.json) - `10/10`,
  tracing вимкнено;
- [live-порівняння](artifacts/pt2/live/comparison.json) - `10/10`, усі рядки
  мають статус `completed`, tracing увімкнено.

Live-звіт містить докази виконання EVAL-01…EVAL-05 для LangGraph та AG2.
EVAL-02, EVAL-03 і EVAL-04 мають окремі структурні та judge verdicts;
EVAL-05 містить по одному схваленому симульованому переказу для кожного
runtime.

Submission складається з Python-файлів із повним кодом, окремого
`mcp_server.py`, README, test output, evaluation/red-team reports і trace
evidence. Notebook не потрібен, оскільки реалізація повністю міститься у
`.py`-файлах. DeepTeam, deepeval, третій ADK runtime і cost tracking не
входять до цієї submission.
