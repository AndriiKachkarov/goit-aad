# Практичне завдання №1: автономна агентна система

Цей репозиторій містить production-подібну автономну агентну систему
для домену особистих фінансів. У системі є **два окремі
оркестратори**:

- **ReAct** — LangGraph-цикл `agent -> tools -> agent -> formatter`. Агент
  обирає наступний tool після кожного результату й має `max_steps=10`,
  загальний timeout `120` секунд та детекцію трьох однакових послідовних
  викликів (`loop_detected`).
- **Plan-and-Execute** — граф `planner -> executor -> replanner`, де
  `planner` і `replanner` повертають Pydantic structured outputs `Plan` та
  `ReplanDecision`, а executor запускає вкладений guarded ReAct-цикл. Реальна
  схема: `planner → executor (nested ReAct) → risky_action when needed →
  replanner`. Перед `risky_action` граф має `interrupt_before`, тому ризиковий
  tool не виконується до рішення людини.

Обидва графи використовують спільні п'ять аналітичних tools:
`query_transactions`, `summarize_spending`, `compare_categories`,
`check_budget_status` і `search_knowledge`. Окремо існує ризиковий
`transfer_to_savings`, який доступний лише Plan-and-Execute через HITL і не
додається до ReAct registry без підтвердження людини.

## Архітектура та модулі

| Файл | Призначення |
|---|---|
| [agent.py](agent.py) | ReAct StateGraph, `AgentAnswer`, runtime guards і `run_query` |
| [safety.py](safety.py) | `RunConfig`, timeout, max-step і loop contracts |
| [logger.py](logger.py) | безпечна JSON-серіалізація trajectory та test results |
| [tools.py](tools.py) | фінансові tools, Pydantic v2 схеми та fixtures |
| [knowledge.py](knowledge.py) | ChromaDB PersistentClient, 10 документів і RAG tool |
| [plan_execute.py](plan_execute.py) | planner/executor/replanner, `SqliteSaver`, HITL routing |
| [hitl.py](hitl.py) | запуск interrupt-сесії та `Command(resume=...)` |
| [provider.py](provider.py) | Gemini wiring для обох графів |
| [run_live.py](run_live.py) | offline/live демонстрації та генерація артефактів |

### JSON-контракт tools

Кожен успішний tool повертає JSON-рядок:

```json
{
  "status": "success",
  "data": {}
}
```

Помилка має форму `{"status": "error", "error": "..."}`. Вхідні параметри
перевіряються Pydantic v2 через `Field`, `field_validator` і, де потрібно,
model-level validators. `transfer_to_savings` є mock-операцією: вона не
виконує реальний банківський переказ.

### Agentic RAG

[knowledge.py](knowledge.py) створює локальну ChromaDB-колекцію з 10
україномовних документів про правило 50/30/20, фінансову подушку,
категоріальні ліміти, кешбек, кредити, підписки та заощадження. Агент сам
обирає `search_knowledge` для довідкових запитів і не використовує його для
підрахунку транзакцій. Локальний каталог ChromaDB не є обов'язковим для
коміту: він відновлюється через `PersistentClient`.

### Persistence і HITL

Plan-and-Execute підключає файловий `SqliteSaver` до [agent_state.db](agent_state.db).
Стан зберігається після вузлів графа, читається через `graph.get_state(config)`
і відновлюється після restart за тим самим `thread_id`. Різні `thread_id`
ізольовані.

Виконавець використовує спільний фінансовий system prompt із [prompts.py](prompts.py):
факти беруться з tools, відповіді українською, а ризикові дії очікують
підтвердження людини. Перед вузлом `risky_action` компіляція графа встановлює
`interrupt_before=["risky_action"]`; checkpoint містить назву дії та аргументи.
Resume того самого `thread_id` підтримує:

```python
Command(resume={"decision": "approve"})
Command(resume={"decision": "reject", "reason": "Сума завелика"})
Command(resume={"decision": "edit", "args": {...}})
```

Approve виконує validated tool, reject не викликає tool, edit повторно
перевіряє параметри через `TransferToSavingsInput`.

## Запуск

Потрібні Python 3.14+ і залежності з [requirements.txt](requirements.txt):

```bash
make install
```

Без API-ключа можна запустити детерміновану локальну демонстрацію ReAct:

```bash
make run-react
```

Вона генерує [trajectory.json](trajectory.json) і
[test_results.json](test_results.json), включно зі сценаріями
`max_steps_reached`, `timeout_reached` і `loop_detected`.

Повна offline-демонстрація Plan-and-Execute, вкладеного ReAct executor,
RAG, persistence/restart та HITL approve/reject/edit:

```bash
make run
```

Демонстрація приймає `db_path`, `trajectory_path`, `results_path` і
`knowledge_path`, тому її можна спрямувати у тимчасові або налаштовані шляхи:

```bash
.venv/bin/python -c "from run_live import run_demonstrations; run_demonstrations(use_live_llm=False)"
```

Для live-демонстрації конфігурацію потрібно вказати явно:

```bash
.venv/bin/python -c "from run_live import run_demonstrations; run_demonstrations(use_live_llm=True)"
```

За наявності Gemini-конфігурації `.env` може містити:

```dotenv
GEMINI_API_KEY=...
LLM_MODEL=...
```

або `GEMINI_MODEL` замість `LLM_MODEL`. Live-виклики є opt-in і не потрібні
для offline acceptance.

## Тести

Основна offline-перевірка:

```bash
make test
```

Вона запускає offline pytest без мережі. У suite перевіряються Pydantic-схеми,
JSON tools, ReAct cycle, max-step/timeout/loop guards, trajectory fields,
Plan-and-Execute, ChromaDB top-3 relevance, persistence/restart, thread
isolation та HITL approve/reject/edit.

Live acceptance для Gemini:

```bash
make test-live
```

За відсутності конфігурації provider live-тести пропускаються явно. Offline
тести не підміняють live-вибір tool: вони перевіряють deterministic Python
contracts і сценарії runner-а.

Verbose evidence із повним виводом команди:

```bash
make test-report
```

Інші точні команди submission:

```bash
make test
make test-live
make test-all
make test-report
make run-react
make run
```

## Артефакти здачі

- Python-модулі з повним кодом;
- [trajectory.json](trajectory.json) — JSON-лог спостережуваної ReAct-траєкторії;
- [test_results.json](test_results.json) — результати demonstration runs;
- [agent_state.db](agent_state.db) — SQLite checkpoints;
- [README.md](README.md) з архітектурою, запуском та обмеженнями;
- [pytest_results.txt](pytest_results.txt) — повний verbose output `pytest -v`;
- Python-файли submission (цей формат дозволений умовами assignment), а не
  лише notebook або скріншоти.

У trajectory не записуються API-ключі чи інші секрети. Фінансові транзакції є
синтетичними даними з [transactions.csv](transactions.csv), а бюджетні ліміти
зчитуються з [budget_limits.json](budget_limits.json).

---

# Plan-and-Execute агент для управління персональним бюджетом

## 1. Опис проєкту

Проєкт реалізує інтелектуального агента для управління персональними фінансами, аналізу щомісячних витрат та контролю бюджету за архітектурою **Plan-and-Execute** у **LangGraph**.

Агент об'єднує чотири критичні можливості production-системи:
1. **Plan-and-Execute цикл:** попереднє структуроване планування мети, покрокове виконання та динамічне перепланування або завершення.
2. **Persistence (SqliteSaver):** персистентне збереження стану в базі SQLite (`agent_state.db`) з можливістю відновлення перерваного сеансу за `thread_id` та ізоляцією користувацьких сесій.
3. **Agentic RAG (ChromaDB):** векторна база знань (10 експертних документів з персональних фінансів) та інструмент `search_knowledge`, до якого агент звертається автономно.
4. **Human-in-the-Loop (HITL):** безпечне перехоплення ризикових фінансових дій
   (переказ коштів `transfer_to_savings`) через
   `interrupt_before=["risky_action"]` із підтримкою рішень людини:
   **approve** (підтвердити й виконати), **reject** (відхилити без виконання
   операції) та **edit** (змінити параметри і виконати після валідації).

- **Провайдер:** Google Gemini (також підтримується детермінований fallback-режим для демонстрацій без активного API-ключа).
- **Модель:** `gemini-3.5-flash-lite`.
- **Python:** 3.14+.
- **Залежності:** зафіксовані в [requirements.txt](requirements.txt).

---

## 2. Доменна задача та інструменти (Tools)

Агент працює в домені **особистих фінансів та бюджету**. Він має доступ до набору інструментів із суворою Pydantic v2 валідацією параметрів:

- `query_transactions` - фільтрація транзакцій за діапазоном дат і категорією у [transactions.csv](transactions.csv).
- `summarize_spending` - підсумок фактичних витрат та кількості операцій.
- `compare_categories` - порівняльний аналіз динаміки витрат між двома категоріями.
- `check_budget_status` - аудит перевищення встановлених бюджетних лімітів за категоріями у [budget_limits.json](budget_limits.json).
- `search_knowledge` - семантичний пошук у доменній базі знань правил бюджетування, фінансової подушки безпеки та податків.
- `transfer_to_savings` *(ризиковий інструмент)* - переказ коштів на накопичувальний рахунок/скарбничку (вимагає схвалення людини).

---

## 3. Реальна архітектура Plan-and-Execute

Граф реалізовано у [plan_execute.py](plan_execute.py) через `StateGraph`.
`executor` є вузлом-власником вкладеного guarded ReAct-циклу: він може
отримати кілька tool calls, виконати безпечні tools, передати результати моделі
та завершити поточний крок. Ризиковий виклик передається окремому
`risky_action`, перед яким граф зупиняється через `interrupt_before`.

```text
                  START
                    │
                    ▼
              ┌───────────┐
              │  planner  │
              └─────┬─────┘
                    │
                    ▼
              ┌────────────────────────┐
        ┌────►│ executor (nested ReAct)│◄────┐
        │     └──────────┬─────────────┘     │
        │                │                   │
        │                ▼                   │
        │        ┌──────────────┐             │
        │        │ risky_action │             │
        │        └──────┬───────┘             │
        │               HITL                  │
        │                │                    │
        │                ▼                    │
        └────────────── replanner ────────────┘
                    │
          completed=True → END
          інакше          → executor
```

### 3.1. Вузли та моделі структурованих даних

- **`planner`** знаходить останнє повідомлення користувача, передає його
  планувальнику та очікує структурований об'єкт **`Plan`**. `Plan` має рівно
  такі поля:

  ```python
  Plan(
      goal: str,        # сформульована ціль
      steps: list[str], # послідовність із 2–5 кроків
  )
  ```

  План записується в стан як `goal`, `plan` і починається з
  `current_step=0`; `results` очищується, `completed` встановлюється в
  `False`.

- **`executor`** бере `plan[current_step]`, додає shared finance prompt і
  передає LLM поточний крок разом із накопиченими `results`. Вкладений
  `run_react_step` повторює model → tool-result цикл у межах guarded runtime:
  безпечні tools викликаються напряму, кілька викликів можуть виконуватися в
  одному кроці, а фінальна відповідь завершує крок. Виклик
  `transfer_to_savings` не виконується executor-ом: він записує
  `pending_risk`, після чого маршрутизація переходить до `risky_action`.

- **`replanner`** отримує початковий план, номер виконаного кроку та
  `results`, а через structured output повертає **`ReplanDecision`**:

  ```python
  ReplanDecision(
      action: Literal["continue", "replan", "finish"],
      updated_steps: list[str] | None,
      reasoning: str,
  )
  ```

  `continue` залишає план без змін і повертає виконання до `executor`.
  `replan` замінює тільки невиконану частину: уже виконані
  `plan[:current_step]` зберігаються, а `updated_steps` стають новими
  залишковими кроками. `finish` встановлює `completed=True`. Якщо
  `current_step` уже дорівнює довжині плану, `replanner` також завершує граф
  без нового виклику LLM.

Планувальник і репланувальник використовують
`with_structured_output(Plan)` та `with_structured_output(ReplanDecision)`
відповідно. Отже, `Plan` і `ReplanDecision` є Pydantic-моделями межі між LLM
та графом, а не довільними словниками.

### 3.2. Переходи та завершення

Переходи графа такі:

```text
START → planner → executor (nested ReAct)
                       ├─ safe tools → executor/replanner
                       └─ pending risk → interrupt_before risky_action
                                            → executor → replanner
```

Після `replanner` виконується маршрутизатор `should_end`:

- `completed=True` → `__end__` → `END`;
- `completed=False` → `executor` для наступного або оновленого кроку.

Тому `continue` та успішний `replan` не завершують сесію, а
`finish`/завершення всіх кроків не запускає `executor` повторно.

### 3.3. Виклик tools і HITL

Безпечні tools виконуються всередині вкладеного ReAct-циклу executor-а через
`BaseTool.invoke`; параметри надходять із `tool_calls` LLM і перевіряються
Pydantic-схемою відповідного tool. Для `transfer_to_savings` діє окремий
маршрут:

1. executor записує назву дії та початкові `args` у `pending_risk`;
2. граф зупиняється перед вузлом `risky_action` через
   `interrupt_before=["risky_action"]`;
3. `Command(resume=...)` відновлює той самий `thread_id`;
4. `decision="approve"` виконує початкові параметри;
5. `decision="reject"` не викликає tool і додає причину відмови до `results`;
6. `decision="edit"` валідовує нові `args` через `TransferToSavingsInput` і
   виконує tool лише з валідованими параметрами.

Незнайомий tool не викликається, а фіксується як текстовий результат кроку.

### 3.4. Формат стану графа

Граф працює зі структурою `PlanExecuteState`:

```python
{
    "messages": list[AnyMessage],  # reducer add_messages
    "goal": str,
    "plan": list[str],
    "current_step": int,            # індекс наступного кроку, починається з 0
    "results": list[str],           # накопичені результати виконаних кроків
    "completed": bool,
}
```

`messages` оновлюється reducer-ом `add_messages`; інші поля вузли повертають
частковими оновленнями. `results` накопичується явно в `executor`, тому кожен
новий результат містить номер і текст планового кроку. За наявності
`SqliteSaver` весь цей стан зберігається для переданого `thread_id`, що
забезпечує відновлення після `interrupt_before` або перезапуску процесу.

### 3.5. Обмеження контексту та контроль зростання стану

Для довгих діалогів агент використовує bounded-context підхід:

- в історії стану зберігаються лише останні 20 повідомлень;
- у prompt executor і replanner передаються лише останні 4 результати;
- контекст результатів для одного LLM-виклику обмежений 6000 символами;
- початковий і перепланований план обмежені максимум 5 кроками.

Ці ліміти захищають від квадратичного зростання prompt-навантаження та
розміру кожного SQLite checkpoint-а під час роботи з довгоживучим
`thread_id`. Це свідомий компроміс: старий контекст може бути втрачений,
тому для production-системи замість простого обрізання варто додати
token-aware бюджет, стислий summary попередніх повідомлень, обмеження
розміру результатів tools і retention/компакцію старих checkpoint-ів.

---

## 4. База знань (Agentic RAG)

Реалізована у [knowledge.py](knowledge.py) з використанням **ChromaDB** (`PersistentClient(path="./chroma_db")`) та локальної моделі `all-MiniLM-L6-v2`.

База містить **10 експертних документів**:
1. Правило бюджетування 50/30/20 (розподіл доходу на потреби, бажання та заощадження).
2. Формування фінансової подушки безпеки (3–6 місячних обов'язкових витрат).
3. Нормативи витрат на харчування та супермаркети (15–20% доходу).
4. Контроль витрат на кафе та ресторани (до 10% бюджету).
5. Правила оподаткування та ліміти кешбеку в Україні (ПДФО 18% та військовий збір).
6. Дії та алгоритм при перевищенні бюджетного ліміту.
7. Оптимізація та аудит регулярних підписок і комунальних послуг.
8. Правила регулярного виведення невикористаного залишку в скарбничку.
9. Безпечне використання кредитного ліміту та грейс-періоду.
10. Класифікація витрат на здоров'я та спорт як інвестицій у працездатність.

Агент **самостійно вирішує**, коли використовувати RAG (для довідкових правил чи порад) замість аналітичних розрахункових tools.

---

## 5. Human-in-the-Loop (HITL)

Для незворотної дії `transfer_to_savings` налаштовано
`interrupt_before=["risky_action"]`:
1. Executor зупиняється перед вузлом `risky_action`, зберігаючи в checkpoint
   деталі: суму, рахунок та призначення.
2. Resume використовує єдиний canonical формат:
   - `Command(resume={"decision": "approve"})` - виконати початкові параметри;
   - `Command(resume={"decision": "reject", "reason": "..."})` - не викликати tool і зберегти причину;
   - `Command(resume={"decision": "edit", "args": {...}})` - повторно провалідувати нові параметри через `TransferToSavingsInput` і виконати tool лише з ними.
3. **Approve сценарій:** переказ успішно проводиться з поверненням `transaction_id`.
4. **Reject сценарій:** інструмент переказу **не виконується**, а агент отримує причину відмови та продовжує роботу без збою.
5. **Edit сценарій:** у результатах зберігаються рішення та фактичні відредаговані параметри. Некоректні `args` (наприклад, від'ємна сума) відхиляються Pydantic-валідацією до виклику tool.

Старий payload `{"approved": true|false}` підтримується лише для backward
compatibility зі збереженими thread-ами; новий код і демонстрації використовують
тільки поле `decision`.

---

## 6. Persistence та Checkpointer (SqliteSaver)

- Підключено файловий `SqliteSaver` до бази **`agent_state.db`**.
- Стан зберігається після кожного вузла.
- При перезапуску програми або продовженні після `interrupt_before` стан
  відновлюється за переданим `thread_id`.
- Різні `thread_id` мають повністю незалежні стани.
- Для відтворення restart у демонстрації перша фаза компілюється з
  `interrupt_after=["executor"]`: після checkpoint з `completed=False` перше
  SQLite-з'єднання закривається, а новий граф продовжує той самий `thread_id`
  без повторного виконання вже завершеного кроку.

---

## 7. Інструкція запуску

1. Клонувати репозиторій та встановити залежності:
   ```bash
   make install
   ```

2. Налаштувати API-ключ Gemini у `.env` (за потреби live-режиму):
   ```bash
   cp .env.example .env
   # Вказати GEMINI_API_KEY та LLM_MODEL
   ```

3. Запустити інтегровану демонстрацію всіх 4 завдань:
   ```bash
   make run
   # або: python run_live.py
   ```
   Команда виконує:
   - Демо 1: Plan-and-Execute з nested ReAct executor та Agentic RAG
     (`search_knowledge` + `check_budget_status` → `summarize_spending`);
   - Демо 2: Persistence та відновлення сесії за `thread_id`;
   - Демо 3: HITL Approve (схвалення переказу);
   - Демо 4: HITL Reject (відхилення переказу);
   - Демо 5: HITL Edit (зміна суми, рахунку та призначення з повторною валідацією);
   - Автоматично оновлює та зберігає файл `agent_state.db`.

   Без API-ключа запускається детермінований fallback-режим: mock-відповіді
   прив'язані до номера поточного кроку, тому попередні результати не впливають
   на вибір інструмента, а повторний запуск кроку після
   `interrupt_before` є коректним.

4. Запустити тести:
   ```bash
   make test
   ```
   Offline-тести повністю перевіряють наявність і релевантність документів
   у top-3 результатах `search_knowledge`, а також вибір RAG лише для
   інформаційного кроку (для аналітичного кроку використовується
   `check_budget_status`).

5. За наявності `GEMINI_API_KEY` запустити optional live acceptance tests:
   ```bash
   make test-live
   ```
   Вони додатково перевіряють structured planner, live-вибір RAG та HITL.
   Без ключа ці тести пропускаються; результат демонстрації Agentic RAG
   підтверджується offline-тестами без зовнішнього API.

---

## 8. Аналіз результатів та демонстрацій

За результатами прогону `run_live.py` у файлі [agent_state.db](agent_state.db) зафіксовано:
- **`demo-session-rag-001` (Plan-and-Execute + RAG):** успішно згенеровано 3 кроки плану. Агент самостійно звернувся до `search_knowledge` за правилом 50/30/20 та до `check_budget_status` для перевірки лімітів жовтня 2026, виявивши перевищення у Продуктах (+300 грн) та Розвагах (+200 грн).
- **`demo-session-persistence-001`:** у фазі A виконано лише
  `query_transactions`, після чого збережено незавершений стан
  (`current_step=1`, `completed=False`). У фазі B новий saver/граф відновив
  цей checkpoint і виконав лише `summarize_spending`, завершивши план
  (`current_step=2`, `completed=True`).
- **Відновлення стану:** нова сесія `demo-session-isolated-002` продемонструвала
  чистий незалежний стан без плану та результатів іншої сесії.
- **`demo-session-hitl-approve`:** перехоплено `transfer_to_savings` на 1500 грн. Після сигналу `decision=approve` виконано транзакцію `tx_sav_150000`.
- **`demo-session-hitl-reject`:** перехоплено `transfer_to_savings` на 10 000 грн. Після сигналу `decision=reject` операцію заблоковано із фіксацією причини "Сума перевищує вільний залишок".
- **`demo-session-hitl-edit`:** перехоплено переказ на 3000 грн, після `decision=edit` виконано лише валідовані параметри: 1000 грн на "Резервний фонд".

---

## 9. Структура файлів

- [plan_execute.py](plan_execute.py) - Plan-and-Execute граф (`planner`, `executor`, `replanner`), моделі `Plan`, `ReplanDecision`, стан `PlanExecuteState` та підключення `SqliteSaver`.
- [knowledge.py](knowledge.py) - база знань ChromaDB (10 документів) та інструмент `search_knowledge`.
- [tools.py](tools.py) - аналітичні tools та ризиковий інструмент `transfer_to_savings`.
- [hitl.py](hitl.py) - логіка запуску та відновлення перехоплених сесій через `Command(resume=...)`.
- [provider.py](provider.py) - налаштування моделей Google Gemini для планувальника, виконавця та репланера.
- [run_live.py](run_live.py) - головний виконуваний скрипт демонстрації всіх 4 завдань і трьох HITL-сценаріїв.
- [agent_state.db](agent_state.db) - збережена база станів SQLite (артефакт `SqliteSaver`).
- [Makefile](Makefile) - команди `install`, `run`, `test`.
- [tests/](tests/) - модульні та інтеграційні тести компонентів системи.
