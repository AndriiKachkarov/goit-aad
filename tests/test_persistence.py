from langchain_core.messages import AIMessage, HumanMessage

from plan_execute import (
    MAX_MESSAGE_HISTORY,
    Plan,
    ReplanDecision,
    create_plan_and_execute_graph,
    get_sqlite_saver,
)


class MockPlannerLLM:
    def invoke(self, _prompt):
        return Plan(goal="Тест плану", steps=["Крок 1: перший", "Крок 2: другий"])


class MockExecutorLLM:
    def invoke(self, _prompt):
        return AIMessage(content="Крок виконано успішно")


class CountingExecutorLLM:
    def __init__(self):
        self.calls = 0

    def invoke(self, _prompt):
        self.calls += 1
        return AIMessage(content=f"Крок виконано успішно ({self.calls})")


class MockReplannerLLM:
    def __init__(self):
        self.calls = 0

    def invoke(self, _prompt):
        self.calls += 1
        if self.calls >= 2:
            return ReplanDecision(action="finish", reasoning="Всі кроки зроблено")
        return ReplanDecision(action="continue", reasoning="Продовжуємо")

def test_sqlite_persistence_and_thread_isolation(tmp_path):
    db_file = tmp_path / "test_agent_state.db"

    # Створюємо перше з'єднання до файлової бази SQLite
    saver1 = get_sqlite_saver(str(db_file))
    graph1 = create_plan_and_execute_graph(
        planner_llm=MockPlannerLLM(),
        executor_llm_with_tools=MockExecutorLLM(),
        replanner_llm=MockReplannerLLM(),
        checkpointer=saver1,
    )

    # Запускаємо першу сесію session-001
    cfg1 = {"configurable": {"thread_id": "session-001"}}
    res1 = graph1.invoke(
        {"messages": [HumanMessage(content="Запит 1")]},
        config=cfg1,
    )
    assert res1["completed"] is True
    assert len(res1["results"]) == 2

    # Перевіряємо збережений стан
    state1 = graph1.get_state(cfg1)
    assert state1.values["current_step"] == 2
    assert state1.values["plan"] == ["Крок 1: перший", "Крок 2: другий"]

    # 2. Симуляція перезапуску програми: відкриваємо нове з'єднання до того ж файлу
    saver2 = get_sqlite_saver(str(db_file))
    graph2 = create_plan_and_execute_graph(
        planner_llm=MockPlannerLLM(),
        executor_llm_with_tools=MockExecutorLLM(),
        replanner_llm=MockReplannerLLM(),
        checkpointer=saver2,
    )

    # Відновлюємо стан session-001
    restored_state = graph2.get_state(cfg1)
    assert restored_state.values["current_step"] == 2
    assert restored_state.values["plan"] == ["Крок 1: перший", "Крок 2: другий"]

    # 3. Перевірка ізоляції: новий thread_id має чистий стан
    cfg2 = {"configurable": {"thread_id": "session-002"}}
    state2 = graph2.get_state(cfg2)
    assert not state2.values  # порожній стан для нової сесії


def test_resume_unfinished_plan_after_restart(tmp_path):
    db_file = tmp_path / "unfinished_agent_state.db"
    thread_id = "session-unfinished"
    config = {"configurable": {"thread_id": thread_id}}

    executor1 = CountingExecutorLLM()
    saver1 = get_sqlite_saver(str(db_file))
    graph1 = create_plan_and_execute_graph(
        planner_llm=MockPlannerLLM(),
        executor_llm_with_tools=executor1,
        replanner_llm=MockReplannerLLM(),
        checkpointer=saver1,
        interrupt_after=["executor"],
    )

    paused = graph1.invoke(
        {"messages": [HumanMessage(content="Продовжити аналіз")]},
        config=config,
    )
    assert paused["completed"] is False
    assert paused["current_step"] == 1
    assert len(paused["results"]) == 1
    assert executor1.calls == 1
    saver1.conn.close()

    # Новий saver/graph симулює перезапуск процесу.
    executor2 = CountingExecutorLLM()
    saver2 = get_sqlite_saver(str(db_file))
    graph2 = create_plan_and_execute_graph(
        planner_llm=MockPlannerLLM(),
        executor_llm_with_tools=executor2,
        replanner_llm=MockReplannerLLM(),
        checkpointer=saver2,
    )

    restored = graph2.get_state(config)
    assert restored.values["current_step"] == 1
    assert len(restored.values["results"]) == 1

    resumed = graph2.invoke(None, config=config)
    assert resumed["completed"] is True
    assert resumed["current_step"] == 2
    assert len(resumed["results"]) == 2
    assert "Крок 1" in resumed["results"][0]
    assert "Крок 2" in resumed["results"][1]
    assert executor2.calls == 1


def test_long_lived_thread_keeps_bounded_message_history(tmp_path):
    db_file = tmp_path / "bounded_agent_state.db"
    graph = create_plan_and_execute_graph(
        planner_llm=MockPlannerLLM(),
        executor_llm_with_tools=MockExecutorLLM(),
        replanner_llm=MockReplannerLLM(),
        checkpointer=get_sqlite_saver(str(db_file)),
    )
    config = {"configurable": {"thread_id": "long-lived-thread"}}

    for index in range(MAX_MESSAGE_HISTORY + 5):
        graph.invoke(
            {"messages": [HumanMessage(content=f"Запит {index}")]},
            config=config,
        )

    state = graph.get_state(config)
    assert len(state.values["messages"]) == MAX_MESSAGE_HISTORY
