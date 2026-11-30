from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command


def run_hitl_cycle(
    graph: CompiledStateGraph,
    user_query: str,
    thread_id: str,
    decision_handler: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Виконує запуск графа з підтримкою перехоплення та резолву interrupt.

    Якщо під час виконання виникає interrupt:
    1. Витягує параметри ризикової дії.
    2. Викликає `decision_handler(interrupt_data)` (якщо передано) або повертає поточний стан.
    3. Якщо handler повернув canonical-рішення (decision, reason, args) —
       відновлює граф через Command(resume=...).
    """
    config = {"configurable": {"thread_id": thread_id}}

    state = graph.get_state(config)
    # Якщо граф уже зупинений на interrupt
    if state.next and state.tasks and state.tasks[0].interrupts:
        interrupt_val = state.tasks[0].interrupts[0].value
        if decision_handler:
            decision = decision_handler(interrupt_val)
            return graph.invoke(Command(resume=decision), config=config)
        return {"status": "interrupted", "interrupt": interrupt_val, "state": state}

    # Початковий запуск
    result = graph.invoke(
        {"messages": [HumanMessage(content=user_query)]},
        config=config,
    )

    state = graph.get_state(config)
    if state.next and state.tasks and state.tasks[0].interrupts:
        interrupt_val = state.tasks[0].interrupts[0].value
        if decision_handler:
            decision = decision_handler(interrupt_val)
            return graph.invoke(Command(resume=decision), config=config)
        return {"status": "interrupted", "interrupt": interrupt_val, "state": state}

    return result
