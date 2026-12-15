from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command


def _interrupt_value(state: Any) -> dict[str, Any] | None:
    for task in getattr(state, "tasks", ()):
        if task.interrupts:
            return task.interrupts[0].value
        child_state = task.state
        if child_state is not None and hasattr(child_state, "tasks"):
            interrupt_value = _interrupt_value(child_state)
            if interrupt_value is not None:
                return interrupt_value

    if state.next == ("risky_action",):
        pending_risk = state.values.get("pending_risk")
        if pending_risk is not None:
            return {
                "tool_name": pending_risk["name"],
                "name": pending_risk["name"],
                "args": pending_risk.get("args", {}),
                "call_id": pending_risk.get("call_id"),
                "agent_name": pending_risk.get("agent_name"),
            }
    return None


def run_hitl_cycle(
    graph: CompiledStateGraph,
    user_query: str,
    thread_id: str,
    decision_handler: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Виконує запуск графа з підтримкою перехоплення та резолву interrupt.

    Виявляє interrupts у вкладених підграфах і повертає завершений checkpoint
    повторно без повторного запуску тієї самої дії.

    Якщо під час виконання виникає interrupt:
    1. Витягує параметри ризикової дії.
    2. Викликає `decision_handler(interrupt_data)` (якщо передано) або повертає поточний стан.
    3. Якщо handler повернув canonical-рішення (decision, reason, args) —
       відновлює граф через Command(resume=...).
    """
    config = {"configurable": {"thread_id": thread_id}}

    state = graph.get_state(config, subgraphs=True)
    interrupt_val = _interrupt_value(state)
    # Якщо граф уже зупинений на interrupt
    if interrupt_val is not None:
        if decision_handler:
            decision = decision_handler(interrupt_val)
            return graph.invoke(Command(resume=decision), config=config)
        return {"status": "interrupted", "interrupt": interrupt_val, "state": state}
    if not state.next and state.values.get("completed", False):
        return dict(state.values)

    # Початковий запуск
    result = graph.invoke(
        {"messages": [HumanMessage(content=user_query)]},
        config=config,
    )

    state = graph.get_state(config, subgraphs=True)
    interrupt_val = _interrupt_value(state)
    if interrupt_val is not None:
        if decision_handler:
            decision = decision_handler(interrupt_val)
            return graph.invoke(Command(resume=decision), config=config)
        return {"status": "interrupted", "interrupt": interrupt_val, "state": state}

    return result
