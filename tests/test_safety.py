import pytest

from safety import (
    RunConfig,
    canonicalize_tool_call,
    is_timed_out,
    update_repeat_guard,
)


def test_canonicalize_tool_call_is_independent_of_argument_order() -> None:
    first = canonicalize_tool_call("query_transactions", {"b": 2, "a": 1})
    second = canonicalize_tool_call("query_transactions", {"a": 1, "b": 2})

    assert first == second


def test_repeat_guard_blocks_the_third_identical_call() -> None:
    signature = canonicalize_tool_call("query_transactions", {"a": 1})

    last, count, blocked = update_repeat_guard(None, 0, signature, 3)
    assert (last, count, blocked) == (signature, 1, False)

    last, count, blocked = update_repeat_guard(last, count, signature, 3)
    assert (last, count, blocked) == (signature, 2, False)

    last, count, blocked = update_repeat_guard(last, count, signature, 3)
    assert (last, count, blocked) == (signature, 3, True)


def test_repeat_guard_resets_after_a_different_call() -> None:
    first = canonicalize_tool_call("query_transactions", {"a": 1})
    second = canonicalize_tool_call("query_transactions", {"a": 2})

    last, count, blocked = update_repeat_guard(None, 0, first, 3)
    assert (last, count, blocked) == (first, 1, False)

    last, count, blocked = update_repeat_guard(last, count, second, 3)
    assert (last, count, blocked) == (second, 1, False)


def test_timeout_is_inclusive() -> None:
    assert is_timed_out(10.0, 5.0, 15.0) is True
    assert is_timed_out(10.0, 5.0, 14.99) is False


def test_run_config_has_practical_task_defaults() -> None:
    assert RunConfig().model_dump() == {
        "max_steps": 10,
        "timeout_seconds": 120.0,
        "loop_threshold": 3,
    }


def test_run_config_rejects_invalid_limits() -> None:
    with pytest.raises(ValueError):
        RunConfig(max_steps=0)
