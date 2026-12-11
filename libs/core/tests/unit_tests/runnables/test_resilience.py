import asyncio
from collections import Counter
from typing import Any

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.runnables import (
    Runnable,
    RunnableBranch,
    RunnableLambda,
)


def _named_step(
    name: str, calls: Counter[str], result: Any = None
) -> Runnable[Any, Any]:
    def _run(value: Any) -> Any:
        calls[name] += 1
        return value if result is None else result

    return RunnableLambda(_run, name=name)


def _six_step_chain(
    calls: Counter[str],
    *,
    model_name: str,
    model: Any,
    suffix: str = "",
) -> Runnable[Any, Any]:
    steps = [
        _named_step("retrieve", calls),
        _named_step("rerank", calls),
        RunnableLambda(model, name=model_name),
        _named_step(f"compose{suffix}", calls),
        _named_step(f"policy{suffix}", calls),
        _named_step(f"finish{suffix}", calls),
    ]
    chain = steps[0]
    for step in steps[1:]:
        chain = chain | step
    return chain


def test_sequence_fallback_resumes_at_failed_step() -> None:
    calls: Counter[str] = Counter()

    def primary_model(_: Any) -> Any:
        calls["primary_model"] += 1
        msg = "primary timed out"
        raise TimeoutError(msg)

    def backup_model(value: Any) -> Any:
        calls["backup_model"] += 1
        return {**value, "answer": "backup"}

    primary = _six_step_chain(calls, model_name="primary_model", model=primary_model)
    backup = _six_step_chain(
        calls, model_name="backup_model", model=backup_model, suffix="_backup"
    )

    assert primary.with_fallbacks([backup]).invoke({}) == {"answer": "backup"}
    assert calls == Counter(
        {
            "retrieve": 1,
            "rerank": 1,
            "primary_model": 1,
            "backup_model": 1,
            "compose": 1,
            "policy": 1,
            "finish": 1,
        }
    )


async def test_sequence_fallback_resumes_at_failed_step_async() -> None:
    calls: Counter[str] = Counter()

    async def primary_model(_: Any) -> Any:
        calls["primary_model"] += 1
        msg = "primary timed out"
        raise TimeoutError(msg)

    async def backup_model(value: Any) -> Any:
        calls["backup_model"] += 1
        return {**value, "answer": "backup"}

    primary = _six_step_chain(calls, model_name="primary_model", model=primary_model)
    backup = _six_step_chain(
        calls, model_name="backup_model", model=backup_model, suffix="_backup"
    )

    assert await primary.with_fallbacks([backup]).ainvoke({}) == {"answer": "backup"}
    assert calls == Counter(
        {
            "retrieve": 1,
            "rerank": 1,
            "primary_model": 1,
            "backup_model": 1,
            "compose": 1,
            "policy": 1,
            "finish": 1,
        }
    )


def test_sequence_fallback_retries_primary_after_backup_failure() -> None:
    calls: Counter[str] = Counter()

    def primary_model(value: Any) -> Any:
        calls["primary_model"] += 1
        if calls["primary_model"] == 1:
            msg = "primary timed out"
            raise TimeoutError(msg)
        return {**value, "answer": "primary"}

    def backup_model(_: Any) -> Any:
        calls["backup_model"] += 1
        msg = "backup unavailable"
        raise RuntimeError(msg)

    primary = _six_step_chain(calls, model_name="primary_model", model=primary_model)
    backup = _six_step_chain(
        calls, model_name="backup_model", model=backup_model, suffix="_backup"
    )

    assert primary.with_fallbacks([backup]).invoke({}) == {"answer": "primary"}
    assert calls["retrieve"] == 1
    assert calls["rerank"] == 1
    assert calls["primary_model"] == 2
    assert calls["backup_model"] == 1
    assert calls["compose"] == 1
    assert calls["policy"] == 1
    assert calls["finish"] == 1


def test_model_fallback_retries_primary_after_backup_failure() -> None:
    calls: Counter[str] = Counter()

    def primary_model(value: Any) -> Any:
        calls["primary_model"] += 1
        if calls["primary_model"] == 1:
            msg = "primary timed out"
            raise TimeoutError(msg)
        return {**value, "answer": "primary"}

    def backup_model(_: Any) -> Any:
        calls["backup_model"] += 1
        msg = "backup unavailable"
        raise RuntimeError(msg)

    model = RunnableLambda(primary_model, name="primary_model").with_fallbacks(
        [RunnableLambda(backup_model, name="backup_model")]
    )

    assert model.invoke({}) == {"answer": "primary"}
    assert calls == Counter({"primary_model": 2, "backup_model": 1})


def test_model_fallback_batch_retries_primary_after_backup_failure() -> None:
    calls: Counter[str] = Counter()

    def primary_model(_: Any) -> Any:
        calls["primary_model"] += 1
        if calls["primary_model"] <= 2:
            msg = "primary timed out"
            raise TimeoutError(msg)
        return {"answer": "primary"}

    def backup_model(_: Any) -> Any:
        calls["backup_model"] += 1
        msg = "backup unavailable"
        raise RuntimeError(msg)

    model = RunnableLambda(primary_model, name="primary_model").with_fallbacks(
        [RunnableLambda(backup_model, name="backup_model")]
    )

    assert model.batch([{}, {}]) == [{"answer": "primary"}, {"answer": "primary"}]
    assert calls == Counter({"primary_model": 4, "backup_model": 2})


def test_sequence_fallback_batch_resumes_at_failed_step() -> None:
    calls: Counter[str] = Counter()

    def primary_model(_: Any) -> Any:
        calls["primary_model"] += 1
        msg = "primary timed out"
        raise TimeoutError(msg)

    def backup_model(value: Any) -> Any:
        calls["backup_model"] += 1
        return {**value, "answer": "backup"}

    primary = _six_step_chain(calls, model_name="primary_model", model=primary_model)
    backup = _six_step_chain(
        calls, model_name="backup_model", model=backup_model, suffix="_backup"
    )

    assert primary.with_fallbacks([backup]).batch([{}, {}]) == [
        {"answer": "backup"},
        {"answer": "backup"},
    ]
    assert calls["retrieve"] == 2
    assert calls["rerank"] == 2
    assert calls["primary_model"] == 2
    assert calls["backup_model"] == 2
    assert calls["compose"] == 2
    assert calls["policy"] == 2
    assert calls["finish"] == 2


def test_sequence_retry_only_retries_failed_step() -> None:
    calls: Counter[str] = Counter()
    attempts = {"model": 0}

    def model(value: Any) -> Any:
        calls["model"] += 1
        attempts["model"] += 1
        if attempts["model"] == 1:
            msg = "transient"
            raise TimeoutError(msg)
        return value

    chain = (
        _named_step("retrieve", calls)
        | _named_step("rerank", calls)
        | RunnableLambda(model, name="model")
        | _named_step("compose", calls)
        | _named_step("policy", calls)
        | _named_step("finish", calls)
    )

    assert (
        chain.with_retry(stop_after_attempt=2, wait_exponential_jitter=False).invoke({})
        == {}
    )
    assert calls == Counter(
        {
            "retrieve": 1,
            "rerank": 1,
            "model": 2,
            "compose": 1,
            "policy": 1,
            "finish": 1,
        }
    )


def test_branch_condition_error_uses_default_branch() -> None:
    class UnexpectedStructureError(Exception):
        pass

    def _condition(_: Any) -> bool:
        msg = "missing intent"
        raise UnexpectedStructureError(msg)

    branch = RunnableBranch(
        (_condition, lambda _: "matched"),
        lambda _: "fallback",
    )

    assert branch.invoke({}) == "fallback"


async def test_branch_condition_error_uses_default_branch_async() -> None:
    def _condition(_: Any) -> bool:
        msg = "missing intent"
        raise KeyError(msg)

    branch = RunnableBranch(
        (_condition, lambda _: "matched"),
        lambda _: "fallback",
    )

    assert await branch.ainvoke({}) == "fallback"


class _RecordingHandler(AsyncCallbackHandler):
    def __init__(self, request_id: int) -> None:
        self.request_id = request_id
        self.seen_request_ids: list[Any] = []

    async def on_chain_start(
        self,
        *args: Any,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        del args, kwargs
        self.seen_request_ids.append((metadata or {}).get("request_id"))


class _FailingHandler(AsyncCallbackHandler):
    async def on_chain_start(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        msg = "callback failed"
        raise RuntimeError(msg)


async def test_concurrent_fallbacks_keep_callbacks_isolated() -> None:
    def primary_model(_: Any) -> Any:
        msg = "primary timed out"
        raise TimeoutError(msg)

    def backup_model(value: Any) -> Any:
        return {**value, "answer": "backup"}

    calls: Counter[str] = Counter()
    primary = _six_step_chain(calls, model_name="primary_model", model=primary_model)
    backup = _six_step_chain(
        calls, model_name="backup_model", model=backup_model, suffix="_backup"
    )
    chain = primary.with_fallbacks([backup])

    handlers = [_RecordingHandler(i) for i in range(10)]

    async def _run(index: int) -> Any:
        callbacks: list[AsyncCallbackHandler] = [handlers[index]]
        if index == 3:
            callbacks.append(_FailingHandler())
        config: Any = {
            "callbacks": callbacks,
            "metadata": {"request_id": index},
            "tags": [f"request:{index}"],
        }
        return await chain.ainvoke({}, config)

    results = await asyncio.gather(*(_run(index) for index in range(10)))

    assert results == [{"answer": "backup"}] * 10
    for index, handler in enumerate(handlers):
        assert handler.seen_request_ids
        assert set(handler.seen_request_ids) == {index}


def test_fallback_exception_key_does_not_mutate_input() -> None:
    def _fail(_: dict[str, Any]) -> str:
        msg = "missing exception"
        raise ValueError(msg)

    def _fallback(inputs: dict[str, Any]) -> str:
        assert isinstance(inputs["exception"], ValueError)
        return "fallback"

    runnable = RunnableLambda(_fail).with_fallbacks(
        [RunnableLambda(_fallback)], exception_key="exception"
    )
    shared_input = {"question": "where is my order"}

    assert runnable.invoke(shared_input) == "fallback"

    assert shared_input == {"question": "where is my order"}
