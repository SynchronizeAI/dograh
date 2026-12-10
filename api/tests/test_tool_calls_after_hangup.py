"""Simulate tool execution against call disposal and real LLM task cleanup."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import pytest_asyncio
from pipecat.clocks.system_clock import SystemClock
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import FunctionCallResultFrame, FunctionCallResultProperties
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.services.llm_service import FunctionCallFromLLM, FunctionCallParams
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.utils.asyncio.task_manager import TaskManager
from pydantic import TypeAdapter

from api.schemas.tool import ToolMessages
from api.services.workflow.pipecat_engine import PipecatEngine
from api.services.workflow.pipecat_engine_custom_tools import CustomToolManager
from api.services.workflow.tools import custom_tool


@pytest_asyncio.fixture
async def running_engine(simple_workflow):
    with patch.object(OpenAILLMService, "create_client"):
        llm = OpenAILLMService(api_key="test-key")
    worker = SimpleNamespace(app_resources=None, worker_runner=None)
    await llm.setup(
        FrameProcessorSetup(
            clock=SystemClock(), task_manager=TaskManager(), pipeline_worker=worker
        )
    )
    llm.push_frame = AsyncMock()
    llm.broadcast_frame = AsyncMock()
    engine = PipecatEngine(
        llm=llm,
        workflow=simple_workflow,
        context=LLMContext(),
        call_context_vars={},
        workflow_run_id=123,
    )
    yield engine, llm
    await llm.cleanup()
    if hasattr(engine.active_agent, "finish_tool_calls"):
        await engine.active_agent.finish_tool_calls()


def call(engine, name, call_id="booking-1"):
    return FunctionCallFromLLM(
        context=engine.context,
        function_name=name,
        tool_call_id=call_id,
        arguments={"slot": "10:00"},
    )


def params(engine, name="save_booking", call_id="booking-1"):
    return FunctionCallParams(
        function_name=name,
        tool_call_id=call_id,
        arguments={"slot": "10:00"},
        context=engine.context,
        llm=engine.active_agent.llm,
        pipeline_worker=SimpleNamespace(app_resources=None),
        result_callback=AsyncMock(),
    )


@pytest.mark.asyncio
async def test_message_owner_is_selected_in_llm_batch_order(running_engine):
    engine, llm = running_engine
    engine.queue_speech = AsyncMock()
    release = asyncio.Event()
    entered = asyncio.Queue()

    async def handler(params):
        entered.put_nowait(params.function_name)
        await release.wait()
        await params.result_callback({"ok": True})

    for name in ["silent", "second", "third"]:
        messages = (
            None
            if name == "silent"
            else TypeAdapter(ToolMessages).validate_python(
                [{"event": "start", "type": "text", "text": name}]
            )
        )
        llm.register_function(
            name, engine.active_agent.bind_tool(engine, handler, messages=messages)
        )
    try:
        await llm.run_function_calls(
            [call(engine, name, name) for name in ["silent", "second", "third"]]
        )
        for _ in range(3):
            await asyncio.wait_for(entered.get(), 1)
        assert engine.queue_speech.await_count == 1
        assert engine.queue_speech.call_args.kwargs["text"] == "second"
    finally:
        release.set()
        await engine.finish_tool_calls()


@pytest.mark.asyncio
async def test_started_save_survives_hangup_and_llm_cleanup(running_engine):
    engine, llm = running_engine
    started, release, completed = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def save(p):
        started.set()
        await release.wait()
        completed.set()
        await p.result_callback({"saved": True})

    llm.register_function("save_booking", engine.active_agent.bind_tool(engine, save))
    await llm.run_function_calls([call(engine, "save_booking")])
    await asyncio.wait_for(started.wait(), 1)
    engine._call_disposed = True
    await llm.cleanup()
    release.set()
    await asyncio.wait_for(completed.wait(), 1)
    await engine.active_agent.finish_tool_calls()
    assert engine._gathered_context["tool_results"][0]["result"] == {"saved": True}


@pytest.mark.asyncio
@pytest.mark.parametrize("transition_first", [False, True])
async def test_mixed_batch_waits_for_save_before_transition_and_records_it(
    running_engine, transition_first
):
    engine, llm = running_engine
    save_started, release_save, ended, saved = (
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
    )

    async def save(p):
        save_started.set()
        await release_save.wait()
        await p.result_callback({"saved": True})
        saved.set()

    async def end(p):
        assert saved.is_set()
        assert engine._gathered_context["tool_results"][0]["result"] == {"saved": True}
        engine._call_disposed = True
        ended.set()
        await p.result_callback(
            {"ended": True}, properties=FunctionCallResultProperties(run_llm=False)
        )

    llm.register_function("save_booking", engine.active_agent.bind_tool(engine, save))
    llm.register_function(
        "end_call",
        engine.active_agent.bind_tool(engine, end, is_node_transition=True),
        is_node_transition=True,
    )
    calls = [call(engine, "save_booking"), call(engine, "end_call", "end-1")]
    await llm.run_function_calls(calls[::-1] if transition_first else calls)
    await asyncio.wait_for(save_started.wait(), 1)
    assert not ended.is_set()
    release_save.set()
    await asyncio.wait_for(ended.wait(), 1)
    await llm.cleanup()
    await asyncio.wait_for(saved.wait(), 1)
    await engine.active_agent.finish_tool_calls()
    assert [r["function_name"] for r in engine._gathered_context["tool_results"]] == [
        "save_booking"
    ]


@pytest.mark.asyncio
async def test_finish_cancels_async_http_tool_but_waits_for_sync_tool(running_engine):
    engine, llm = running_engine
    async_started, async_cancelled, release_async = (
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
    )
    sync_started, release_sync = asyncio.Event(), asyncio.Event()

    async def async_http(params):
        async_started.set()
        try:
            await release_async.wait()
        except asyncio.CancelledError:
            async_cancelled.set()
            raise

    async def sync_tool(params):
        sync_started.set()
        await release_sync.wait()
        await params.result_callback({"saved": True})

    llm.register_function(
        "async_http",
        engine.active_agent.bind_tool(engine, async_http, cancel_on_finish=True),
    )
    llm.register_function("sync_tool", engine.active_agent.bind_tool(engine, sync_tool))
    await llm.run_function_calls(
        [call(engine, "async_http", "async-1"), call(engine, "sync_tool", "sync-1")]
    )
    await asyncio.wait_for(async_started.wait(), 1)
    await asyncio.wait_for(sync_started.wait(), 1)

    finishing = asyncio.create_task(engine.finish_tool_calls())
    try:
        await asyncio.wait_for(async_cancelled.wait(), 1)
        assert not finishing.done()
        release_sync.set()
        await asyncio.wait_for(finishing, 1)
    finally:
        release_async.set()
        release_sync.set()
        await asyncio.gather(finishing, return_exceptions=True)


@pytest.mark.asyncio
async def test_end_call_does_not_wait_for_async_http_sibling(running_engine):
    engine, llm = running_engine
    async_started, async_cancelled, ended = (
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
    )

    async def async_http(_params):
        async_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            async_cancelled.set()
            raise

    async def end_call(params):
        ended.set()
        await params.result_callback(
            {"ended": True},
            properties=FunctionCallResultProperties(run_llm=False),
        )

    llm.register_function(
        "async_http",
        engine.active_agent.bind_tool(engine, async_http, cancel_on_finish=True),
    )
    llm.register_function(
        "end_call",
        engine.active_agent.bind_tool(engine, end_call, is_node_transition=True),
        is_node_transition=True,
    )
    await llm.run_function_calls(
        [call(engine, "async_http", "async-1"), call(engine, "end_call", "end-1")]
    )
    try:
        await asyncio.wait_for(async_started.wait(), 1)
        await asyncio.wait_for(ended.wait(), 1)
        assert not async_cancelled.is_set()
    finally:
        await asyncio.wait_for(engine.finish_tool_calls(), 1)
    assert async_cancelled.is_set()


@pytest.mark.asyncio
async def test_failed_sibling_prevents_transition_and_returns_typed_not_run(running_engine):
    engine, llm = running_engine
    ended = AsyncMock()
    frames = asyncio.Queue()

    async def save(p):
        await p.result_callback(
            {"status": "unknown", "retryable": False, "error": "tool_timeout"},
            properties=FunctionCallResultProperties(is_error=True),
        )

    async def broadcast(frame_cls, **kwargs):
        if frame_cls is FunctionCallResultFrame:
            frames.put_nowait(kwargs)

    llm.broadcast_frame = broadcast
    llm.register_function("save_booking", engine.active_agent.bind_tool(engine, save))
    llm.register_function(
        "end_call", engine.active_agent.bind_tool(engine, ended, is_node_transition=True),
        is_node_transition=True,
    )
    await llm.run_function_calls([
        FunctionCallFromLLM(context=engine.context, function_name="save_booking",
                            tool_call_id="save-1", arguments={}),
        FunctionCallFromLLM(context=engine.context, function_name="end_call",
                            tool_call_id="end-1", arguments={}),
    ])
    results = [await frames.get(), await frames.get()]

    ended.assert_not_awaited()
    end_result = next(result for result in results if result["function_name"] == "end_call")
    assert end_result["result"] == {
        "status": "not_run",
        "retryable": True,
        "error": "same_response_tool_failed",
        "detail": "A tool in this response failed; the call was not ended",
    }
    assert end_result["properties"].is_error is True
    assert end_result["properties"].run_llm is True
    assert engine._call_disposed is False
    await engine.finish_tool_calls()


@pytest.mark.asyncio
async def test_native_tool_arguments_are_validated_before_handler(running_engine):
    engine, llm = running_engine
    called = []
    frames = asyncio.Queue()
    engine.context.set_tools(ToolsSchema([FunctionSchema(
        "save_booking", "save", {
            "slot": {"type": "string", "enum": ["10:00"]},
            "count": {"type": "integer"},
        }, ["slot"]
    )]))

    async def save(p):
        called.append(p.arguments)
        await p.result_callback({"saved": True})

    async def broadcast(frame_cls, **kwargs):
        if frame_cls is FunctionCallResultFrame:
            frames.put_nowait(kwargs)

    llm.broadcast_frame = broadcast
    llm.register_function("save_booking", engine.active_agent.bind_tool(engine, save))
    await llm.run_function_calls([FunctionCallFromLLM(
        context=engine.context, function_name="save_booking", tool_call_id="bad-args",
        arguments={"slot": "tomorrow"},
    )])
    invalid = await frames.get()

    assert called == []
    assert invalid["result"]["status"] == "invalid"
    assert invalid["result"]["error"] == "invalid_arguments"
    assert invalid["properties"].is_error is True
    await llm.run_function_calls([FunctionCallFromLLM(
        context=engine.context, function_name="save_booking", tool_call_id="numeric-string",
        arguments={"slot": "10:00", "count": "3", "extra": True},
    )])
    await frames.get()
    assert called == [{"slot": "10:00", "count": "3", "extra": True}]


@pytest.mark.asyncio
async def test_tool_round_cap_disables_tools_and_resets_on_next_turn(running_engine):
    engine, llm = running_engine
    tools = ToolsSchema([FunctionSchema("lookup", "lookup", {}, [])])
    engine.context.set_tools(tools)
    results, calls = asyncio.Queue(), []

    async def lookup(p):
        calls.append(p.tool_call_id)
        await p.result_callback({"ok": True})

    async def broadcast(frame_cls, **kwargs):
        if frame_cls is FunctionCallResultFrame:
            results.put_nowait(kwargs)

    llm.broadcast_frame = broadcast
    llm.register_function("lookup", engine.active_agent.bind_tool(engine, lookup))

    async def invoke(call_id):
        await llm.run_function_calls([FunctionCallFromLLM(
            context=engine.context, function_name="lookup", tool_call_id=call_id, arguments={}
        )])
        return await results.get()

    for round_number in range(1, 5):
        assert (await invoke(f"round-{round_number}"))["result"] == {"ok": True}
    capped = await invoke("round-5")
    assert capped["result"]["error"] == "tool_step_limit"
    assert len(calls) == 4
    assert not isinstance(engine.context.tools, ToolsSchema)

    await engine._interrupt_tool_waiting_speech()
    assert engine.context.tools is tools
    assert (await invoke("next-turn"))["result"] == {"ok": True}
    assert len(calls) == 5


@pytest.mark.asyncio
async def test_owner_deadline_wins_pipecat_timer_with_controlled_clock(
    running_engine, monkeypatch
):
    import api.services.workflow.tool_execution as execution_module
    import pipecat.services.llm_service as llm_module

    engine, llm = running_engine
    result, owner_started, framework_started = asyncio.Event(), asyncio.Event(), asyncio.Event()
    framework_cancelled = asyncio.Event()
    frames = []

    class Clock:
        now = 0.0
        timeouts = []
        sleepers = []

        class Timeout:
            def __init__(self, clock, delay):
                self.clock, self.deadline = clock, clock.now + delay
                self.task, self.expired = None, False
                clock.timeouts.append(self)

            async def __aenter__(self):
                self.task = asyncio.current_task()
                owner_started.set()

            async def __aexit__(self, kind, exc, tb):
                if self.expired and kind is asyncio.CancelledError:
                    raise TimeoutError

        def timeout(self, delay):
            return self.Timeout(self, delay)

        async def sleep(self, delay):
            future = asyncio.get_running_loop().create_future()
            self.sleepers.append((self.now + delay, future))
            framework_started.set()
            try:
                await future
            except asyncio.CancelledError:
                framework_cancelled.set()
                raise

        def advance(self, to):
            self.now = to
            for timeout in self.timeouts:
                if timeout.deadline <= to and timeout.task is not None:
                    timeout.expired = True
                    timeout.task.cancel()
            for deadline, future in self.sleepers:
                if deadline <= to and not future.done():
                    future.set_result(None)

    class AsyncProxy:
        def __init__(self, **overrides):
            self.overrides = overrides

        def __getattr__(self, name):
            return self.overrides.get(name, getattr(asyncio, name))

    clock = Clock()
    monkeypatch.setattr(execution_module, "asyncio", AsyncProxy(timeout=clock.timeout))
    monkeypatch.setattr(llm_module, "asyncio", AsyncProxy(sleep=clock.sleep))

    async def hanging(p):
        await asyncio.Event().wait()

    async def broadcast(frame_cls, **kwargs):
        if frame_cls is FunctionCallResultFrame:
            frames.append(kwargs)
            result.set()

    llm.broadcast_frame = broadcast
    llm.register_function(
        "slow", engine.active_agent.bind_tool(engine, hanging, timeout_secs=0.05),
        timeout_secs=0.05,
    )
    await llm.run_function_calls([FunctionCallFromLLM(
        context=engine.context, function_name="slow", tool_call_id="deadline", arguments={}
    )])
    await owner_started.wait()
    await framework_started.wait()
    assert llm._functions["slow"].timeout_secs == pytest.approx(0.05)
    clock.advance(clock.timeouts[0].deadline)
    await result.wait()
    await framework_cancelled.wait()

    assert frames[0]["result"] == {
        "status": "unknown", "retryable": False, "error": "tool_timeout"
    }
    assert frames[0]["properties"].is_error is True
    await engine.finish_tool_calls()


@pytest.mark.asyncio
async def test_repeated_tool_calls_preserve_registry_timeout(running_engine):
    engine, llm = running_engine
    results = asyncio.Queue()

    async def slow_but_successful(p):
        await asyncio.sleep(0.03)
        await p.result_callback({"ok": True})

    async def broadcast(frame_cls, **kwargs):
        if frame_cls is FunctionCallResultFrame:
            results.put_nowait(kwargs)

    llm.broadcast_frame = broadcast
    llm.register_function(
        "slow",
        engine.active_agent.bind_tool(engine, slow_but_successful, timeout_secs=0.01),
        timeout_secs=0.08,
    )
    registry_item = llm._functions["slow"]

    for index in range(3):
        await llm.run_function_calls([FunctionCallFromLLM(
            context=engine.context,
            function_name="slow",
            tool_call_id=f"repeat-{index}",
            arguments={},
        )])
        result = await asyncio.wait_for(results.get(), 1)
        assert result["result"] == {"ok": True}
        assert llm._functions["slow"] is registry_item
        assert registry_item.timeout_secs == pytest.approx(0.08)

    await engine.finish_tool_calls()


@pytest.mark.asyncio
async def test_accepted_batch_survives_cleanup_before_runner_tasks_start(
    running_engine,
):
    engine, llm = running_engine
    saved = asyncio.Event()

    async def save(p):
        saved.set()
        await p.result_callback({"saved": True})

    llm.register_function("save_booking", engine.active_agent.bind_tool(engine, save))
    await llm.run_function_calls([call(engine, "save_booking")])
    engine._call_disposed = True
    await llm.cleanup()
    await asyncio.wait_for(saved.wait(), 1)
    await engine.active_agent.finish_tool_calls()
    assert engine._gathered_context["tool_results"][0]["status"] == "completed"


@pytest.mark.asyncio
async def test_transition_after_hangup_is_not_executed(running_engine):
    engine, _llm = running_engine
    handler = AsyncMock()
    bound = engine.active_agent.bind_tool(engine, handler, is_node_transition=True)
    engine._call_disposed = True
    p = params(engine, "end_call")
    await bound(p)
    handler.assert_not_awaited()
    p.result_callback.assert_awaited_once()
    assert p.result_callback.await_args.kwargs["properties"].run_llm is False


@pytest.mark.asyncio
@pytest.mark.parametrize("through_llm", [False, True])
async def test_new_ordinary_tool_after_hangup_is_not_accepted(
    running_engine, through_llm
):
    engine, llm = running_engine
    handler = AsyncMock()
    bound = engine.active_agent.bind_tool(engine, handler)
    llm.register_function("save_booking", bound)
    engine._call_disposed = True

    if through_llm:
        await llm.run_function_calls([call(engine, "save_booking")])
    else:
        await bound(params(engine))
    await asyncio.wait_for(engine.active_agent.finish_tool_calls(), 1)

    handler.assert_not_awaited()
    assert not engine._gathered_context.get("tool_results")


@pytest.mark.asyncio
async def test_hangup_cancels_running_transition_while_waiting_for_save(running_engine):
    engine, _llm = running_engine
    transition_started, save_started = asyncio.Event(), asyncio.Event()
    release_transition, release_save = asyncio.Event(), asyncio.Event()
    waiting_for_tools = asyncio.Event()
    transition_action = AsyncMock()
    original_finish = engine.finish_tool_calls

    async def finish():
        waiting_for_tools.set()
        await original_finish()

    async def transition(p):
        transition_started.set()
        await release_transition.wait()
        await transition_action()

    async def save(p):
        save_started.set()
        await release_save.wait()
        await p.result_callback({"saved": True})

    engine.finish_tool_calls = finish
    engine.perform_final_variable_extraction = AsyncMock()
    engine.retire_agents = AsyncMock()
    engine.call_worker = SimpleNamespace(queue_frame=AsyncMock())
    transition_task = asyncio.create_task(
        engine.active_agent.bind_tool(engine, transition, is_node_transition=True)(
            params(engine, "end_call", "end-1")
        )
    )
    save_task = asyncio.create_task(
        engine.active_agent.bind_tool(engine, save)(params(engine))
    )
    await asyncio.wait_for(transition_started.wait(), 1)
    await asyncio.wait_for(save_started.wait(), 1)
    ending = asyncio.create_task(
        engine.end_call_with_reason("user_hangup", abort_immediately=True)
    )
    try:
        await asyncio.wait_for(waiting_for_tools.wait(), 1)
        release_transition.set()
        await asyncio.wait_for(
            asyncio.gather(transition_task, return_exceptions=True), 1
        )
        transition_action.assert_not_awaited()
        assert not ending.done()
    finally:
        release_transition.set()
        release_save.set()
        await asyncio.wait_for(asyncio.gather(ending, save_task), 1)


@pytest.mark.asyncio
async def test_save_executes_once_and_keeps_normal_result_callback(running_engine):
    engine, _llm = running_engine
    executions = []

    async def save(p):
        executions.append(p.tool_call_id)
        await p.result_callback({"saved": True})

    bound = engine.active_agent.bind_tool(engine, save)
    p = params(engine)
    await asyncio.gather(bound(p), bound(p))
    assert executions == ["booking-1"]
    assert engine._gathered_context["tool_results"][0]["result"] == {"saved": True}
    p.result_callback.assert_awaited_once()


@pytest.mark.asyncio
async def test_tool_timeout_is_bounded_and_recorded_after_hangup(running_engine):
    engine, _llm = running_engine
    started = asyncio.Event()

    async def save(p):
        started.set()
        await asyncio.Event().wait()

    bound = engine.active_agent.bind_tool(engine, save, timeout_secs=0.02)
    p = params(engine)
    task = asyncio.create_task(bound(p))
    await started.wait()
    engine._call_disposed = True
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    await asyncio.wait_for(engine.active_agent.finish_tool_calls(), 1)
    result = engine._gathered_context["tool_results"][0]
    assert result["status"] == "failed"
    assert result["result"] == {
        "status": "unknown",
        "retryable": False,
        "error": "tool_timeout",
    }
    p.result_callback.assert_not_awaited()


@pytest.mark.asyncio
async def test_mcp_connection_stays_open_until_tool_finishes(running_engine):
    engine, _llm = running_engine
    started, release = asyncio.Event(), asyncio.Event()
    session = SimpleNamespace(close_managed=AsyncMock())
    engine.active_agent.mcp_sessions["test"] = session

    async def save(p):
        started.set()
        await release.wait()
        session.close_managed.assert_not_awaited()
        await p.result_callback({"saved": True})

    bound = engine.active_agent.bind_tool(engine, save)
    task = asyncio.create_task(bound(params(engine)))
    await started.wait()
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    closing = asyncio.create_task(engine.active_agent.close_mcp_sessions())
    await asyncio.sleep(0)
    session.close_managed.assert_not_awaited()
    release.set()
    await asyncio.wait_for(closing, 1)
    session.close_managed.assert_awaited_once()


@pytest.mark.asyncio
async def test_hangup_waits_for_http_booking_before_final_extraction(
    running_engine, monkeypatch
):
    engine, llm = running_engine
    requested, release = asyncio.Event(), asyncio.Event()
    requests = []
    async_client = httpx.AsyncClient

    async def crm(request):
        requests.append(json.loads(request.content))
        requested.set()
        await release.wait()
        return httpx.Response(201, json={"booking_id": "test-booking-1"})

    monkeypatch.setattr(
        custom_tool.httpx,
        "AsyncClient",
        lambda **kwargs: async_client(transport=httpx.MockTransport(crm), **kwargs),
    )
    tool = SimpleNamespace(
        name="Save booking",
        tool_uuid="booking-tool",
        category="http_api",
        definition={
            "type": "http_api",
            "config": {"method": "POST", "url": "https://crm.example.com/bookings"},
        },
    )
    manager = CustomToolManager(engine)
    manager.get_organization_id = AsyncMock(return_value=1)
    handler = manager._create_http_tool_handler(tool, "save_booking")
    llm.register_function(
        "save_booking", engine.active_agent.bind_tool(engine, handler)
    )
    engine.perform_final_variable_extraction = AsyncMock()
    engine.retire_agents = AsyncMock()
    engine.call_worker = SimpleNamespace(queue_frame=AsyncMock())

    await llm.run_function_calls([call(engine, "save_booking")])
    await asyncio.wait_for(requested.wait(), 1)
    ending = asyncio.create_task(
        engine.end_call_with_reason("user_hangup", abort_immediately=True)
    )
    try:
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert engine.is_call_disposed()
        await llm.cleanup()
        engine.perform_final_variable_extraction.assert_not_awaited()
        engine.retire_agents.assert_not_awaited()
        assert not ending.done()
    finally:
        release.set()
        await asyncio.wait_for(ending, 1)
    assert requests == [{"slot": "10:00"}]
    result = engine._gathered_context["tool_results"][0]
    assert result["result"]["data"] == {"booking_id": "test-booking-1"}
    engine.perform_final_variable_extraction.assert_awaited_once()
