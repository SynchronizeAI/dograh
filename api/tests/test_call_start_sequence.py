"""The call-start sequence: ring until the fetch settles, then build and open.

The same sequence runs for every transport and both pipeline shapes, so it is
exercised here against stubs rather than per transport.
"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.assemblyai.stt import AssemblyAISTTService
from pipecat.services.soniox.stt import SonioxSTTService
from websockets.protocol import State

from api.services.pipecat import event_handlers, pre_call_fetch
from api.services.pipecat.event_handlers import register_event_handlers
from api.services.pipecat.fallback_stt import FallbackSTTService
from api.services.pipecat.pre_call_fetch import PreCallFetchResult
from api.services.pipecat.termination_funnel_processor import TerminationFunnelProcessor
from api.services.workflow import pipecat_engine_custom_tools as custom_tools
from api.services.workflow.pipecat_engine import PipecatEngine
from api.services.workflow.pipecat_engine_context_composer import (
    compose_functions_for_node,
)

RUN_CONFIG = "authorized-configuration"


class EventSource:
    def __init__(self):
        self.handlers = {}

    def event_handler(self, name):
        def register(fn):
            self.handlers[name] = fn
            return fn

        return register


class Call:
    """One call's start sequence wired to stubs, with an ordered event log."""

    def __init__(self, monkeypatch, *, fetch_task, is_child=True, stt=None):
        self.events: list[str] = []
        self.task, self.transport = EventSource(), EventSource()
        self.transport.output = Mock(
            return_value=SimpleNamespace(queue_frame=AsyncMock())
        )
        self.ring_started = asyncio.Event()
        self.ring_stopped = asyncio.Event()
        self.engine = PipecatEngine(
            workflow=None, call_context_vars={"customer": "before"}
        )
        self.engine.active_agent.workflow = SimpleNamespace(
            start_node_id="start", nodes={}
        )
        self.engine.active_agent.is_child = is_child
        self.engine.set_node = AsyncMock()
        self.engine.queue_node_opening = AsyncMock()
        self.engine.call_monitor = Mock()
        self.engine.start_initial_agent = AsyncMock(return_value=True)
        self.engine.finalize_initial_agent = Mock(
            side_effect=lambda config: self.events.append(f"finalize:{config}")
        )
        self.engine.build_initial_agent_services = Mock(
            side_effect=lambda config: self.events.append(f"build:{config}")
        )
        self.engine.prepare_initial_agent = AsyncMock(return_value=True)
        self.engine.discard_initial_agent = AsyncMock()
        self.engine.record_context = Mock()
        self.engine.is_call_disposed = Mock(return_value=False)
        self.engine.end_call_with_reason = AsyncMock()
        self.engine._audio_config = SimpleNamespace(transport_out_sample_rate=16000)

        async def ring(*, stop_event, sample_rate, queue_frame, **_kwargs):
            assert sample_rate == 16000
            self.events.append("ring:start")
            self.ring_started.set()
            await stop_event.wait()
            self.events.append("ring:stop")
            self.ring_stopped.set()

        monkeypatch.setattr(
            "api.services.pipecat.audio_playback.play_hold_audio_loop", ring
        )
        self.apply_overrides = AsyncMock(return_value=None)
        monkeypatch.setattr(
            event_handlers, "apply_pre_call_model_overrides", self.apply_overrides
        )
        monkeypatch.setattr(event_handlers, "_capture_call_event", AsyncMock())
        self.persist = AsyncMock()
        monkeypatch.setattr(
            event_handlers.db_client, "update_workflow_run", self.persist
        )
        self.workflow_run = SimpleNamespace(id=1)
        register_event_handlers(
            task=self.task,
            transport=self.transport,
            workflow_run_id=1,
            engine=self.engine,
            audio_buffer=SimpleNamespace(
                start_recording=AsyncMock(), stop_recording=AsyncMock()
            ),
            in_memory_logs_buffer=SimpleNamespace(),
            transcript_log_coordinator=SimpleNamespace(),
            pipeline_metrics_aggregator=SimpleNamespace(),
            termination_funnel=TerminationFunnelProcessor(),
            audio_config=SimpleNamespace(pipeline_sample_rate=16000),
            pre_call_fetch_task=fetch_task,
            workflow_run=self.workflow_run,
            organization_id=7,
            run_model_configuration=RUN_CONFIG,
            stt=stt,
        )

    async def ready(self) -> asyncio.Task:
        await self.task.handlers["on_pipeline_started"](self.task, None)
        return asyncio.create_task(
            self.transport.handlers["on_client_connected"](self.transport, None)
        )


def pending_fetch(result: PreCallFetchResult):
    release = asyncio.Event()

    async def fetch():
        await release.wait()
        return result

    return asyncio.create_task(fetch()), release


def test_finalizing_a_prebuilt_agent_does_not_build_services_again():
    engine = PipecatEngine(workflow=None, call_context_vars={})
    engine.active_agent.is_child = True
    factory = Mock()

    def populate(agent, *, user_config):
        agent.llm = object()
        agent.runtime_configuration = {"llm_model": user_config}

    factory.populate.side_effect = populate
    engine.set_agent_factory(factory)

    engine.build_initial_agent_services(RUN_CONFIG)
    engine.finalize_initial_agent(RUN_CONFIG)

    factory.populate.assert_called_once_with(
        engine.active_agent, user_config=RUN_CONFIG
    )
    assert engine._call_context_vars["runtime_configuration"] == {
        "llm_model": RUN_CONFIG
    }


@pytest.mark.asyncio
async def test_replacing_the_initial_agent_keeps_call_mcp_sessions():
    engine = PipecatEngine(workflow=None, call_context_vars={})
    engine.active_agent.is_child = True
    session = SimpleNamespace(close_managed=AsyncMock())
    engine.active_agent.mcp_sessions["tool"] = session

    await engine.discard_initial_agent(reset=True)

    assert engine.active_agent.mcp_sessions == {"tool": session}
    session.close_managed.assert_not_awaited()


@pytest.mark.asyncio
async def test_rings_until_the_fetch_settles_then_builds_the_agent_from_it(
    monkeypatch,
):
    fetched = PreCallFetchResult(
        initial_context={"customer": "after"},
        model_overrides={"tts": {"settings": {"voice": "Alice"}}},
        outcome="completed",
    )
    fetch_task, release = pending_fetch(fetched)
    call = Call(monkeypatch, fetch_task=fetch_task)
    call.apply_overrides.return_value = "patched-configuration"
    connected = await call.ready()
    try:
        await asyncio.wait_for(call.ring_started.wait(), 1)
        call.engine.finalize_initial_agent.assert_not_called()
        call.engine.start_initial_agent.assert_not_awaited()
        release.set()
        await asyncio.wait_for(connected, 1)
    finally:
        connected.cancel()

    assert call.events == [
        f"build:{RUN_CONFIG}",
        "ring:start",
        "ring:stop",
        "finalize:patched-configuration",
    ]
    call.engine.build_initial_agent_services.assert_called_once_with(RUN_CONFIG)
    call.engine.prepare_initial_agent.assert_awaited_once()
    call.engine.discard_initial_agent.assert_awaited_once_with(reset=True)
    assert call.engine._call_context_vars["customer"] == "after"
    call.apply_overrides.assert_awaited_once_with(
        organization_id=7,
        workflow_run=call.workflow_run,
        run_model_configuration=RUN_CONFIG,
        fetched=fetched,
    )
    assert call.engine.record_context.call_count == 2
    pre_call = call.engine.record_context.call_args_list[0].args[0]["pre_call"]
    assert pre_call["outcome"] == "completed"
    assert pre_call["elapsed_ms"] == 0
    assert isinstance(pre_call["waited_ms"], int) and pre_call["waited_ms"] >= 0
    assert call.engine.record_context.call_args_list[1].args[0] == {
        "pre_call_fetch_outcome": "completed"
    }
    call.persist.assert_awaited_once()
    assert call.persist.await_args.kwargs["initial_context"]["customer"] == "after"
    call.engine.start_initial_agent.assert_awaited_once()
    call.engine.set_node.assert_awaited_once_with("start")
    call.engine.queue_node_opening.assert_awaited_once()


@pytest.mark.asyncio
async def test_rejected_overrides_keep_the_authorized_configuration(monkeypatch):
    fetch_task, release = pending_fetch(
        PreCallFetchResult(model_overrides={"stt": {}}, outcome="completed")
    )
    release.set()
    call = Call(monkeypatch, fetch_task=fetch_task)
    connected = await call.ready()
    await asyncio.wait_for(connected, 1)
    call.apply_overrides.assert_awaited_once()
    call.engine.finalize_initial_agent.assert_called_once_with(RUN_CONFIG)
    call.engine.start_initial_agent.assert_awaited_once()


@pytest.mark.asyncio
async def test_realtime_run_ignores_model_overrides(monkeypatch):
    fetch_task, release = pending_fetch(
        PreCallFetchResult(
            initial_context={"customer": "after"},
            model_overrides={"tts": {"settings": {"voice": "Alice"}}},
            outcome="completed",
        )
    )
    release.set()
    call = Call(monkeypatch, fetch_task=fetch_task, is_child=False)
    connected = await call.ready()
    await asyncio.wait_for(connected, 1)
    call.apply_overrides.assert_not_awaited()
    call.engine.finalize_initial_agent.assert_called_once_with(RUN_CONFIG)
    assert call.engine._call_context_vars["customer"] == "after"


@pytest.mark.asyncio
async def test_hangup_while_ringing_stops_the_ringer_and_never_starts_the_agent(
    monkeypatch,
):
    fetch_task, release = pending_fetch(PreCallFetchResult(outcome="completed"))
    call = Call(monkeypatch, fetch_task=fetch_task)
    connected = await call.ready()
    try:
        await asyncio.wait_for(call.ring_started.wait(), 1)
        call.engine.is_call_disposed.return_value = True
        release.set()
        await asyncio.wait_for(connected, 1)
    finally:
        connected.cancel()
    assert call.events == [
        f"build:{RUN_CONFIG}",
        "ring:start",
        "ring:stop",
    ]
    call.engine.finalize_initial_agent.assert_not_called()
    call.engine.start_initial_agent.assert_not_awaited()
    call.engine.discard_initial_agent.assert_awaited_once_with()
    call.persist.assert_not_awaited()


@pytest.mark.asyncio
async def test_fetch_failure_discards_the_prepared_agent_and_stays_unopened(monkeypatch):
    release = asyncio.Event()

    async def fail_fetch():
        await release.wait()
        raise RuntimeError("fetch failed")

    call = Call(monkeypatch, fetch_task=asyncio.create_task(fail_fetch()))
    connected = await call.ready()
    await asyncio.wait_for(call.ring_started.wait(), 1)
    release.set()

    with pytest.raises(RuntimeError, match="fetch failed"):
        await asyncio.wait_for(connected, 1)

    call.engine.build_initial_agent_services.assert_called_once_with(RUN_CONFIG)
    call.engine.prepare_initial_agent.assert_awaited_once()
    call.engine.discard_initial_agent.assert_awaited_once_with()
    call.engine.finalize_initial_agent.assert_not_called()
    call.engine.start_initial_agent.assert_not_awaited()
    call.engine.set_node.assert_not_awaited()
    call.engine.queue_node_opening.assert_not_awaited()
    assert call.ring_stopped.is_set()


@pytest.mark.asyncio
async def test_without_a_fetch_the_agent_starts_at_once(monkeypatch):
    call = Call(monkeypatch, fetch_task=None)
    connected = await call.ready()
    await asyncio.wait_for(connected, 1)
    assert call.events == [f"finalize:{RUN_CONFIG}"]
    call.apply_overrides.assert_not_awaited()
    call.engine.record_context.assert_not_called()
    call.engine.start_initial_agent.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_fetch_that_already_settled_does_not_ring(monkeypatch):
    fetch_task, release = pending_fetch(
        PreCallFetchResult(initial_context={"customer": "after"}, outcome="completed")
    )
    release.set()
    await fetch_task
    call = Call(monkeypatch, fetch_task=fetch_task)
    connected = await call.ready()
    await asyncio.wait_for(connected, 1)
    assert call.events == [f"finalize:{RUN_CONFIG}"]
    assert call.engine._call_context_vars["customer"] == "after"
    assert (
        call.engine.record_context.call_args_list[0].args[0]["pre_call"]["waited_ms"]
        == 0
    )


@pytest.mark.asyncio
async def test_greeting_waits_for_fetch_and_tts_preparation(monkeypatch):
    fetched = PreCallFetchResult(
        initial_context={"customer": "after"}, outcome="completed"
    )
    fetch_task, release_fetch = pending_fetch(fetched)
    call = Call(monkeypatch, fetch_task=fetch_task)
    preparing, release_preparation = asyncio.Event(), asyncio.Event()
    preparation_done = False

    async def prepare():
        nonlocal preparation_done
        call.events.append("tts:connect:start")
        preparing.set()
        await release_preparation.wait()
        preparation_done = True
        call.events.append("tts:connect:done")
        return True

    async def set_node(_node_id):
        assert call.engine._call_context_vars["customer"] == "after"
        assert preparation_done
        call.events.append("node:set")

    async def queue_opening(**_kwargs):
        assert call.engine._call_context_vars["customer"] == "after"
        assert preparation_done
        call.events.append("greeting:request")

    call.engine.prepare_initial_agent.side_effect = prepare
    call.engine.set_node.side_effect = set_node
    call.engine.queue_node_opening.side_effect = queue_opening
    merge_context = event_handlers.merge_external_initial_context

    def record_context_merge(current, external):
        call.events.append("context:apply")
        return merge_context(current, external)

    monkeypatch.setattr(
        event_handlers, "merge_external_initial_context", record_context_merge
    )
    connected = await call.ready()
    try:
        await asyncio.wait_for(call.ring_started.wait(), 1)
        await asyncio.wait_for(preparing.wait(), 1)
        call.engine.finalize_initial_agent.assert_not_called()
        call.engine.queue_node_opening.assert_not_awaited()

        release_fetch.set()
        await asyncio.wait_for(call.ring_stopped.wait(), 1)
        assert call.engine._call_context_vars["customer"] == "before"
        call.engine.finalize_initial_agent.assert_not_called()
        call.engine.queue_node_opening.assert_not_awaited()

        release_preparation.set()
        await asyncio.wait_for(connected, 1)
    finally:
        connected.cancel()

    assert call.engine.build_initial_agent_services.call_count == 1
    assert call.events.index("tts:connect:done") < call.events.index("context:apply")
    assert call.events.index("context:apply") < call.events.index(
        "finalize:authorized-configuration"
    )
    assert call.events.index("finalize:authorized-configuration") < call.events.index(
        "node:set"
    ) < call.events.index("greeting:request")


@pytest.mark.asyncio
async def test_recorded_opening_does_not_wait_for_generation(monkeypatch):
    call = Call(monkeypatch, fetch_task=None)
    started, release = asyncio.Event(), asyncio.Event()

    async def start():
        started.set()
        await release.wait()
        return True

    call.engine.start_initial_agent.side_effect = start
    call.engine.get_start_greeting = Mock(return_value=("audio", "42"))
    connected = await call.ready()
    try:
        await asyncio.wait_for(connected, 1)
        await asyncio.wait_for(started.wait(), 1)
        call.engine.queue_node_opening.assert_awaited_once()
        assert not call.engine.generation_ready
        call.engine.set_node.assert_not_awaited()
        release.set()
        assert await call.engine.wait_for_generation_ready()
        call.engine.set_node.assert_awaited_once()
    finally:
        await call.engine.cancel_initial_agent_startup()


@pytest.mark.asyncio
async def test_realtime_recording_handoff_waits_for_node_preparation(monkeypatch):
    call = Call(monkeypatch, fetch_task=None, is_child=False)
    prepared = asyncio.Event()

    async def set_node(_node_id):
        await prepared.wait()

    call.engine.set_node.side_effect = set_node
    handler = AsyncMock()
    call.engine.active_agent.llm = SimpleNamespace(handle_prerecorded_greeting=handler)
    call.engine.begin_initial_agent_startup()
    handoff = asyncio.create_task(
        call.engine._open_realtime_after_recorded_greeting("Welcome.")
    )
    try:
        await asyncio.sleep(0)
        handler.assert_not_awaited()
        prepared.set()
        await asyncio.wait_for(handoff, 1)
        handler.assert_awaited_once_with(call.engine.context, "Welcome.")
    finally:
        handoff.cancel()
        await asyncio.gather(handoff, return_exceptions=True)
        await call.engine.cancel_initial_agent_startup()


@pytest.mark.asyncio
async def test_cancelling_one_waiter_keeps_shared_startup_running(monkeypatch):
    call = Call(monkeypatch, fetch_task=None)
    release = asyncio.Event()
    call.engine.start_initial_agent.side_effect = release.wait
    call.engine.begin_initial_agent_startup()
    waiter = asyncio.create_task(call.engine.wait_for_generation_ready())
    await asyncio.sleep(0)
    waiter.cancel()
    await asyncio.gather(waiter, return_exceptions=True)
    assert not call.engine._initial_agent_startup.done()
    release.set()
    assert await call.engine.wait_for_generation_ready()
    call.engine.start_initial_agent.assert_awaited_once()


@pytest.mark.asyncio
async def test_cleanup_cancels_preparation_and_prevents_node_setup(monkeypatch):
    call = Call(monkeypatch, fetch_task=None)
    entered, cancelled = asyncio.Event(), asyncio.Event()

    async def start():
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    call.engine.start_initial_agent.side_effect = start
    call.engine.begin_initial_agent_startup()
    await asyncio.wait_for(entered.wait(), 1)
    await call.engine.cleanup()
    assert cancelled.is_set()
    assert not await call.engine.wait_for_generation_ready()
    call.engine.set_node.assert_not_awaited()


def running_stt():
    """AssemblyAI with a Soniox backup, as both reception workflows run, on open
    sockets that only record what is sent; the backup's frames wait in a list."""
    primary = AssemblyAISTTService(api_key="test", sample_rate=16000)
    primary._websocket = SimpleNamespace(state=State.OPEN, send=AsyncMock())
    backup = SonioxSTTService(api_key="test", sample_rate=16000)
    backup.queue_frame = AsyncMock()
    return FallbackSTTService(primary, backup)


@pytest.mark.asyncio
@pytest.mark.parametrize("as_json_list", [False, True])
async def test_pre_call_speech_terms_reach_the_running_stt_without_holding_the_opening(
    monkeypatch, as_json_list
):
    stt = running_stt()
    reconnecting, reconnected = asyncio.Event(), asyncio.Event()

    async def slow_reconnect():
        reconnecting.set()
        await reconnected.wait()

    stt.backup._do_reconnect = slow_reconnect
    many = [f"Term {n}" for n in range(120)]
    raw_terms = ["Acme Roofing", " Jane Doe ", "", *many]
    fetch_task, release = pending_fetch(
        PreCallFetchResult(
            initial_context={"customer": "after"},
            speech_terms=raw_terms if as_json_list else ",".join(raw_terms),
            speech_text="Acme builds roofs.",
            speech_general={
                "business name": "Acme Plumbing",
                "service area": "Seoul",
                "services offered": "Drain repair, Boiler service",
                "staff names": "Jane Doe, Alex Kim",
            },
            outcome="completed",
        )
    )
    release.set()
    call = Call(monkeypatch, fetch_task=fetch_task, stt=stt)
    connected = await call.ready()
    await asyncio.wait_for(connected, 1)
    # Only the recognizer hears them: no prompt variable, nothing kept with the run.
    assert "speech_terms" not in call.engine._call_context_vars
    assert "speech_text" not in call.engine._call_context_vars
    assert "speech_terms" not in call.persist.await_args.kwargs["initial_context"]
    terms = ["Acme Roofing", "Jane Doe", *many]
    # AssemblyAI live, up to the 100 it takes.
    stt.primary._websocket.send.assert_awaited_once_with(
        json.dumps({"type": "UpdateConfiguration", "keyterms_prompt": terms[:100]})
    )
    assert "Acme+Roofing" in stt.primary._build_ws_url()  # a reconnect keeps them
    # The call opened with the backup's reconnect not yet begun; its own queue
    # applies the terms after.
    call.engine.start_initial_agent.assert_awaited_once()
    [(update,)] = [c.args for c in stt.backup.queue_frame.await_args_list]
    context = update.delta.context
    assert context.terms == terms
    assert context.text == "Acme builds roofs."
    assert [(item.key, item.value) for item in context.general] == [
        ("business name", "Acme Plumbing"),
        ("service area", "Seoul"),
        ("services offered", "Drain repair, Boiler service"),
        ("staff names", "Jane Doe, Alex Kim"),
    ]
    applying = asyncio.create_task(
        stt.backup.process_frame(update, FrameDirection.DOWNSTREAM)
    )
    try:
        await asyncio.wait_for(reconnecting.wait(), 1)
        assert stt.backup._settings.context.terms == terms
        assert stt.backup._settings.context.general == context.general
    finally:
        reconnected.set()
    await asyncio.wait_for(applying, 1)


@pytest.mark.asyncio
async def test_a_fetch_without_speech_terms_leaves_the_stt_alone(monkeypatch):
    stt = running_stt()
    fetch_task, release = pending_fetch(
        PreCallFetchResult(initial_context={"customer": "after"}, outcome="completed")
    )
    release.set()
    connected = await Call(monkeypatch, fetch_task=fetch_task, stt=stt).ready()
    await asyncio.wait_for(connected, 1)
    stt.primary._websocket.send.assert_not_awaited()
    stt.backup.queue_frame.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer,left_out",
    [
        ({"unavailable_tools": ["get_weather"]}, {"get_weather"}),
        ({}, set()),
    ],
)
async def test_the_model_is_not_given_a_tool_the_pre_call_named(
    monkeypatch, sample_tools, answer, left_out
):
    real_client = httpx.AsyncClient
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=answer))
    monkeypatch.setattr(
        pre_call_fetch.httpx,
        "AsyncClient",
        lambda **_: real_client(transport=transport),
    )
    call = Call(
        monkeypatch,
        fetch_task=asyncio.create_task(
            pre_call_fetch.execute_pre_call_fetch_result(
                url="https://hook.example/lookup",
                credential_uuid=None,
                call_context_vars={},
                workflow_id=7,
                organization_id=7,
            )
        ),
    )
    engine = call.engine
    engine.record_context = PipecatEngine.record_context.__get__(engine)
    await asyncio.wait_for(await call.ready(), timeout=5)

    monkeypatch.setattr(
        custom_tools.db_client,
        "get_tools_by_uuids",
        AsyncMock(return_value=sample_tools),
    )
    engine.active_agent.llm = Mock()
    manager = custom_tools.CustomToolManager(engine)
    manager.get_organization_id = AsyncMock(return_value=7)
    node = SimpleNamespace(
        document_uuids=None,
        tool_uuids=["a", "b", "c"],
        out_edges=[
            SimpleNamespace(get_function_name=lambda: "end_call", condition="Done")
        ],
    )
    given = await compose_functions_for_node(
        node=node, custom_tool_manager=manager, format_prompt=str
    )
    await manager.register_handlers(node.tool_uuids)

    tools = {"get_weather", "book_appointment", "customer_lookup"} - left_out
    assert {f.name for f in given} == tools | {"end_call"}
    registered = engine.active_agent.llm.register_function.call_args_list
    assert {c.args[0] for c in registered} == tools
