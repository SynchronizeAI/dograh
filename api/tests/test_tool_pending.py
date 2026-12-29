"""An HTTP tool whose answer is 202 with X-Tool-Pending is not finished yet."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import (
    FunctionCallResultFrame,
    LLMContextFrame,
    LLMMessagesAppendFrame,
    UserStartedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
)
from pipecat.tests.utils import SleepFrame, run_test
from pydantic import TypeAdapter

from api.schemas.tool import ToolMessages
from api.services.pipecat.speech_playback import PlaybackOutcome
from api.services.workflow.agent_handoff_context import build_handoff_snapshot
from api.services.workflow.pipecat_engine_custom_tools import CustomToolManager
from api.services.workflow.tools import custom_tool
from api.tests.test_tool_calls_after_hangup import call, running_engine  # noqa: F401

PENDING = httpx.Response(202, headers={"X-Tool-Pending": "1"}, json={})
ANSWER = httpx.Response(200, json={"answer": "Friday works"})


@pytest.fixture
def server(monkeypatch):
    """Serve queued responses; with none queued a request stays open."""
    state = SimpleNamespace(
        responses=asyncio.Queue(), requests=[], closed=asyncio.Event()
    )
    client = httpx.AsyncClient

    async def respond(request):
        state.requests.append(request)
        try:
            return await state.responses.get()
        except asyncio.CancelledError:
            state.closed.set()
            raise

    monkeypatch.setattr(
        custom_tool.httpx,
        "AsyncClient",
        lambda **kwargs: client(transport=httpx.MockTransport(respond), **kwargs),
    )
    return state


def _tool():
    return SimpleNamespace(
        name="Ask",
        tool_uuid="ask-tool",
        category="http_api",
        definition={
            "type": "http_api",
            "config": {
                "method": "POST",
                "url": "https://crm.example.com/ask",
                "timeout_ms": 60000,
            },
        },
    )


@pytest.fixture
def ask(running_engine):  # noqa: F811
    """The engine with a background HTTP tool, ``ask``, and its frames recorded."""
    engine, llm = running_engine
    frames = []

    async def broadcast(frame_cls, **kwargs):
        frames.append(frame_cls(**kwargs))

    llm.broadcast_frame = broadcast
    manager = CustomToolManager(engine)
    manager.get_organization_id = AsyncMock(return_value=1)
    llm.register_function(
        "ask",
        engine.active_agent.bind_tool(
            engine,
            manager._create_http_tool_handler(_tool(), "ask"),
            cancel_on_finish=True,
        ),
        cancel_on_interruption=False,
    )
    return SimpleNamespace(engine=engine, llm=llm, frames=frames)


async def _until(condition):
    async with asyncio.timeout(2):
        while not condition():
            await asyncio.sleep(0.005)


def _results(ask):
    return [f for f in ask.frames if isinstance(f, FunctionCallResultFrame)]


async def _aggregate(ask, before_results=()):
    """Feed the recorded frames to the assistant aggregator; count LLM runs."""
    frames = []
    for frame in ask.frames:
        if isinstance(frame, FunctionCallResultFrame):
            frames += before_results
            before_results = ()
        frames += [frame, SleepFrame(0.02)]
    aggregator = LLMContextAggregatorPair(ask.engine.context).assistant()
    _, up = await run_test(aggregator, frames_to_send=frames)
    return sum(isinstance(f, LLMContextFrame) for f in up)


@pytest.mark.asyncio
async def test_pending_is_asked_again_and_answers_once(ask, server):
    for response in (PENDING, PENDING, ANSWER):
        server.responses.put_nowait(response)

    await ask.llm.run_function_calls([call(ask.engine, "ask")])
    await _until(lambda: _results(ask))
    await ask.engine.finish_tool_calls()

    assert [r.result for r in _results(ask)] == [{"answer": "Friday works"}]
    keys = [r.headers["Idempotency-Key"] for r in server.requests]
    assert keys == ["123:booking-1"] * 3
    assert len({r.content for r in server.requests}) == 1
    assert await _aggregate(ask) == 1


@pytest.mark.asyncio
async def test_answer_after_the_conversation_moved_on_reaches_the_model(ask, server):
    for response in (PENDING, ANSWER):
        server.responses.put_nowait(response)

    await ask.llm.run_function_calls([call(ask.engine, "ask")])
    await _until(lambda: _results(ask))
    moved_on = LLMMessagesAppendFrame([{"role": "user", "content": "And parking?"}])

    assert await _aggregate(ask, [moved_on, SleepFrame(0.02)]) == 1
    last = ask.engine.context.messages[-1]
    assert last["role"] == "developer" and "Friday works" in last["content"]


@pytest.mark.asyncio
async def test_pending_then_server_error_is_reported(ask, server):
    server.responses.put_nowait(PENDING)
    server.responses.put_nowait(httpx.Response(500, json={}))

    await ask.llm.run_function_calls([call(ask.engine, "ask")])
    await _until(lambda: _results(ask))

    assert _results(ask)[0].result["status"] == "unknown"
    assert len(server.requests) == 2


@pytest.mark.asyncio
async def test_202_without_the_header_is_an_answer(ask, server):
    server.responses.put_nowait(httpx.Response(202, json={"job": 7}))

    await ask.llm.run_function_calls([call(ask.engine, "ask")])
    await _until(lambda: _results(ask))

    assert _results(ask)[0].result == {
        "status": "success",
        "status_code": 202,
        "data": {"job": 7},
    }
    assert len(server.requests) == 1


@pytest.mark.asyncio
async def test_held_requests_do_not_delay_another_tool():
    """More requests held open than a client's usual limit of 100 connections."""
    held = []
    release = asyncio.Event()

    async def serve(reader, writer):
        request = await reader.readuntil(b"\r\n\r\n")
        if request.startswith(b"POST /hold"):
            held.append(writer)
            await release.wait()
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n"
                     b"Connection: close\r\n\r\n{}")
        writer.close()

    listener = await asyncio.start_server(serve, "127.0.0.1", 0, backlog=256)
    port = listener.sockets[0].getsockname()[1]

    def tool(path):
        made = _tool()
        made.definition["config"]["url"] = f"http://127.0.0.1:{port}/{path}"
        return made

    waiting = [
        asyncio.create_task(custom_tool.execute_http_tool(tool("hold"), {}))
        for _ in range(120)
    ]
    try:
        async with asyncio.timeout(20):
            while len(held) < 120:
                await asyncio.sleep(0.01)
        async with asyncio.timeout(5):
            result = await custom_tool.execute_http_tool(tool("quick"), {})
        assert result == {}
    finally:
        release.set()
        await asyncio.gather(*waiting, return_exceptions=True)
        await custom_tool.close_custom_tool_http_client()
        listener.close()


@pytest.mark.asyncio
async def test_the_tool_test_screen_does_not_ask_again(server):
    server.responses.put_nowait(PENDING)

    result = await custom_tool.execute_http_tool(_tool(), {})

    assert result["status_code"] == 202
    assert len(server.requests) == 1


def _waiting(words):
    return httpx.Response(202, headers={"X-Tool-Pending": "1"}, json=words)


def _said(ask):
    messages = ask.engine.context.messages
    return [m["content"] for m in messages if m["role"] == "developer"]


@pytest.mark.asyncio
async def test_every_pending_answer_with_words_reaches_the_model(ask, server):
    sent = _waiting({"message": "Sent to the company."})
    read = _waiting({"message": "Read by the company."})
    for response in (sent, PENDING, httpx.Response(202, headers=PENDING.headers), read):
        server.responses.put_nowait(response)
    server.responses.put_nowait(PENDING)
    server.responses.put_nowait(ANSWER)

    await ask.llm.run_function_calls([call(ask.engine, "ask")])
    await _until(lambda: len(_results(ask)) == 3)

    assert [r.result for r in _results(ask)] == [
        {"message": "Sent to the company."},
        {"message": "Read by the company."},
        {"answer": "Friday works"},
    ]
    assert [r.properties and r.properties.is_final for r in _results(ask)] == [
        False,
        False,
        None,
    ]
    # Each is a turn of its own, the answer after them.
    assert await _aggregate(ask, [SleepFrame(0.02)]) == 3
    first, second, last = _said(ask)
    assert "Sent to the company." in first
    assert "Read by the company." in second
    assert "Friday works" in last


@pytest.mark.asyncio
async def test_words_that_arrive_while_the_caller_speaks_wait_for_them(ask, server):
    for words in ("Sent.", "Read."):
        server.responses.put_nowait(_waiting({"message": words}))

    await ask.llm.run_function_calls([call(ask.engine, "ask")])
    await _until(lambda: len(_results(ask)) == 2)
    started = [f for f in ask.frames if not isinstance(f, FunctionCallResultFrame)]
    first, second = _results(ask)
    ask.frames[:] = [*started, UserStartedSpeakingFrame(), first, second]

    assert await _aggregate(ask) == 0
    assert ["Sent." in _said(ask)[0], "Read." in _said(ask)[1]] == [True, True]
    await ask.engine.active_agent.cancel_tools()


async def _end_edge(ask):
    """The workflow's own edge to its end node, with the node change stubbed."""
    engine = ask.engine
    agent = engine.active_agent
    agent.current_node = agent.workflow.nodes["start"]
    engine.set_node = AsyncMock(return_value=True)
    engine._perform_variable_extraction_if_needed = AsyncMock()
    engine.end_call_with_reason = AsyncMock()
    await engine._register_transition_function_with_llm(
        "end_call", "end", source_node=agent.current_node
    )


def _ends(ask):
    return [f for f in _results(ask) if f.function_name == "end_call"]


@pytest.mark.asyncio
async def test_a_call_that_ends_says_nothing_of_an_open_request(ask, server):
    await _end_edge(ask)
    server.responses.put_nowait(_waiting({"message": "Sent."}))

    await ask.llm.run_function_calls(
        [call(ask.engine, "ask", "ask-1"), call(ask.engine, "end_call", "end-1")]
    )
    await _until(lambda: _ends(ask) and len(_results(ask)) == 2)
    for response in (_waiting({"message": "Read."}), ANSWER):
        server.responses.put_nowait(response)
    await _until(lambda: server.responses.empty())

    assert await _aggregate(ask) == 0
    await ask.engine.active_agent.cancel_tools()


@pytest.mark.asyncio
@pytest.mark.parametrize("refusal", ["failed_sibling", "invalid_arguments"])
async def test_a_refused_end_lets_an_open_request_be_heard(ask, server, refusal):
    await _end_edge(ask)
    save = asyncio.Event()

    async def save_booking(params):
        await save.wait()
        await params.result_callback({"status": "error"})

    ask.llm.register_function(
        "save_booking", ask.engine.active_agent.bind_tool(ask.engine, save_booking)
    )
    batch = [call(ask.engine, "ask", "ask-1"), call(ask.engine, "end_call", "end-1")]
    if refusal == "failed_sibling":
        batch.insert(1, call(ask.engine, "save_booking", "save-1"))
    else:
        ask.engine.context.set_tools(
            ToolsSchema(
                [FunctionSchema("end_call", "", {"why": {"type": "string"}}, ["why"])]
            )
        )
    sent = _waiting({"message": "Sent."})

    await ask.llm.run_function_calls(batch)
    if refusal == "failed_sibling":
        # A save holds the refusal up: these words arrive before it.
        server.responses.put_nowait(sent)
        await _until(lambda: _results(ask))
        save.set()
        await _until(lambda: _ends(ask))
    else:
        await _until(lambda: _ends(ask))
        server.responses.put_nowait(sent)
        await _until(lambda: len(_results(ask)) == 2)
    server.responses.put_nowait(_waiting({"message": "Read."}))
    server.responses.put_nowait(ANSWER)
    await _until(lambda: any("answer" in f.result for f in _results(ask)))

    # The refusal, the words after it and the answer. Words that arrived before
    # the refusal are in its turn; those after it are a turn of their own.
    turns = 3 if refusal == "failed_sibling" else 4
    assert await _aggregate(ask, [SleepFrame(0.02)]) == turns
    assert all(
        any(said in content for content in _said(ask))
        for said in ("Sent.", "Read.", "Friday works")
    )
    ask.engine.end_call_with_reason.assert_not_awaited()


def _hang_up(engine):
    engine.perform_final_variable_extraction = AsyncMock()
    engine.retire_agents = AsyncMock()
    engine.call_worker = SimpleNamespace(queue_frame=AsyncMock())
    return engine.end_call_with_reason("user_hangup", abort_immediately=True)


def _leave_agent(engine):
    return engine.active_agent.cancel_tools()


@pytest.mark.asyncio
@pytest.mark.parametrize("end", [_hang_up, _leave_agent])
@pytest.mark.parametrize("background", [True, False])
async def test_a_pending_request_is_closed_without_speech(ask, server, end, background):
    if not background:
        manager = CustomToolManager(ask.engine)
        manager.get_organization_id = AsyncMock(return_value=1)
        ask.llm.register_function(
            "ask",
            ask.engine.active_agent.bind_tool(
                ask.engine, manager._create_http_tool_handler(_tool(), "ask")
            ),
        )
    server.responses.put_nowait(_waiting({"message": "Sent to the company."}))

    await ask.llm.run_function_calls([call(ask.engine, "ask")])
    await _until(lambda: len(server.requests) == 2)
    async with asyncio.timeout(2):
        await end(ask.engine)
        await ask.engine.finish_tool_calls()

    assert server.closed.is_set()
    assert all(
        r.properties.run_llm is False for r in _results(ask) if r.properties.is_final
    )
    assert all("answer" not in r.result for r in _results(ask))


@pytest.mark.asyncio
async def test_first_pending_answer_after_the_end_is_not_asked_again(ask, server):
    await ask.llm.run_function_calls([call(ask.engine, "ask")])
    await _until(lambda: server.requests)
    ask.engine._call_disposed = True
    server.responses.put_nowait(PENDING)

    async with asyncio.timeout(2):
        await ask.engine.finish_tool_calls()

    assert len(server.requests) == 1


@pytest.mark.asyncio
async def test_an_open_question_does_not_hold_back_another_tools_answer(ask, server):
    async def look_up(params):
        await params.result_callback({"price": 40})

    ask.llm.register_function(
        "look_up", ask.engine.active_agent.bind_tool(ask.engine, look_up)
    )
    server.responses.put_nowait(PENDING)

    await ask.llm.run_function_calls(
        [call(ask.engine, "ask", "ask-1"), call(ask.engine, "look_up", "look-1")]
    )
    await _until(lambda: _results(ask) and len(server.requests) == 2)

    assert await _aggregate(ask) == 1
    await ask.engine.active_agent.cancel_tools()


@pytest.mark.asyncio
async def test_the_next_agent_is_told_of_a_request_left_unanswered(ask, server):
    for words in ("Sent.", "Read."):
        server.responses.put_nowait(_waiting({"message": words}))
    await ask.llm.run_function_calls([call(ask.engine, "ask")])
    await _until(lambda: len(server.requests) == 3)
    engine = ask.engine

    await engine.active_agent.cancel_tools()
    assert [r.result.get("message") for r in _results(ask)][:2] == ["Sent.", "Read."]
    snapshot = build_handoff_snapshot(engine.context, source_agent_name="Reception")
    engine.install_agent = Mock()
    destination = SimpleNamespace(
        visit_id="billing",
        tools=engine.context.tools,
        current_node=SimpleNamespace(name="Billing"),
    )
    engine.commit_agent(destination, snapshot)

    [handoff] = engine.context.messages
    assert "this call no longer waits for one: ask {" in handoff["content"]


def _watch_call(ask):
    """A live call: its monitor sees the tool frames, on short time limits."""
    monitor = ask.engine.call_monitor
    ask.engine._bind_call_monitor(ask.engine.active_agent)
    monitor._conversation_enabled = lambda: True
    monitor._sources[ask.llm] = lambda: True
    monitor.user_aggregator = SimpleNamespace(
        user_turn_controller=SimpleNamespace(has_active_user_turn=False)
    )
    monitor.response_timeout = monitor.tool_timeout = 0.05
    monitor.user_idle_timeout = 0.05
    monitor._on_response_timeout = Mock()
    monitor._on_user_idle = AsyncMock()
    monitor.activate()
    record = ask.llm.broadcast_frame

    async def broadcast(frame_cls, **kwargs):
        await record(frame_cls, **kwargs)
        monitor._watch_tool(ask.llm, ask.frames[-1])

    ask.llm.broadcast_frame = broadcast
    return monitor


def _talk(monitor, llm, speech_id):
    """The caller says something and the agent's reply is heard to the end."""
    monitor._user_started()
    monitor._user_stopped()
    monitor.on_response_started(llm, speech_id)
    monitor.on_playback_expected(speech_id)
    monitor.on_output(speech_id)
    monitor.on_playback_finished(speech_id)
    monitor.on_speech_finished(speech_id, PlaybackOutcome.PLAYED)


def _lines(event, **extra):
    return TypeAdapter(ToolMessages).validate_python(
        [{"event": event, "type": "text", "text": "One moment.", **extra}]
    )


def _register_slow(ask, background, messages=None, timeout=30):
    """A tool that answers when told to, run in the background or not."""
    answer = asyncio.Event()

    async def slow(params):
        await answer.wait()
        await params.result_callback({"answer": "Friday works"})

    ask.llm.register_function(
        "slow",
        ask.engine.active_agent.bind_tool(
            ask.engine,
            slow,
            timeout_secs=timeout,
            cancel_on_finish=background,
            messages=messages,
        ),
        cancel_on_interruption=not background,
        timeout_secs=timeout,
    )
    return answer


@pytest.mark.asyncio
@pytest.mark.parametrize("background", [True, False])
async def test_only_a_foreground_tool_counts_towards_the_tool_budget(ask, background):
    monitor = _watch_call(ask)
    monitor.tool_timeout = 0.1
    monitor.response_timeout = 5
    answer = _register_slow(ask, background)

    await ask.llm.run_function_calls([call(ask.engine, "slow")])
    await _until(lambda: len(ask.frames) >= 2)
    if background:
        _talk(monitor, ask.llm, "reply-1")
        _talk(monitor, ask.llm, "reply-2")
    await asyncio.sleep(0.3)

    assert monitor._on_response_timeout.called is not background
    answer.set()


@pytest.mark.asyncio
async def test_a_silent_caller_is_left_alone_while_a_background_tool_is_open(ask):
    monitor = _watch_call(ask)
    answer = _register_slow(ask, True)

    await ask.llm.run_function_calls([call(ask.engine, "slow")])
    await _until(lambda: len(ask.frames) >= 2)
    _talk(monitor, ask.llm, "one moment")
    await asyncio.sleep(0.2)

    monitor._on_user_idle.assert_not_awaited()
    monitor._on_response_timeout.assert_not_called()

    answer.set()
    await _until(lambda: _results(ask))
    monitor.on_response_started(ask.llm, "the answer")
    monitor.on_playback_expected("the answer")
    monitor.on_output("the answer")
    monitor.on_playback_finished("the answer")
    monitor.on_speech_finished("the answer", PlaybackOutcome.PLAYED)
    await _until(lambda: monitor._on_user_idle.await_count)


@pytest.mark.asyncio
async def test_the_reply_to_a_background_answer_is_owed(ask):
    monitor = _watch_call(ask)
    answer = _register_slow(ask, True)

    await ask.llm.run_function_calls([call(ask.engine, "slow")])
    await _until(lambda: len(ask.frames) >= 2)
    _talk(monitor, ask.llm, "one moment")
    await asyncio.sleep(0.2)
    monitor._on_response_timeout.assert_not_called()
    answer.set()

    await _until(lambda: monitor._on_response_timeout.called)


@pytest.mark.asyncio
async def test_the_reply_to_a_background_tool_out_of_time_is_owed(ask):
    monitor = _watch_call(ask)
    answer = _register_slow(ask, True)

    await ask.llm.run_function_calls([call(ask.engine, "slow")])
    await _until(lambda: len(ask.frames) >= 2)
    _talk(monitor, ask.llm, "one moment")

    # The model service ends a call that ran out of time and runs the model.
    await ask.llm._cancel_function_call_tasks(
        lambda item: True, reason="timeout", run_llm=True
    )

    await _until(lambda: monitor._on_response_timeout.called)
    answer.set()


@pytest.mark.asyncio
async def test_an_open_background_tool_leaves_later_tools_their_waiting_lines(ask):
    ask.engine.queue_speech = AsyncMock()
    answer = _register_slow(ask, True, _lines("delayed", after_ms=60000))

    async def look_up(params):
        await params.result_callback({"price": 40})

    ask.llm.register_function(
        "look_up",
        ask.engine.active_agent.bind_tool(
            ask.engine,
            look_up,
            messages=_lines("start"),
        ),
    )

    await ask.llm.run_function_calls([call(ask.engine, "slow", "slow-1")])
    await ask.llm.run_function_calls([call(ask.engine, "look_up", "look-1")])

    await _until(lambda: ask.engine.queue_speech.await_count == 1)
    answer.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("closing", [False, True])
async def test_the_record_says_whether_a_reply_followed_the_answer(ask, server, closing):
    server.responses.put_nowait(ANSWER)
    # The goodbye is being generated: the answer is still handed to the model.
    ask.engine._closing_pending = ask.engine._terminal_generation_pending = closing

    await ask.llm.run_function_calls([call(ask.engine, "ask")])
    await _until(lambda: _results(ask))
    await _aggregate(ask)
    [record] = ask.engine._gathered_context["tool_results"]
    assert record["reply_followed"] is False  # no generation has read it yet

    await ask.engine.create_generation_started_callback()()

    assert record["reply_followed"] is not closing
    await ask.engine.active_agent.cancel_tools()
