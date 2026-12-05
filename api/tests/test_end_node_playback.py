"""An end-node tool result must not close a still-producing voice session."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    SpeechBoundaryFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.utils.enums import EndTaskReason

from api.services.pipecat.agent_bridge import AgentBridgeProcessor
from api.services.pipecat.speech_playback import PlaybackOutcome
from api.services.workflow.pipecat_engine import PipecatEngine
from api.services.workflow.tool_execution import ToolExecution, ToolExecutionOwner
from api.services.workflow.text_chat_runner import (
    _ResponseWindowState,
    _TextChatCaptureProcessor,
)


@pytest.fixture
def engine(three_node_workflow_no_variable_extraction):
    workflow = three_node_workflow_no_variable_extraction
    workflow.nodes["end"].prompt = None
    engine = PipecatEngine(
        task=SimpleNamespace(queue_frame=AsyncMock()),
        workflow=workflow,
        call_context_vars={},
    )
    engine.active_agent.current_node = workflow.nodes["agent"]
    engine.set_node = AsyncMock()
    engine._perform_variable_extraction_if_needed = AsyncMock()
    engine.perform_final_variable_extraction = AsyncMock()
    engine._closing_message = "Thank you for your time. Goodbye."
    engine.queued_closings = []

    async def queue_closing(text, **kwargs):
        speech = engine.speech_playback.create(
            timeout=kwargs.get("timeout", 35), mute_user=kwargs.get("mute_user", False)
        )
        speech.text = text
        engine.queued_closings.append(speech)
        return speech

    engine.queue_speech = AsyncMock(side_effect=queue_closing)
    return engine


async def transition_to_end(engine):
    transition = await engine._create_transition_func("move_to_end_call", "end")
    result = AsyncMock()
    await transition(SimpleNamespace(
        function_name="move_to_end_call",
        tool_call_id="end-call",
        arguments={},
        context=LLMContext(),
        result_callback=result,
    ))
    assert result.await_args.args == ({"status": "done"},)
    return result.await_args.kwargs["properties"].on_context_updated


@pytest.mark.asyncio
async def test_transition_from_inactive_node_is_rejected(engine):
    transition = await engine._create_transition_func(
        "stale_transition",
        "end",
        source_node=engine.active_agent.workflow.nodes["start"],
    )
    result = AsyncMock()

    await transition(SimpleNamespace(
        function_name="stale_transition",
        tool_call_id="stale-transition",
        arguments={},
        context=LLMContext(),
        result_callback=result,
    ))

    engine._perform_variable_extraction_if_needed.assert_not_awaited()
    engine.set_node.assert_not_awaited()
    assert result.await_args.args == (
        {"status": "error", "error": "Transition is no longer available"},
    )
    assert result.await_args.kwargs["properties"].run_llm is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("transcript", "expected_run_llm"),
    [("", None), (None, None), ("How can I help?", False)],
)
async def test_recorded_transition_wait_requires_context_text(
    engine, transcript, expected_run_llm
):
    engine.active_agent.workflow.nodes["agent"].respond_immediately = False
    engine._fetch_recording_audio = object()
    engine.queue_speech = AsyncMock(
        return_value=SimpleNamespace(outcome=PlaybackOutcome.PLAYED, text=transcript)
    )
    transition = await engine._create_transition_func(
        "move_to_agent",
        "agent",
        transition_speech_type="audio",
        transition_speech_recording_id="1",
        source_node=engine.active_agent.workflow.nodes["agent"],
    )
    result = AsyncMock()

    await transition(SimpleNamespace(
        function_name="move_to_agent",
        tool_call_id="move-to-agent",
        arguments={},
        context=LLMContext(),
        result_callback=result,
    ))

    assert result.await_args.kwargs["properties"].run_llm is expected_run_llm


@pytest.mark.asyncio
@pytest.mark.parametrize("is_realtime", [True, False])
@pytest.mark.parametrize("playback", ["delayed", "already_started", "already_finished"])
async def test_end_node_waits_for_goodbye_playback(engine, is_realtime, playback):
    engine._is_realtime = is_realtime
    # Old playback must not count as the end node's goodbye.
    await engine.should_mute_user(BotStartedSpeakingFrame())
    await engine.should_mute_user(BotStoppedSpeakingFrame())
    finish = await transition_to_end(engine)
    assert engine._mute_pipeline
    finishing = asyncio.create_task(finish())
    try:
        async with asyncio.timeout(1):
            while not engine.queued_closings:
                await asyncio.sleep(0)
        closing = engine.queued_closings[0]
        assert closing.text == "Thank you for your time. Goodbye."
        if playback == "already_finished":
            closing.finish(PlaybackOutcome.PLAYED)
        elif playback == "already_started":
            closing.started = True
        await asyncio.sleep(0)
        engine.call_worker.queue_frame.assert_not_awaited()
        engine.perform_final_variable_extraction.assert_not_awaited()
        if not closing.done:
            closing.finish(PlaybackOutcome.PLAYED)

        await asyncio.wait_for(finishing, timeout=1)
        engine.perform_final_variable_extraction.assert_awaited_once()
        terminal = engine.call_worker.queue_frame.await_args.args[0]
        assert isinstance(terminal, EndFrame)
        assert terminal.reason == EndTaskReason.END_CALL.value
        assert not engine._bot_is_speaking
    finally:
        if not finishing.done():
            finishing.cancel()
            await asyncio.gather(finishing, return_exceptions=True)


@pytest.mark.asyncio
async def test_caller_hangup_can_cancel_while_goodbye_is_pending(engine):
    finish = await transition_to_end(engine)
    finishing = asyncio.create_task(finish())
    try:
        async with asyncio.timeout(1):
            while not engine.queued_closings:
                await asyncio.sleep(0)
        await engine.end_call_with_reason(
            EndTaskReason.USER_HANGUP.value, abort_immediately=True
        )
        terminal = engine.call_worker.queue_frame.await_args.args[0]
        assert isinstance(terminal, CancelFrame)
        assert terminal.reason == EndTaskReason.USER_HANGUP.value
    finally:
        finishing.cancel()
        await asyncio.gather(finishing, return_exceptions=True)


@pytest.mark.asyncio
async def test_agent_bridge_drops_generation_frame_when_closing_is_pending(engine):
    context = LLMContext(messages=[{"role": "tool", "content": "saved"}])
    bus = SimpleNamespace(send=AsyncMock())
    bridge = AgentBridgeProcessor(
        bus=bus,
        worker_name="closing-call",
        selected_visit=lambda: engine.active_agent.visit_id,
        allow_inference=lambda: engine.agent_can_generate(engine.active_agent),
    )
    engine._closing_pending = True

    await bridge.process_frame(LLMContextFrame(context), FrameDirection.DOWNSTREAM)

    assert context.messages[-1]["content"] == "saved"
    bus.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_late_tool_result_updates_context_without_generation(engine):
    runtime = engine.active_agent
    engine._closing_pending = True
    result_callback = AsyncMock()
    execution = ToolExecution(
        task=asyncio.create_task(asyncio.sleep(0)),
        result={"saved": True},
        delivered=False,
    )
    owner = ToolExecutionOwner(engine, runtime)
    owner._executions["late-tool"] = execution
    runtime._tool_execution_owner = owner
    tool = runtime.bind_tool(engine, AsyncMock())

    await tool(
        SimpleNamespace(
            function_name="save_booking",
            tool_call_id="late-tool",
            arguments={},
            context=LLMContext(),
            result_callback=result_callback,
        )
    )

    result_callback.assert_awaited_once_with(
        {"saved": True}, properties=execution.properties
    )
    assert execution.properties.run_llm is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_status", "abort_immediately", "terminal_type"),
    [
        (
            EndTaskReason.USER_IDLE_MAX_DURATION_EXCEEDED.value,
            False,
            EndFrame,
        ),
        (EndTaskReason.CALL_DURATION_EXCEEDED.value, True, CancelFrame),
    ],
)
async def test_deadline_closing_speaks_fixed_line_before_hangup(
    engine, call_status, abort_immediately, terminal_type
):
    engine._closing_message = "We are closing now. Goodbye."
    closing_started = asyncio.Event()
    allow_playback_to_finish = asyncio.Event()

    async def queue_closing(text, **kwargs):
        speech = engine.speech_playback.create(
            timeout=kwargs["timeout"], mute_user=kwargs["mute_user"]
        )
        speech.text = text
        engine.queued_closings.append(speech)
        closing_started.set()

        async def wait():
            await allow_playback_to_finish.wait()
            speech.finish(PlaybackOutcome.PLAYED)
            return True

        speech.wait = wait
        return speech

    engine.queue_speech = AsyncMock(side_effect=queue_closing)
    ending = asyncio.create_task(
        engine.end_call_with_reason(call_status, abort_immediately=abort_immediately)
    )
    try:
        await asyncio.wait_for(closing_started.wait(), 1)
        assert engine.queued_closings[0].text == "We are closing now. Goodbye."
        assert not engine.is_call_disposed()
        engine.call_worker.queue_frame.assert_not_awaited()

        allow_playback_to_finish.set()
        await asyncio.wait_for(ending, 1)
        terminal = engine.call_worker.queue_frame.await_args.args[0]
        assert isinstance(terminal, terminal_type)
        assert terminal.reason == call_status
    finally:
        allow_playback_to_finish.set()
        if not ending.done():
            ending.cancel()
            await asyncio.gather(ending, return_exceptions=True)


@pytest.mark.asyncio
async def test_caller_hangup_interrupts_pending_idle_closing(engine):
    ending = asyncio.create_task(
        engine.end_call_with_reason(EndTaskReason.USER_IDLE_MAX_DURATION_EXCEEDED.value)
    )
    try:
        async with asyncio.timeout(1):
            while not engine.queued_closings:
                await asyncio.sleep(0)
        await engine.end_call_with_reason(
            EndTaskReason.USER_HANGUP.value, abort_immediately=True
        )
        await asyncio.wait_for(ending, 1)
        terminal = engine.call_worker.queue_frame.await_args.args[0]
        assert isinstance(terminal, CancelFrame)
        assert terminal.reason == EndTaskReason.USER_HANGUP.value
    finally:
        if not ending.done():
            ending.cancel()
            await asyncio.gather(ending, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("starts", [False, True])
async def test_end_node_wait_is_bounded_when_audio_stalls(engine, starts):
    finish = await transition_to_end(engine)
    finishing = asyncio.create_task(finish())
    try:
        async with asyncio.timeout(1):
            while not engine.queued_closings:
                await asyncio.sleep(0)
        speech = engine.queued_closings[0]
        if starts:
            engine.speech_playback.after_output(None, LLMFullResponseStartFrame())
            engine.speech_playback.note_output()
        speech.finish(PlaybackOutcome.TIMED_OUT)
        await asyncio.wait_for(finishing, timeout=1)
    finally:
        if not finishing.done():
            finishing.cancel()
            await asyncio.gather(finishing, return_exceptions=True)
    assert isinstance(engine.call_worker.queue_frame.await_args.args[0], EndFrame)


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["static", "llm", "recording"])
async def test_text_delivery_completes_the_shared_playback_wait(engine, source):
    context = LLMContext()
    window = _ResponseWindowState()
    capture = _TextChatCaptureProcessor(window, context, engine)
    capture.push_frame = AsyncMock()
    speech = (
        engine.speech_playback.expect_response()
        if source == "llm"
        else engine.speech_playback.create()
    )
    waiting = asyncio.create_task(speech.wait())
    if source != "llm":
        await capture.process_frame(
            SpeechBoundaryFrame(speech.id, True), FrameDirection.DOWNSTREAM
        )
    try:
        if source == "static":
            await capture.process_frame(
                TTSSpeakFrame("Goodbye!"), FrameDirection.DOWNSTREAM
            )
            assert window.outputs == ["Goodbye!"]
            await capture.process_frame(
                SpeechBoundaryFrame(speech.id, False), FrameDirection.DOWNSTREAM
            )
        else:
            start = (
                LLMFullResponseStartFrame() if source == "llm" else TTSStartedFrame()
            )
            stop = LLMFullResponseEndFrame() if source == "llm" else TTSStoppedFrame()
            await capture.process_frame(start, FrameDirection.DOWNSTREAM)
            await capture.process_frame(
                LLMTextFrame("Goodbye!"), FrameDirection.DOWNSTREAM
            )
            await asyncio.sleep(0)
            assert not waiting.done()
            await capture.process_frame(stop, FrameDirection.DOWNSTREAM)
            if source != "llm":
                await capture.process_frame(
                    SpeechBoundaryFrame(speech.id, False), FrameDirection.DOWNSTREAM
                )
        assert await asyncio.wait_for(waiting, timeout=1)
    finally:
        if not waiting.done():
            waiting.cancel()
            await asyncio.gather(waiting, return_exceptions=True)


async def respond(engine, text, *, play=False):
    """Emit one LLM response from the active agent's LLM; optionally play it out."""
    llm = engine.active_agent.llm
    playback = engine.speech_playback
    start = LLMFullResponseStartFrame()
    await llm._call_event_handler("on_before_push_frame", start)
    if text is not None:
        await llm._call_event_handler("on_before_push_frame", LLMTextFrame(text))
    speech_id = start.metadata["dograh_speech_id"]
    if play:
        playback.after_output(None, SpeechBoundaryFrame(speech_id, True))
        playback.note_output()
        playback.after_output(None, SpeechBoundaryFrame(speech_id, False))
    return speech_id


async def call_end_transition(engine):
    transition = await engine._create_transition_func("move_to_end_call", "end")
    result = AsyncMock()
    await transition(SimpleNamespace(
        function_name="move_to_end_call",
        tool_call_id="end-call",
        arguments={},
        context=LLMContext(),
        result_callback=result,
    ))
    properties = result.await_args.kwargs["properties"]
    return properties.run_llm, asyncio.create_task(properties.on_context_updated())


@pytest.fixture
def llm_engine(engine):
    llm = FrameProcessor()
    engine.active_agent.llm = llm
    engine.speech_playback.observe_responses(llm)
    return engine


@pytest.mark.asyncio
@pytest.mark.parametrize("playback", ["still_playing", "already_played"])
async def test_speech_in_the_transition_response_is_the_closing(llm_engine, playback):
    engine = llm_engine
    speech_id = await respond(
        engine, "You're welcome. Goodbye.", play=playback == "already_played"
    )

    run_llm, finishing = await call_end_transition(engine)
    try:
        # The end node must not generate a second goodbye after this one.
        assert run_llm is False
        assert not engine.queued_closings
        if playback == "still_playing":
            await asyncio.sleep(0)
            # Hanging up now would cut the goodbye that is still being played.
            engine.call_worker.queue_frame.assert_not_awaited()
            engine.speech_playback.after_output(
                None, SpeechBoundaryFrame(speech_id, True)
            )
            engine.speech_playback.note_output()
            engine.speech_playback.after_output(
                None, SpeechBoundaryFrame(speech_id, False)
            )
        await asyncio.wait_for(finishing, timeout=1)
        engine.perform_final_variable_extraction.assert_awaited_once()
        terminal = engine.call_worker.queue_frame.await_args.args[0]
        assert isinstance(terminal, EndFrame)
        assert terminal.reason == EndTaskReason.END_CALL.value
        assert not engine.speech_playback.pending
    finally:
        if not finishing.done():
            finishing.cancel()
            await asyncio.gather(finishing, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome", [PlaybackOutcome.FAILED, PlaybackOutcome.INTERRUPTED]
)
async def test_unsuccessful_transition_response_is_not_replaced_by_a_second_goodbye(
    llm_engine, outcome
):
    engine = llm_engine
    engine.active_agent.run_llm = AsyncMock()
    speech_id = await respond(engine, "You're welcome. Goodbye.")
    engine.speech_playback.pending[speech_id].finish(outcome)

    run_llm, finishing = await call_end_transition(engine)
    try:
        assert run_llm is False
        assert engine.active_agent.run_llm.await_count == 0
        await asyncio.wait_for(finishing, timeout=1)
        assert not engine.queued_closings
        assert isinstance(engine.call_worker.queue_frame.await_args.args[0], EndFrame)
    finally:
        if not finishing.done():
            finishing.cancel()
            await asyncio.gather(finishing, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("earlier", ["none", "earlier_turn_spoke", "cut_off"])
async def test_end_node_still_closes_when_its_response_was_not_spoken(
    llm_engine, earlier
):
    engine = llm_engine
    engine.active_agent.run_llm = AsyncMock()
    if earlier == "earlier_turn_spoke":
        await respond(engine, "Anything else?", play=True)
    if earlier == "cut_off":
        # The caller interrupted the goodbye before the transition ran.
        await respond(engine, "Goodbye now.")
        engine.speech_playback.cancel_all(PlaybackOutcome.INTERRUPTED)
        await respond(engine, " ... ")
    else:
        await respond(engine, " ... ")  # this turn only called the transition

    run_llm, finishing = await call_end_transition(engine)
    try:
        assert run_llm is False
        async with asyncio.timeout(1):
            while not engine.queued_closings:
                await asyncio.sleep(0)
        assert len(engine.queued_closings) == 1
        assert engine.queued_closings[0].text == "Thank you for your time. Goodbye."
        assert not engine.active_agent.run_llm.await_count
        await asyncio.sleep(0)
        assert not finishing.done()
        engine.queued_closings[0].finish(PlaybackOutcome.PLAYED)
        await asyncio.wait_for(finishing, timeout=1)
        assert isinstance(engine.call_worker.queue_frame.await_args.args[0], EndFrame)
    finally:
        if not finishing.done():
            finishing.cancel()
            await asyncio.gather(finishing, return_exceptions=True)


@pytest.mark.asyncio
async def test_prompted_end_node_generates_one_goodbye_when_transition_is_silent(
    llm_engine,
):
    engine = llm_engine
    engine.active_agent.workflow.nodes["end"].prompt = "Say goodbye."

    async def generate(_context):
        await respond(engine, "End-node goodbye.", play=True)

    engine.active_agent.run_llm = AsyncMock(side_effect=generate)
    await respond(engine, " ... ")

    run_llm, finishing = await call_end_transition(engine)
    try:
        assert run_llm is False
        await asyncio.wait_for(finishing, 1)
        engine.active_agent.run_llm.assert_awaited_once_with(engine.context)
        assert not engine.queued_closings
    finally:
        if not finishing.done():
            finishing.cancel()
            await asyncio.gather(finishing, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("generation", ["no_audio", "failed"])
async def test_prompted_end_node_uses_configured_closing_if_generation_fails(
    llm_engine, monkeypatch, generation
):
    engine = llm_engine
    engine.active_agent.workflow.nodes["end"].prompt = "Say goodbye."
    engine._closing_message = "Configured closing."
    monkeypatch.setattr(
        "api.services.workflow.pipecat_engine.CLOSING_PLAYBACK_TIMEOUT_SECONDS",
        0.01,
    )
    engine.active_agent.run_llm = AsyncMock(
        side_effect=RuntimeError("generation failed")
        if generation == "failed"
        else None
    )
    await respond(engine, " ... ")

    run_llm, finishing = await call_end_transition(engine)
    try:
        assert run_llm is False
        async with asyncio.timeout(1):
            while not engine.queued_closings:
                await asyncio.sleep(0)
        assert len(engine.queued_closings) == 1
        assert engine.queued_closings[0].text == "Configured closing."
        engine.active_agent.run_llm.assert_awaited_once_with(engine.context)
        engine.queued_closings[0].finish(PlaybackOutcome.PLAYED)
        await asyncio.wait_for(finishing, 1)
    finally:
        if not finishing.done():
            finishing.cancel()
            await asyncio.gather(finishing, return_exceptions=True)


@pytest.mark.asyncio
async def test_configured_closing_renders_call_variables(engine):
    engine._closing_message = "Goodbye, {{ contact_name }}."
    engine._call_context_vars = {"contact_name": "Ari"}
    ending = asyncio.create_task(
        engine.end_call_with_reason(EndTaskReason.USER_IDLE_MAX_DURATION_EXCEEDED.value)
    )
    try:
        async with asyncio.timeout(1):
            while not engine.queued_closings:
                await asyncio.sleep(0)
        assert engine.queued_closings[0].text == "Goodbye, Ari."
        engine.queued_closings[0].finish(PlaybackOutcome.PLAYED)
        await asyncio.wait_for(ending, 1)
    finally:
        if not ending.done():
            ending.cancel()
            await asyncio.gather(ending, return_exceptions=True)


@pytest.mark.asyncio
async def test_missing_configured_closing_keeps_idle_timeout_silent(engine):
    engine._closing_message = None

    await engine.end_call_with_reason(
        EndTaskReason.USER_IDLE_MAX_DURATION_EXCEEDED.value
    )

    assert not engine.queued_closings
