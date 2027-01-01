"""Integration test for the text-greeting flow through ``_run_pipeline``.

Drives the full pipeline produced by ``_run_pipeline`` against the test
database with a workflow whose start node has a text greeting configured.
The flow under test:

1. ``maybe_trigger_initial_response`` (in ``event_handlers.py``) sees a
   text greeting and queues ``TTSSpeakFrame(greeting)``.
2. ``MockTTSService`` synthesises audio for the greeting; the real
   ``MediaSender`` machinery in ``MockOutputTransport`` emits
   ``BotStartedSpeakingFrame`` and ``BotStoppedSpeakingFrame``.
3. The TTS service emits an ``LLMAssistantPushAggregationFrame``, so the
   greeting is appended to the assistant context by ``LLMAssistantAggregator``.
   Audio playback can still be draining at this point, so the test also waits
   for the greeting's playback handle to finish.
4. We then push a ``TranscriptionFrame`` into the pipeline. After the
   user-turn-stop timeout, ``LLMUserAggregator`` pushes a context frame
   to the LLM, ``MockLLMService`` returns an ``end_call`` tool call, and
   the engine's transition function moves to the end node and calls
   ``end_call_with_reason``.
5. ``on_pipeline_finished`` records the run as COMPLETED.

External boundaries are patched via ``patch_run_pipeline_externals``
from the shared helpers module. Preconfigured ``MockLLMService`` /
``MockTTSService`` instances are passed in so the end_call response is
deterministic and the synthesised audio length is short.
"""

import asyncio
from copy import deepcopy
from unittest.mock import AsyncMock, patch

import pytest
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADState
from pipecat.frames.frames import InputAudioRawFrame, TranscriptionFrame
from pipecat.tests.mock_transport import MockTransport
from pipecat.transports.base_transport import TransportParams
from pipecat.utils.time import time_now_iso8601

from api.enums import CallType, WorkflowRunMode, WorkflowRunState
from api.schemas.workflow_configurations import (
    DEFAULT_MAX_USER_IDLE_TIMEOUT_SECONDS,
)
from api.services.pipecat.audio_config import create_audio_config
from api.services.pipecat.processors.answer_supervisor import AnswerSupervisor
from api.services.pipecat.realtime_feedback_observer import RealtimeFeedbackObserver
from api.services.pipecat.run_pipeline import _run_pipeline
from api.services.pipecat.worker_runner import wait_for_pipeline_worker_started
from api.services.workflow.pipecat_engine import PipecatEngine
from api.tests.integrations._run_pipeline_helpers import (
    create_workflow_run_rows,
    patch_run_pipeline_externals,
)
from pipecat.tests import MockLLMService, MockTTSService

GREETING_TEXT = (
    "Thanks for calling Happy Feet, this is Sarah. How can I help you today?"
)
SCREENING_REPLY = "Alex calling about your appointment."

WORKFLOW_DEFINITION = {
    "nodes": [
        {
            "id": "start",
            "type": "startCall",
            "position": {"x": 0, "y": 0},
            "data": {
                "name": "Start",
                "prompt": "You are Sarah. Help the caller and end the call when they ask.",
                "is_start": True,
                "allow_interrupt": False,
                "add_global_prompt": False,
                "greeting": GREETING_TEXT,
                "greeting_type": "text",
            },
        },
        {
            "id": "end",
            "type": "endCall",
            "position": {"x": 0, "y": 200},
            "data": {
                "name": "End",
                "prompt": "End the call politely.",
                "is_end": True,
                "allow_interrupt": False,
                "add_global_prompt": False,
            },
        },
    ],
    "edges": [
        {
            "id": "start-end",
            "source": "start",
            "target": "end",
            "data": {"label": "End Call", "condition": "When the user wants to end."},
        }
    ],
}

# Hard cap on the entire test. Without this, a hung pipeline would keep the
# pytest worker alive indefinitely (the harness has no pytest-timeout plugin).
TEST_HARD_TIMEOUT_SECONDS = 25.0 + DEFAULT_MAX_USER_IDLE_TIMEOUT_SECONDS


@pytest.fixture
async def workflow_run_setup(db_session, async_session):
    """Create org/user/user_configuration/workflow/workflow_run rows. The
    workflow's start node is configured with a text greeting."""
    return await create_workflow_run_rows(
        db_session,
        async_session,
        workflow_definition=WORKFLOW_DEFINITION,
        name_prefix="Text Greeting Integration",
        provider_id_suffix="text-greeting",
    )


def _greeting_in_assistant_context(context) -> bool:
    """Return True if the greeting text has been appended to the assistant context."""
    for message in context.get_messages():
        if isinstance(message, dict) and message.get("role") == "assistant":
            content = message.get("content") or ""
            if GREETING_TEXT in content:
                return True
    return False


def _find_processor_by_class_name(pipeline_task, class_name: str):
    """Walk every processor reachable from the task's pipeline (including nested
    sub-pipelines) and return the first one whose class name matches."""
    visited: set[int] = set()
    stack = [pipeline_task._pipeline]
    while stack:
        processor = stack.pop()
        if id(processor) in visited:
            continue
        visited.add(id(processor))
        if processor.__class__.__name__ == class_name:
            return processor
        sub = getattr(processor, "_processors", None)
        if sub:
            stack.extend(sub)
    return None


async def _wait_for(predicate, *, timeout: float, interval: float = 0.05) -> bool:
    """Poll ``predicate`` (sync callable returning bool) until it returns True
    or the timeout elapses. Returns the final predicate value."""
    deadline = asyncio.get_event_loop().time() + timeout
    while asyncio.get_event_loop().time() < deadline:
        if predicate():
            return True
        await asyncio.sleep(interval)
    return predicate()


async def _run_test_body(
    workflow_run_setup, db_session, *, screening_reply: bool
) -> None:
    workflow_run, user, workflow = workflow_run_setup

    # Prepare the LLM with one step: the end_call function call.
    # Edge label "End Call" maps to function name "end_call".
    end_call_chunks = MockLLMService.create_function_call_chunks(
        function_name="end_call",
        arguments={},
        tool_call_id="call_end_1",
    )
    llm = MockLLMService(mock_steps=[end_call_chunks], chunk_delay=0.001)

    # Short audio greeting so the bot finishes speaking quickly in tests.
    tts = MockTTSService(mock_audio_duration_ms=50, frame_delay=0)

    transport = MockTransport(
        TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_out_end_silence_secs=0,
        )
    )

    captured_task: list = []
    captured_engine: list[PipecatEngine] = []

    def create_engine(*args, **kwargs):
        engine = PipecatEngine(*args, **kwargs)
        captured_engine.append(engine)
        return engine

    audio_config = create_audio_config(WorkflowRunMode.SMALLWEBRTC.value)
    pipeline_task = None

    try:
        with (
            patch_run_pipeline_externals(captured_task, llm=llm, tts=tts),
            patch(
                "api.services.pipecat.run_pipeline.RealtimeFeedbackObserver",
                RealtimeFeedbackObserver,
            ),
            patch(
                "api.services.pipecat.run_pipeline.get_ws_sender",
                return_value=AsyncMock(),
            ),
            patch(
                "api.services.pipecat.run_pipeline.PipecatEngine",
                side_effect=create_engine,
            ),
        ):
            run_coro = _run_pipeline(
                transport=transport,
                workflow_id=workflow.id,
                workflow_run_id=workflow_run.id,
                user_id=user.id,
                audio_config=audio_config,
                user_provider_id=user.provider_id,
            )
            run_task = asyncio.create_task(run_coro)

            for _ in range(60):
                if captured_task or run_task.done():
                    break
                await asyncio.sleep(0.05)
            if run_task.done() and not captured_task:
                run_task.result()
            assert captured_task, "create_pipeline_task was never invoked"
            pipeline_task = captured_task[0]

            await wait_for_pipeline_worker_started(
                pipeline_task, timeout=3.0, run_task=run_task
            )

            # Locate the assistant aggregator's LLM context (downstream of TTS).
            # The PipelineWorker wraps the user's pipeline inside another Pipeline,
            # so we walk the tree recursively.
            assistant_aggregator = _find_processor_by_class_name(
                pipeline_task, "LLMAssistantAggregator"
            )
            assert assistant_aggregator is not None, (
                "LLMAssistantAggregator not found in pipeline"
            )
            context = assistant_aggregator.context

            user_aggregator = _find_processor_by_class_name(
                pipeline_task, "LLMUserAggregator"
            )
            assert user_aggregator is not None, (
                "LLMUserAggregator not found in pipeline"
            )

            # Completed playback commits the greeting to context through the
            # real TTSSpeakFrame -> audio -> output-boundary path.
            appeared = await _wait_for(
                lambda: _greeting_in_assistant_context(context), timeout=5.0
            )
            assert appeared, (
                "Greeting was not appended to the assistant context. "
                f"Messages: {context.get_messages()}"
            )

            # Wait for actual greeting completion before simulating the next turn.
            completed = await _wait_for(
                lambda: not captured_engine[0].speech_playback.greeting_pending,
                timeout=2.0,
            )
            assert completed, "Greeting playback did not complete"
            assert not user_aggregator._user_is_muted

            # The LLM must not have been invoked yet — the greeting bypasses
            # the LLM entirely (goes straight to TTS via TTSSpeakFrame).
            assert llm.get_current_step() == 0, (
                f"LLM should not have run yet; current_step={llm.get_current_step()}"
            )

            if screening_reply:
                speech = await captured_engine[0].queue_speech(
                    SCREENING_REPLY, append_to_context=False, persist_to_logs=True
                )
                assert await asyncio.wait_for(speech.wait(), 3)
                assert all(
                    SCREENING_REPLY not in str(message.get("content", ""))
                    for message in context.messages
                )

            # Now simulate the user replying. SpeechTimeoutUserTurnStopStrategy
            # (default 0.6s) ends the user turn, which triggers an LLM run;
            # the LLM returns end_call, choosing the end node.
            await pipeline_task.queue_frame(
                TranscriptionFrame(
                    text="I want to end the call now please.",
                    user_id="test-user",
                    timestamp=time_now_iso8601(),
                )
            )

            # The call ends once the other side has stayed silent.
            await asyncio.wait_for(
                run_task, timeout=DEFAULT_MAX_USER_IDLE_TIMEOUT_SECONDS + 10.0
            )

        # Outside the patch ctx so the assertions exercise real DB state.
        # The first LLM run produces the end_call, which came without words, so
        # the engine triggers a second generation (which is empty —
        # mock_steps[1] is unset). What matters is that at least one run
        # happened, i.e. the user transcript actually drove the LLM.
        assert llm.get_current_step() >= 1, (
            f"Expected at least one LLM generation; got step={llm.get_current_step()}"
        )

        refreshed = await db_session.get_workflow_run_by_id(workflow_run.id)
        assert refreshed.is_completed is True
        assert refreshed.state == WorkflowRunState.COMPLETED.value
        nodes_visited = refreshed.gathered_context.get("nodes_visited", [])
        assert "Start" in nodes_visited
        assert "End" in nodes_visited
        if screening_reply:
            assert [
                event["payload"]["text"]
                for event in refreshed.logs["realtime_feedback_events"]
                if event["type"] == "rtf-bot-text"
            ].count(SCREENING_REPLY) == 1
    finally:
        # Best-effort cleanup so a partially-run pipeline doesn't leak tasks
        # past the test boundary.
        if pipeline_task is not None and not pipeline_task.has_finished():
            try:
                await asyncio.wait_for(pipeline_task.cancel(), timeout=3.0)
            except Exception:
                pass


@pytest.mark.asyncio
@pytest.mark.parametrize("screening_reply", [False, True])
async def test_text_greeting_speaks_then_user_transcript_triggers_end_call(
    workflow_run_setup, db_session, screening_reply
):
    """End-to-end:

    - ``maybe_trigger_initial_response`` queues ``TTSSpeakFrame`` for the
      start-node text greeting.
    - ``MockTTSService`` synthesises audio; ``MockOutputTransport`` emits
      bot speaking events; completed playback appends the greeting to context.
    - We push a ``TranscriptionFrame`` into the pipeline. After the user
      turn stop timeout, ``MockLLMService`` returns an ``end_call`` tool
      call which transitions to the end node and ends the run.

    The whole body is bounded by ``TEST_HARD_TIMEOUT_SECONDS`` so a hung
    pipeline fails the test rather than wedging the test runner.
    """
    try:
        await asyncio.wait_for(
            _run_test_body(
                workflow_run_setup, db_session, screening_reply=screening_reply
            ),
            timeout=TEST_HARD_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError as e:
        raise AssertionError(
            f"Test exceeded hard timeout of {TEST_HARD_TIMEOUT_SECONDS}s — "
            "pipeline likely hung. Check earlier debug logs for the last frame "
            "to reach the pipeline."
        ) from e


class OtherSide:
    def __init__(self):
        self.state = VADState.SPEAKING
        self.heard = asyncio.Event()

    def set_sample_rate(self, sample_rate):
        pass

    async def analyze_audio(self, audio):
        self.heard.set()
        return self.state

    async def cleanup(self):
        pass


@pytest.fixture
async def placed_call_setup(db_session, async_session):
    definition = deepcopy(WORKFLOW_DEFINITION)
    definition["nodes"][0]["data"] |= {
        "delayed_start": True,
        "delayed_start_duration": 2.0,
    }
    return await create_workflow_run_rows(
        db_session,
        async_session,
        workflow_definition=definition,
        name_prefix="Placed Call Greeting Integration",
        provider_id_suffix="placed-call-greeting",
    )


@pytest.mark.asyncio
async def test_delayed_greeting_waits_until_the_other_side_stops_talking(
    placed_call_setup,
):
    workflow_run, user, workflow = placed_call_setup
    other_side = OtherSide()

    def detector(*, params):
        return (
            other_side if params.stop_secs > 0.5 else SileroVADAnalyzer(params=params)
        )

    tts = MockTTSService(mock_audio_duration_ms=50, frame_delay=0)
    transport = MockTransport(
        TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_out_end_silence_secs=0,
        )
    )
    captured_task: list = []
    frame = InputAudioRawFrame(bytes(640), 16000, 1)

    with (
        patch_run_pipeline_externals(
            captured_task, llm=MockLLMService(mock_steps=[]), tts=tts
        ),
        patch(
            "api.services.pipecat.run_pipeline.SileroVADAnalyzer", side_effect=detector
        ),
        patch(
            "api.services.pipecat.run_pipeline.get_ws_sender", return_value=AsyncMock()
        ),
    ):
        run_task = asyncio.create_task(
            _run_pipeline(
                transport=transport,
                workflow_id=workflow.id,
                workflow_run_id=workflow_run.id,
                user_id=user.id,
                audio_config=create_audio_config(WorkflowRunMode.SMALLWEBRTC.value),
                user_provider_id=user.provider_id,
            )
        )
        try:
            assert await _wait_for(lambda: bool(captured_task), timeout=30.0)
            pipeline_task = captured_task[0]
            await wait_for_pipeline_worker_started(
                pipeline_task, timeout=30.0, run_task=run_task
            )
            context = _find_processor_by_class_name(
                pipeline_task, "LLMAssistantAggregator"
            ).context
            await pipeline_task.queue_frame(frame)
            await asyncio.wait_for(other_side.heard.wait(), 30)
            await asyncio.sleep(3.0)
            assert not _greeting_in_assistant_context(context)
            other_side.state = VADState.QUIET
            await pipeline_task.queue_frame(InputAudioRawFrame(bytes(640), 16000, 1))
            assert await _wait_for(
                lambda: _greeting_in_assistant_context(context), timeout=30.0
            )
        finally:
            if captured_task:
                await captured_task[0].cancel()
            await asyncio.wait_for(run_task, 30)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call_type,window_ms", [(CallType.OUTBOUND, 2000), (CallType.INBOUND, 0)]
)
async def test_the_delayed_start_is_for_placed_calls_only(
    placed_call_setup, async_session, call_type, window_ms
):
    workflow_run, user, workflow = placed_call_setup
    workflow_run.call_type = call_type.value
    await async_session.commit()
    captured_task: list = []
    windows: list[int] = []

    def supervisor(config, **kwargs):
        windows.append(config.listening_window_ms)
        return AnswerSupervisor(config, **kwargs)

    with (
        patch_run_pipeline_externals(
            captured_task,
            llm=MockLLMService(mock_steps=[]),
            tts=MockTTSService(mock_audio_duration_ms=50, frame_delay=0),
        ),
        patch(
            "api.services.pipecat.run_pipeline.AnswerSupervisor",
            side_effect=supervisor,
        ),
        patch(
            "api.services.pipecat.run_pipeline.get_ws_sender", return_value=AsyncMock()
        ),
    ):
        run_task = asyncio.create_task(
            _run_pipeline(
                transport=MockTransport(
                    TransportParams(audio_in_enabled=True, audio_out_enabled=True)
                ),
                workflow_id=workflow.id,
                workflow_run_id=workflow_run.id,
                user_id=user.id,
                audio_config=create_audio_config(WorkflowRunMode.SMALLWEBRTC.value),
                user_provider_id=user.provider_id,
            )
        )
        try:
            assert await _wait_for(lambda: bool(captured_task), timeout=30.0)
            await wait_for_pipeline_worker_started(
                captured_task[0], timeout=30.0, run_task=run_task
            )
        finally:
            if captured_task:
                await captured_task[0].cancel()
            await asyncio.wait_for(run_task, 30)

    assert windows == [window_ms]
