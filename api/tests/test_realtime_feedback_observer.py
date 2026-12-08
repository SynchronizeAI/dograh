import asyncio
import re
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import (
    AggregatedTextFrame,
    BotStartedSpeakingFrame,
    ErrorFrame,
    FunctionCallInProgressFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMTextFrame,
    MetricsFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSTextFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    UserTurnResponseCancelFrame,
)
from pipecat.metrics.metrics import LLMTokenUsage, LLMUsageMetricsData, TTFBMetricsData
from pipecat.observers.base_observer import FramePushed
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams
from pipecat.utils.asyncio.task_manager import TaskManager
from websockets.datastructures import Headers
from websockets.exceptions import InvalidStatus
from websockets.http11 import Response

from api.services.pipecat.agent_bridge import AgentWorker
from api.services.pipecat.in_memory_buffers import InMemoryLogsBuffer
from api.services.pipecat.realtime_feedback_observer import (
    RealtimeFeedbackObserver,
    register_turn_log_handlers,
)
from api.services.pipecat.transcript_log_coordinator import TranscriptLogCoordinator


class _FakeAggregator:
    def __init__(self):
        self.handlers = {}

    def event_handler(self, event_name):
        def decorator(handler):
            self.handlers[event_name] = handler
            return handler

        return decorator


def _frame_pushed(frame, direction, *, source=None):
    return FramePushed(
        source=source or SimpleNamespace(),
        destination=SimpleNamespace(),
        frame=frame,
        direction=direction,
        timestamp=0,
    )


async def _set_up_output_transport():
    output = BaseOutputTransport(TransportParams())
    await output.setup(
        FrameProcessorSetup(
            clock=SystemClock(),
            task_manager=TaskManager(),
            pipeline_worker=SimpleNamespace(),
        )
    )
    return output


@pytest.mark.asyncio
async def test_observer_streams_upstream_only_transcription_frames():
    messages = []

    async def ws_sender(message):
        messages.append(message)

    observer = RealtimeFeedbackObserver(ws_sender=ws_sender)
    frame = TranscriptionFrame(
        "Hi there",
        user_id="user-1",
        timestamp="2026-01-01T00:00:00+00:00",
    )

    await observer.on_push_frame(_frame_pushed(frame, FrameDirection.UPSTREAM))

    assert messages == [
        {
            "type": "rtf-user-transcription",
            "payload": {
                "text": "Hi there",
                "final": True,
                "timestamp": "2026-01-01T00:00:00+00:00",
                "user_id": "user-1",
            },
        }
    ]


@pytest.mark.asyncio
async def test_observer_ignores_upstream_broadcast_transcription_sibling():
    messages = []

    async def ws_sender(message):
        messages.append(message)

    observer = RealtimeFeedbackObserver(ws_sender=ws_sender)
    frame = TranscriptionFrame(
        "Hi there",
        user_id="user-1",
        timestamp="2026-01-01T00:00:00+00:00",
    )
    frame.broadcast_sibling_id = 1234

    await observer.on_push_frame(_frame_pushed(frame, FrameDirection.UPSTREAM))

    assert messages == []


@pytest.mark.asyncio
async def test_agent_speech_is_logged_once_without_persisting_each_tts_word():
    messages = []

    async def ws_sender(message):
        messages.append(message)

    logs = InMemoryLogsBuffer(workflow_run_id=1)
    feedback = RealtimeFeedbackObserver(ws_sender=ws_sender, logs_buffer=logs)
    speak = TTSSpeakFrame(
        "Alex calling.", append_to_context=False, persist_to_logs=True
    )
    request = _frame_pushed(speak, FrameDirection.DOWNSTREAM)
    # A request may be visible both in the call and at several agent processors.
    await asyncio.gather(*(feedback.on_push_frame(request) for _ in range(3)))

    output = await _set_up_output_transport()
    for word in ("Alex", " calling."):
        frame = TTSTextFrame(word, aggregated_by="word")
        frame.append_to_context = False
        await feedback.on_push_frame(_frame_pushed(frame, FrameDirection.DOWNSTREAM))
        await feedback.on_push_frame(
            _frame_pushed(frame, FrameDirection.DOWNSTREAM, source=output)
        )

    assert [event["payload"]["text"] for event in logs.get_events()] == [
        "Alex calling."
    ]
    assert [event["payload"]["text"] for event in messages] == ["Alex", " calling."]
    await output.cleanup()


@pytest.mark.asyncio
async def test_observer_waits_for_tts_text_from_output_transport():
    messages = []

    async def ws_sender(message):
        messages.append(message)

    observer = RealtimeFeedbackObserver(ws_sender=ws_sender)
    frame = TTSTextFrame("Hello", aggregated_by="word")
    frame.pts = 123

    await observer.on_push_frame(_frame_pushed(frame, FrameDirection.DOWNSTREAM))
    assert messages == []

    output_transport = await _set_up_output_transport()
    await observer.on_push_frame(
        _frame_pushed(
            frame,
            FrameDirection.DOWNSTREAM,
            source=output_transport,
        )
    )

    assert messages == [
        {
            "type": "rtf-bot-text",
            "payload": {"text": "Hello"},
        }
    ]
    await output_transport.cleanup()


@pytest.mark.asyncio
async def test_observer_classifies_each_distinct_error_frame(monkeypatch):
    messages = []
    failures = []

    async def ws_sender(message):
        messages.append(message)

    def capture_failure(failure, **context):
        failures.append((failure, context))

    monkeypatch.setattr(
        "api.services.pipecat.realtime_feedback_observer.log_failure",
        capture_failure,
    )
    processor = type("DeepgramSTTService", (), {})()
    observer = RealtimeFeedbackObserver(ws_sender=ws_sender)

    first = ErrorFrame(
        "Authentication failed",
        processor=processor,
        exception=type("ProviderError", (Exception,), {"status_code": 401})(
            "Authentication failed"
        ),
    )
    repeat = ErrorFrame(
        "Authentication failed again",
        fatal=True,
        processor=processor,
        exception=type("ProviderError", (Exception,), {"status_code": 401})(
            "Authentication failed again"
        ),
    )

    await observer.on_push_frame(_frame_pushed(first, FrameDirection.UPSTREAM))
    await observer.on_push_frame(_frame_pushed(repeat, FrameDirection.UPSTREAM))
    await observer.on_push_frame(_frame_pushed(first, FrameDirection.DOWNSTREAM))

    # Distinct attempts are retained; re-observing the identical frame is not.
    assert len(messages) == 2
    assert len(failures) == 2
    assert failures[0][0].source.value == "stt"
    assert failures[0][0].type.value == "config_error"
    assert failures[0][0].error_owner.value == "user"
    assert failures[0][0].provider == "deepgram"
    assert failures[0][0].code == "deepgram-401"
    assert failures[0][1] == {"fatal": False}
    assert failures[1][1] == {"fatal": True}


@pytest.mark.asyncio
async def test_rejected_handshake_reason_reaches_the_pipeline_error_event(monkeypatch):
    messages = []

    async def ws_sender(message):
        messages.append(message)

    monkeypatch.setattr(
        "api.services.pipecat.realtime_feedback_observer.log_failure",
        lambda failure, **context: None,
    )
    processor = type("DeepgramTTSService", (), {})()
    observer = RealtimeFeedbackObserver(ws_sender=ws_sender)
    exc = InvalidStatus(
        Response(
            400,
            "Bad Request",
            Headers(),
            b'{"err_code":"Bad Request","err_msg":"Requested model does not support'
            b" the 'speed' parameter.\"}",
        )
    )
    frame = ErrorFrame(
        f"DeepgramTTSService#0 error: {exc}",
        fatal=True,
        processor=processor,
        exception=exc,
    )

    await observer.on_push_frame(_frame_pushed(frame, FrameDirection.UPSTREAM))

    payload = messages[0]["payload"]
    reason = "Requested model does not support the 'speed' parameter."
    assert payload["error"] == f"DeepgramTTSService#0 error: {exc} ({reason})"
    assert payload["exception_message"] == f"{exc} ({reason})"


@pytest.mark.asyncio
async def test_observer_treats_unusable_processor_error_as_terminal(monkeypatch):
    messages = []
    failures = []

    async def ws_sender(message):
        messages.append(message)

    monkeypatch.setattr(
        "api.services.pipecat.realtime_feedback_observer.log_failure",
        lambda failure, **context: failures.append((failure, context)),
    )
    processor = BaseOutputTransport(TransportParams())
    await processor.set_usable(False)
    observer = RealtimeFeedbackObserver(ws_sender=ws_sender)

    frame = ErrorFrame("Transport can no longer write", processor=processor)
    await observer.on_push_frame(_frame_pushed(frame, FrameDirection.UPSTREAM))

    assert failures[0][1] == {"fatal": True}
    assert messages[0]["payload"]["fatal"] is True


@pytest.mark.asyncio
async def test_turn_log_handlers_persist_user_message_added_events():
    logs_buffer = InMemoryLogsBuffer(workflow_run_id=123)
    coordinator = TranscriptLogCoordinator(logs_buffer)
    user_aggregator = _FakeAggregator()
    assistant_aggregator = _FakeAggregator()

    register_turn_log_handlers(coordinator, user_aggregator, assistant_aggregator)

    assert "on_user_turn_message_added" in user_aggregator.handlers
    assert "on_user_turn_stopped" in user_aggregator.handlers

    logs_buffer.set_current_node("node-a", "Node A")
    await user_aggregator.handlers["on_user_turn_message_added"](
        user_aggregator,
        SimpleNamespace(
            content="Hi there",
            timestamp="2026-01-01T00:00:00+00:00",
        ),
    )
    logs_buffer.set_current_node("node-b", "Node B")
    await coordinator.record_turn_ended(1, interrupted=False)

    events = logs_buffer.get_events()
    assert len(events) == 1
    assert events[0]["type"] == "rtf-user-transcription"
    assert events[0]["payload"] == {
        "text": "Hi there",
        "final": True,
        "timestamp": "2026-01-01T00:00:00+00:00",
    }
    assert events[0]["turn"] == 1
    assert events[0]["node_id"] == "node-a"
    assert events[0]["node_name"] == "Node A"


@pytest.mark.asyncio
async def test_turn_stage_timestamps_are_persisted_once_with_turn_number():
    logs = InMemoryLogsBuffer(workflow_run_id=123)
    logs.set_current_turn(4)
    observer = RealtimeFeedbackObserver(ws_sender=None, logs_buffer=logs)
    user, assistant = _FakeAggregator(), _FakeAggregator()
    register_turn_log_handlers(
        TranscriptLogCoordinator(logs), user, assistant, observer
    )

    for text, timestamp in (
        ("First segment", "2026-01-01T00:00:00+00:00"),
        ("second segment", "2026-01-01T00:00:01+00:00"),
    ):
        frame = TranscriptionFrame(text, user_id="caller", timestamp=timestamp)
        await observer.on_push_frame(_frame_pushed(frame, FrameDirection.UPSTREAM))

    frame = UserStoppedSpeakingFrame()
    await observer.on_push_frame(_frame_pushed(frame, FrameDirection.DOWNSTREAM))
    await observer.on_push_frame(_frame_pushed(frame, FrameDirection.DOWNSTREAM))

    assert [
        event["payload"]["stage"]
        for event in logs.get_events()
        if event["type"] == "rtf-turn-latency"
    ] == ["caller_stop"]

    await user.handlers["on_user_turn_message_added"](
        user,
        SimpleNamespace(
            content="First segment second segment",
            timestamp="2026-01-01T00:00:00+00:00",
        ),
    )
    await user.handlers["on_user_turn_stopped"](user)

    stage_events = [
        event for event in logs.get_events() if event["type"] == "rtf-turn-latency"
    ]
    assert [event["payload"]["stage"] for event in stage_events] == [
        "caller_stop",
        "final_transcript",
        "accepted_end_of_turn",
    ]
    assert all(event["turn"] == 4 and event["timestamp"] for event in stage_events)


@pytest.mark.asyncio
async def test_speculation_lifecycle_records_commit_savings_and_wasted_calls():
    logs = InMemoryLogsBuffer(workflow_run_id=123)
    logs.set_current_turn(4)
    observer = RealtimeFeedbackObserver(ws_sender=None, logs_buffer=logs)

    await observer.on_push_frame(
        _frame_pushed(
            LLMContextFrame(context=LLMContext(), speculation=True),
            FrameDirection.DOWNSTREAM,
        )
    )
    await observer.on_push_frame(
        _frame_pushed(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    )
    await observer.on_push_frame(
        _frame_pushed(
            MetricsFrame(
                data=[
                    TTFBMetricsData(
                        processor="MockLLMService",
                        value=0,
                        speculation_saved_s=0.25,
                    )
                ]
            ),
            FrameDirection.DOWNSTREAM,
        )
    )
    await observer.on_push_frame(
        _frame_pushed(
            LLMContextFrame(context=LLMContext(), speculation=True),
            FrameDirection.DOWNSTREAM,
        )
    )
    await observer.on_push_frame(
        _frame_pushed(UserTurnResponseCancelFrame(), FrameDirection.UPSTREAM)
    )

    stages = [
        event["payload"]
        for event in logs.get_events()
        if event["type"] == "rtf-turn-latency"
    ]
    assert [event["stage"] for event in stages] == [
        "llm_speculation_start",
        "llm_request",
        "llm_speculation_commit",
        "caller_stop",
        "llm_speculation_time_saved",
        "llm_speculation_start",
        "llm_request",
        "llm_speculation_discard",
    ], stages
    assert stages[4]["time_saved_ms"] == 250
    assert stages[-1]["wasted_calls"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cancel_frame", "direction", "commit_kind"),
    [
        (UserTurnResponseCancelFrame, FrameDirection.UPSTREAM, "speech"),
        (InterruptionFrame, FrameDirection.DOWNSTREAM, "speech"),
        (UserStartedSpeakingFrame, FrameDirection.UPSTREAM, "speech"),
        (UserTurnResponseCancelFrame, FrameDirection.UPSTREAM, "tool"),
    ],
)
async def test_llm_first_token_is_logged_from_the_committed_attempt(
    monkeypatch, cancel_frame, direction, commit_kind
):
    logs = InMemoryLogsBuffer(workflow_run_id=123)
    logs.set_current_turn(4)
    observer = RealtimeFeedbackObserver(ws_sender=None, logs_buffer=logs)
    token_times = iter(
        [
            datetime(2026, 1, 1, 0, 0, 1, tzinfo=UTC),
            datetime(2026, 1, 1, 0, 0, 2, tzinfo=UTC),
        ]
    )

    class _Clock:
        @classmethod
        def now(cls, tz):
            return next(token_times)

    monkeypatch.setattr(
        "api.services.pipecat.realtime_feedback_observer.datetime", _Clock
    )

    await observer.on_push_frame(
        _frame_pushed(LLMTextFrame("Withdrawn answer"), FrameDirection.DOWNSTREAM)
    )
    await observer.on_push_frame(_frame_pushed(cancel_frame(), direction))
    await observer.on_push_frame(
        _frame_pushed(LLMTextFrame("Committed answer"), FrameDirection.DOWNSTREAM)
    )
    await observer.on_push_frame(
        _frame_pushed(LLMTextFrame(" continued"), FrameDirection.DOWNSTREAM)
    )
    commit_frame = (
        BotStartedSpeakingFrame()
        if commit_kind == "speech"
        else FunctionCallInProgressFrame(
            function_name="book", tool_call_id="tool-1", arguments={}
        )
    )
    await observer.on_push_frame(_frame_pushed(commit_frame, FrameDirection.DOWNSTREAM))

    [event] = [
        event
        for event in logs.get_events()
        if event["type"] == "rtf-turn-latency"
        and event["payload"]["stage"] == "llm_first_token"
    ]
    assert event["timestamp"] == "2026-01-01T00:00:02.000+00:00"
    assert event["turn"] == 4


@pytest.mark.asyncio
async def test_spoken_aggregated_sentence_marks_first_sentence_and_tts_request():
    logs = InMemoryLogsBuffer(workflow_run_id=123)
    logs.set_current_turn(4)
    observer = RealtimeFeedbackObserver(ws_sender=None, logs_buffer=logs)
    frame = AggregatedTextFrame("First sentence.", "sentence")
    frame.will_be_spoken = True

    await observer.on_push_frame(_frame_pushed(frame, FrameDirection.DOWNSTREAM))

    events = logs.get_events()
    assert [event["payload"]["stage"] for event in events] == [
        "first_sentence_complete",
        "tts_request",
    ]
    assert all(event["turn"] == 4 and event["timestamp"] for event in events)


RESPONSE_STAGES = {
    "llm_request",
    "llm_first_token",
    "first_sentence_complete",
    "tts_request",
    "tts_first_audio",
    "audio_out",
}


def _cascade_observer():
    logs = InMemoryLogsBuffer(workflow_run_id=123)
    coordinator = TranscriptLogCoordinator(logs)
    turn_observer = _FakeAggregator()
    coordinator.attach_turn_tracking_observer(turn_observer)
    observer = RealtimeFeedbackObserver(ws_sender=None, logs_buffer=logs)
    user, assistant = _FakeAggregator(), _FakeAggregator()
    register_turn_log_handlers(coordinator, user, assistant, observer)
    call_source = SimpleNamespace(pipeline_worker=SimpleNamespace())
    child_source = SimpleNamespace(pipeline_worker=object.__new__(AgentWorker))
    return logs, turn_observer, observer, call_source, child_source


def _response_stage_events(logs):
    return [
        event
        for event in logs.get_events()
        if event["type"] == "rtf-turn-latency"
        and event["payload"]["stage"] in RESPONSE_STAGES
    ]


@pytest.mark.asyncio
async def test_unattributed_cascade_response_stages_are_skipped():
    logs, turn_observer, observer, call_source, child_source = _cascade_observer()

    await turn_observer.handlers["on_turn_started"](turn_observer, 1)
    await observer.on_push_frame(
        _frame_pushed(
            LLMContextFrame(LLMContext()),
            FrameDirection.DOWNSTREAM,
            source=call_source,
        )
    )
    await turn_observer.handlers["on_turn_started"](turn_observer, 2)

    sentence = AggregatedTextFrame("The previous answer.", "sentence")
    sentence.will_be_spoken = True
    for frame in (
        LLMContextFrame(LLMContext()),
        LLMTextFrame("The previous answer."),
        sentence,
        TTSSpeakFrame("The previous answer.", append_to_context=False),
        TTSAudioRawFrame(b"\x00\x00", 16000, 1, context_id="tts-1"),
        BotStartedSpeakingFrame(),
    ):
        await observer.on_push_frame(
            _frame_pushed(frame, FrameDirection.DOWNSTREAM, source=child_source)
        )

    await turn_observer.handlers["on_bot_started_speaking"](turn_observer, 1, None)

    assert [
        (event["payload"]["stage"], event["turn"])
        for event in _response_stage_events(logs)
    ] == [
        ("llm_request", 1),
        ("audio_out", 1),
    ]


@pytest.mark.asyncio
async def test_cascade_response_stages_of_the_current_turn_are_logged_per_request():
    logs, turn_observer, observer, call_source, child_source = _cascade_observer()
    first = LLMContextFrame(LLMContext())
    follow_up = LLMContextFrame(LLMContext())

    await turn_observer.handlers["on_turn_started"](turn_observer, 1)
    await observer.on_push_frame(
        _frame_pushed(first, FrameDirection.DOWNSTREAM, source=call_source)
    )
    sentence = AggregatedTextFrame("Let me check.", "sentence")
    sentence.will_be_spoken = True
    for frame in (
        LLMTextFrame("Let me check."),
        sentence,
        TTSAudioRawFrame(b"\x00\x00", 16000, 1, context_id="tts-1"),
        BotStartedSpeakingFrame(),
        follow_up,
        TTSAudioRawFrame(b"\x00\x00", 16000, 1, context_id="tts-2"),
    ):
        await observer.on_push_frame(
            _frame_pushed(frame, FrameDirection.DOWNSTREAM, source=child_source)
        )

    events = _response_stage_events(logs)
    assert {event["turn"] for event in events} == {1}
    by_stage = {}
    for event in events:
        by_stage.setdefault(event["payload"]["stage"], []).append(event["payload"])
    assert {stage: len(payloads) for stage, payloads in by_stage.items()} == {
        "llm_request": 2,
        "llm_first_token": 1,
        "first_sentence_complete": 1,
        "tts_request": 1,
        "tts_first_audio": 2,
    }
    assert [payload["request_id"] for payload in by_stage["llm_request"]] == [
        first.id,
        follow_up.id,
    ]
    assert by_stage["llm_first_token"][0]["request_id"] == first.id
    assert [payload["tts_context_id"] for payload in by_stage["tts_first_audio"]] == [
        "tts-1",
        "tts-2",
    ]


@pytest.mark.asyncio
async def test_empty_interrupted_assistant_turn_does_not_claim_next_message():
    logs = InMemoryLogsBuffer(workflow_run_id=1)
    coordinator = TranscriptLogCoordinator(logs)
    user, assistant = _FakeAggregator(), _FakeAggregator()
    register_turn_log_handlers(coordinator, user, assistant)
    await coordinator.record_turn_started(1)
    await coordinator.record_bot_started_speaking(1, "first-start")
    await coordinator.record_turn_ended(1, interrupted=True)
    await coordinator.record_bot_stopped_speaking(1, "first-stop")
    await assistant.handlers["on_assistant_turn_stopped"](
        assistant, SimpleNamespace(content="", timestamp="first-transcript")
    )
    assert logs.get_events() == []

    await coordinator.record_turn_started(2)
    await coordinator.record_bot_started_speaking(2, "second-start")
    await assistant.handlers["on_assistant_turn_stopped"](
        assistant,
        SimpleNamespace(content="Call us back.", timestamp="second-transcript"),
    )
    await coordinator.record_bot_stopped_speaking(2, "second-stop")
    await coordinator.record_turn_ended(2, interrupted=False)
    [event] = logs.get_events()
    assert event["turn"] == 2
    assert event["payload"]["text"] == "Call us back."
    assert event["payload"]["timestamp"] == "second-start"
    assert event["payload"]["end_timestamp"] == "second-stop"


@pytest.mark.asyncio
async def test_empty_assistant_segments_do_not_add_blank_lines():
    logs = InMemoryLogsBuffer(workflow_run_id=1)
    coordinator = TranscriptLogCoordinator(logs)
    await coordinator.record_turn_started(1)
    for text in ("", "Hello.", "", "How can I help?", ""):
        await coordinator.record_assistant_transcript(text=text, timestamp=None)
    await coordinator.record_turn_ended(1, interrupted=False)
    [event] = logs.get_events()
    assert event["payload"]["text"] == "Hello.\nHow can I help?"


@pytest.mark.asyncio
async def test_coordinator_attaches_speaking_intervals_to_logged_transcript_events():
    logs_buffer = InMemoryLogsBuffer(workflow_run_id=123)
    coordinator = TranscriptLogCoordinator(logs_buffer)

    user_aggregator = _FakeAggregator()
    assistant_aggregator = _FakeAggregator()
    register_turn_log_handlers(coordinator, user_aggregator, assistant_aggregator)

    await coordinator.record_turn_started(1)
    await coordinator.record_user_started_speaking(1)
    await coordinator.record_user_stopped_speaking(1)
    await user_aggregator.handlers["on_user_turn_message_added"](
        user_aggregator,
        SimpleNamespace(
            content="January fifth",
            timestamp="aggregator-user-start",
        ),
    )

    await coordinator.record_bot_started_speaking(1)
    await assistant_aggregator.handlers["on_assistant_turn_stopped"](
        assistant_aggregator,
        SimpleNamespace(
            content="Thank you",
            timestamp="aggregator-bot-start",
        ),
    )
    await assistant_aggregator.handlers["on_assistant_turn_stopped"](
        assistant_aggregator,
        SimpleNamespace(
            content="You're welcome",
            timestamp="second-aggregator-bot-start",
        ),
    )
    await coordinator.record_bot_stopped_speaking(1)
    await coordinator.record_turn_ended(1, interrupted=False)

    user_event, bot_event = [
        event
        for event in logs_buffer.get_events()
        if event["type"] in {"rtf-user-transcription", "rtf-bot-text"}
    ]

    assert user_event["turn"] == 1
    assert bot_event["turn"] == 1
    assert user_event["payload"]["timestamp"] != "aggregator-user-start"
    assert re.match(
        r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}\+00:00$",
        user_event["payload"]["timestamp"],
    )
    assert user_event["payload"]["end_timestamp"]
    assert bot_event["payload"]["timestamp"] != "aggregator-bot-start"
    assert bot_event["payload"]["text"] == "Thank you\nYou're welcome"
    assert re.match(
        r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}\+00:00$",
        bot_event["payload"]["timestamp"],
    )
    assert bot_event["payload"]["end_timestamp"]


@pytest.mark.asyncio
async def test_user_speaking_frames_define_full_multi_segment_turn_envelope():
    logs_buffer = InMemoryLogsBuffer(workflow_run_id=123)
    coordinator = TranscriptLogCoordinator(logs_buffer)
    user_aggregator = _FakeAggregator()
    assistant_aggregator = _FakeAggregator()
    register_turn_log_handlers(coordinator, user_aggregator, assistant_aggregator)

    await coordinator.record_turn_started(2)
    await coordinator.record_user_started_speaking(2, "2026-07-14T09:55:22.132+00:00")
    await coordinator.record_user_stopped_speaking(2, "2026-07-14T09:55:27.713+00:00")
    await user_aggregator.handlers["on_user_turn_message_added"](
        user_aggregator,
        SimpleNamespace(
            content="Yeah, yeah. I'm just like,",
            timestamp="2026-07-14T09:55:22.132+00:00",
        ),
    )

    # The user resumes before the bot speaks, so this remains canonical Turn 2.
    await coordinator.record_user_started_speaking(2, "2026-07-14T09:55:28.393+00:00")
    await coordinator.record_user_stopped_speaking(2, "2026-07-14T09:55:29.994+00:00")
    await user_aggregator.handlers["on_user_turn_message_added"](
        user_aggregator,
        SimpleNamespace(
            content="what to get",
            timestamp="2026-07-14T09:55:28.393+00:00",
        ),
    )
    await coordinator.record_turn_ended(2, interrupted=False)

    user_event = logs_buffer.get_events()[0]
    assert user_event["turn"] == 2
    assert user_event["payload"] == {
        "text": "Yeah, yeah. I'm just like,\nwhat to get",
        "final": True,
        "timestamp": "2026-07-14T09:55:22.132+00:00",
        "end_timestamp": "2026-07-14T09:55:29.994+00:00",
    }


@pytest.mark.asyncio
async def test_appended_events_are_not_mutated_by_later_turn_activity():
    logs_buffer = InMemoryLogsBuffer(workflow_run_id=123)
    first = {"type": "rtf-bot-text", "payload": {"text": "First"}}

    await logs_buffer.append(first, turn=1)
    first["payload"]["text"] = "Mutated outside the buffer"
    logs_buffer.set_current_turn(2)
    await logs_buffer.append({"type": "rtf-bot-text", "payload": {"text": "Second"}})

    assert logs_buffer.get_events()[0]["payload"] == {"text": "First"}


@pytest.mark.asyncio
async def test_stored_events_are_sorted_by_event_timestamp_not_payload_timestamp():
    logs_buffer = InMemoryLogsBuffer(workflow_run_id=123)

    await logs_buffer.append(
        {
            "type": "rtf-bot-text",
            "payload": {"text": "Speech started first", "timestamp": "payload-1"},
        },
        timestamp="2026-01-01T00:00:02.000+00:00",
        turn=1,
    )
    await logs_buffer.append(
        {
            "type": "rtf-node-transition",
            "payload": {"timestamp": "payload-2"},
        },
        timestamp="2026-01-01T00:00:01.000+00:00",
        turn=1,
    )

    assert [event["timestamp"] for event in logs_buffer.get_events()] == [
        "2026-01-01T00:00:01.000+00:00",
        "2026-01-01T00:00:02.000+00:00",
    ]


@pytest.mark.asyncio
async def test_completed_user_turn_does_not_reuse_speaking_frame_timestamps():
    logs_buffer = InMemoryLogsBuffer(workflow_run_id=123)
    coordinator = TranscriptLogCoordinator(logs_buffer)

    await coordinator.record_turn_started(1)
    await coordinator.record_user_started_speaking(1, "2026-01-01T00:00:01.000+00:00")
    await coordinator.record_user_stopped_speaking(1, "2026-01-01T00:00:02.000+00:00")
    await coordinator.record_user_transcript(text="First", timestamp=None)
    await coordinator.record_turn_ended(1, interrupted=False)

    await coordinator.record_turn_started(2)
    await coordinator.record_user_started_speaking(2, "2026-01-01T00:00:10.000+00:00")
    await coordinator.record_user_stopped_speaking(2, "2026-01-01T00:00:12.000+00:00")
    await coordinator.record_user_transcript(text="Second", timestamp=None)
    await coordinator.record_turn_ended(2, interrupted=False)

    second_event = logs_buffer.get_events()[-1]
    assert second_event["payload"]["timestamp"] == "2026-01-01T00:00:10.000+00:00"
    assert second_event["payload"]["end_timestamp"] == "2026-01-01T00:00:12.000+00:00"


@pytest.mark.asyncio
async def test_interrupted_bot_transcript_keeps_the_interrupted_turn_interval():
    logs_buffer = InMemoryLogsBuffer(workflow_run_id=2122)
    coordinator = TranscriptLogCoordinator(
        logs_buffer,
        speech_for_turn=lambda: SimpleNamespace(
            delivered_text="A minivan, too easy,",
            outcome=SimpleNamespace(value="interrupted"),
            played_seconds=0.425,
        ),
    )

    await coordinator.record_turn_started(2)
    await coordinator.record_bot_started_speaking(2, "2026-07-14T13:33:02.254+00:00")

    # The user interrupts: logical Turn 2 ends and Turn 3 starts before the
    # output transport reports that Turn 2's audio has physically stopped.
    await coordinator.record_turn_ended(2, interrupted=True)
    await coordinator.record_turn_started(3)
    await coordinator.record_bot_stopped_speaking(2, "2026-07-14T13:33:03.817+00:00")
    await coordinator.record_assistant_transcript(
        text="A minivan, too easy,",
        timestamp="2026-07-14T13:33:06.654+00:00",
        event_timestamp="2026-07-14T13:33:03.819+00:00",
    )

    [event] = logs_buffer.get_events()
    assert event["type"] == "rtf-bot-text"
    assert event["timestamp"] == "2026-07-14T13:33:03.819+00:00"
    assert event["turn"] == 2
    assert event["payload"] == {
        "text": "A minivan, too easy,",
        "timestamp": "2026-07-14T13:33:02.254+00:00",
        "end_timestamp": "2026-07-14T13:33:03.817+00:00",
        "outcome": "interrupted",
        "interrupted": True,
        "played_ms": 425,
    }

    await coordinator.record_bot_started_speaking(3, "2026-07-14T13:33:06.654+00:00")
    assert event["payload"]["timestamp"] == "2026-07-14T13:33:02.254+00:00"


@pytest.mark.asyncio
async def test_handoff_line_keeps_its_interval_when_the_next_agent_speaks_in_the_same_turn():
    """Run 2901: the handoff line, the destination's introduction and its reply
    all played within one logical turn. The two later lines are logged by their
    own playback path. Their timing must not stretch the handoff entry, and the
    reply's empty aggregator turn must not re-stamp it after them."""
    logs = InMemoryLogsBuffer(workflow_run_id=2901)
    coordinator = TranscriptLogCoordinator(logs)
    handoff = "Let me connect you with the right person. One moment please."

    await coordinator.record_turn_started(2)
    await coordinator.record_bot_started_speaking(2, "2026-10-18T19:23:49.536+00:00")
    await coordinator.record_bot_stopped_speaking(2, "2026-10-18T19:23:52.817+00:00")
    await coordinator.record_assistant_transcript(
        text=handoff,
        timestamp="2026-10-18T19:23:49.530+00:00",
        event_timestamp="2026-10-18T19:23:52.850+00:00",
    )
    # The introduction, then the generated reply right behind it.
    await coordinator.record_bot_started_speaking(2, "2026-10-18T19:23:54.376+00:00")
    await coordinator.record_bot_stopped_speaking(2, "2026-10-18T19:23:56.416+00:00")
    await coordinator.record_bot_started_speaking(2, "2026-10-18T19:23:56.418+00:00")
    await coordinator.record_assistant_transcript(
        text="",
        timestamp="2026-10-18T19:23:54.300+00:00",
        event_timestamp="2026-10-18T19:23:56.601+00:00",
    )
    await coordinator.record_bot_stopped_speaking(2, "2026-10-18T19:24:02.019+00:00")
    await coordinator.record_turn_ended(2, interrupted=False)

    [event] = logs.get_events()
    assert event["timestamp"] == "2026-10-18T19:23:52.850+00:00"
    assert event["payload"] == {
        "text": handoff,
        "timestamp": "2026-10-18T19:23:49.536+00:00",
        "end_timestamp": "2026-10-18T19:23:52.817+00:00",
        "interrupted": False,
    }


@pytest.mark.asyncio
async def test_a_response_after_a_pause_in_the_same_turn_is_its_own_entry():
    """A tool ran between two responses, with too little silence for the turn
    tracker to end the turn. The second response's transcript lands before its
    audio starts; it still gets its own interval, not the first one's."""
    logs = InMemoryLogsBuffer(workflow_run_id=1)
    coordinator = TranscriptLogCoordinator(logs)

    await coordinator.record_turn_started(1)
    await coordinator.record_bot_started_speaking(1, "t0")
    await coordinator.record_assistant_transcript(
        text="Let me check.", timestamp=None, event_timestamp="e1"
    )
    await coordinator.record_bot_stopped_speaking(1, "t1")
    await coordinator.record_assistant_transcript(
        text="It is ready.", timestamp=None, event_timestamp="e2"
    )
    await coordinator.record_bot_started_speaking(1, "t2")
    await coordinator.record_bot_stopped_speaking(1, "t3")
    await coordinator.record_turn_ended(1, interrupted=False)

    first, second = logs.get_events()
    assert (first["turn"], second["turn"]) == (1, 1)
    assert first["payload"] == {
        "text": "Let me check.",
        "timestamp": "t0",
        "end_timestamp": "t1",
        "interrupted": False,
    }
    assert second["payload"] == {
        "text": "It is ready.",
        "timestamp": "t2",
        "end_timestamp": "t3",
        "interrupted": False,
    }


@pytest.mark.asyncio
async def test_ttfb_is_forwarded_and_persisted_for_every_stage_tagged_with_kind():
    messages = []

    async def ws_sender(message):
        messages.append(message)

    logs = InMemoryLogsBuffer(workflow_run_id=1)
    observer = RealtimeFeedbackObserver(ws_sender=ws_sender, logs_buffer=logs)
    for processor, value in (
        ("VendorSTTService#3", 0.3),
        ("VendorLLMService#19", 0.8),
        ("VendorTTSService#11", 0.2),
        # Not an AI service: dropped rather than filed under a wrong stage.
        ("BaseOutputTransport#0", 0.1),
    ):
        frame = MetricsFrame(
            data=[TTFBMetricsData(processor=processor, model=None, value=value)]
        )
        await observer.on_push_frame(_frame_pushed(frame, FrameDirection.DOWNSTREAM))

    expected = [("stt", 0.3), ("llm", 0.8), ("tts", 0.2)]
    for events in (messages, logs.get_events()):
        assert [
            (event["payload"]["kind"], event["payload"]["ttfb_seconds"])
            for event in events
        ] == expected
        assert {event["type"] for event in events} == {"rtf-ttfb-metric"}


@pytest.mark.asyncio
async def test_turn_latency_records_llm_prompt_cache_usage():
    logs = InMemoryLogsBuffer(workflow_run_id=1)
    logs.set_current_turn(1)
    observer = RealtimeFeedbackObserver(ws_sender=None, logs_buffer=logs)
    usage = LLMTokenUsage(
        prompt_tokens=100,
        completion_tokens=5,
        total_tokens=105,
        cache_read_input_tokens=80,
        cache_creation_input_tokens=0,
    )

    await observer.on_push_frame(
        _frame_pushed(
            MetricsFrame(
                data=[
                    LLMUsageMetricsData(
                        processor="DograhAnthropicLLMService#0",
                        model="claude-haiku-5-5",
                        value=usage,
                    )
                ]
            ),
            FrameDirection.DOWNSTREAM,
        )
    )

    [event] = logs.get_events()
    assert event["type"] == "rtf-turn-latency"
    assert event["turn"] == 1
    assert event["payload"] == {
        "stage": "llm_cache_usage",
        "processor": "DograhAnthropicLLMService#0",
        "prompt_tokens": 100,
        "completion_tokens": 5,
        "cache_read_input_tokens": 80,
        "cache_creation_input_tokens": 0,
    }


@pytest.mark.asyncio
async def test_two_llm_requests_log_two_usage_records_with_token_fields():
    logs = InMemoryLogsBuffer(workflow_run_id=1)
    logs.set_current_turn(3)
    observer = RealtimeFeedbackObserver(ws_sender=None, logs_buffer=logs)
    request_frames = []
    for prompt_tokens in (100, 45):
        request_frames.append(LLMContextFrame(LLMContext()))
        await observer.on_push_frame(
            _frame_pushed(request_frames[-1], FrameDirection.DOWNSTREAM)
        )
        usage = LLMTokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=5,
            total_tokens=prompt_tokens + 5,
            cache_read_input_tokens=20,
            cache_creation_input_tokens=2,
        )
        await observer.on_push_frame(
            _frame_pushed(
                MetricsFrame(
                    data=[
                        LLMUsageMetricsData(
                            processor="DograhAnthropicLLMService#0",
                            model="claude-haiku-5-5",
                            value=usage,
                        )
                    ]
                ),
                FrameDirection.DOWNSTREAM,
            )
        )

    events = [
        event for event in logs.get_events() if event["type"] == "rtf-turn-latency"
    ]
    requests = [event for event in events if event["payload"]["stage"] == "llm_request"]
    usages = [
        event for event in events if event["payload"]["stage"] == "llm_cache_usage"
    ]
    assert len(requests) == len(usages) == 2
    request_ids = [frame.id for frame in request_frames]
    assert len(set(request_ids)) == 2
    assert [event["payload"]["request_id"] for event in requests] == request_ids
    assert [event["payload"]["request_id"] for event in usages] == request_ids
    assert all(event["turn"] == 3 for event in requests + usages)
    assert [event["payload"]["prompt_tokens"] for event in usages] == [100, 45]
    assert all(
        event["payload"]["processor"] == "DograhAnthropicLLMService#0"
        and event["payload"]["completion_tokens"] == 5
        and event["payload"]["cache_read_input_tokens"] == 20
        and event["payload"]["cache_creation_input_tokens"] == 2
        for event in usages
    )


@pytest.mark.asyncio
async def test_usage_arriving_after_the_next_turn_starts_stays_with_its_request():
    logs = InMemoryLogsBuffer(workflow_run_id=1)
    logs.set_current_turn(3)
    observer = RealtimeFeedbackObserver(ws_sender=None, logs_buffer=logs)
    request = LLMContextFrame(LLMContext())
    await observer.on_push_frame(_frame_pushed(request, FrameDirection.DOWNSTREAM))
    logs.set_current_turn(4)

    await observer.on_push_frame(
        _frame_pushed(
            MetricsFrame(
                data=[
                    LLMUsageMetricsData(
                        processor="DograhAnthropicLLMService#0",
                        model="claude-haiku-5-5",
                        value=LLMTokenUsage(
                            prompt_tokens=10,
                            completion_tokens=2,
                            total_tokens=12,
                            cache_read_input_tokens=0,
                            cache_creation_input_tokens=0,
                        ),
                    )
                ]
            ),
            FrameDirection.DOWNSTREAM,
        )
    )

    [usage] = [
        event
        for event in logs.get_events()
        if event["payload"]["stage"] == "llm_cache_usage"
    ]
    assert usage["turn"] == 3
    assert usage["payload"]["request_id"] == request.id
