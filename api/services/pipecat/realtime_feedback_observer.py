"""Real-time feedback observer for sending pipeline events to the frontend.

This observer watches pipeline frames and sends relevant events (transcriptions,
bot text, function calls, TTFB metrics) over WebSocket to provide real-time
feedback in the UI.

For TTS text, we wait until the frame has passed through BaseOutputTransport.
That transport already applies presentation timestamp timing against audio
playback, so the UI text is emitted from the same clock as the spoken audio.

Streaming vs. persisted data:
- WebSocket receives all events in real-time (interim transcriptions, TTS text
  chunks, function calls, metrics) for live UI feedback.
- The logs buffer stores final transcripts, function calls, metrics, and
  timestamp-only turn stage events — not interim/streaming data.

Note: Node transition events are sent directly from PipecatEngine.set_node()
rather than being observed here, to ensure precise timing at the moment of
node changes.
"""

import json
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Optional

from loguru import logger

from api.errors.failure import (
    classify_error_frame,
    describe_exception,
    log_failure,
    response_body_detail,
)
from api.services.observability.call_events.metrics import ttfb_kind
from api.services.pipecat.agent_bridge import AgentWorker
from api.services.pipecat.realtime_feedback_events import (
    build_bot_text_event,
    build_function_call_end_event,
    build_function_call_start_event,
    build_pipeline_error_event,
    build_ttfb_metric_event,
    build_user_transcription_event,
)
from pipecat.frames import frames

if TYPE_CHECKING:
    from api.services.observability.call_events.recorder import CallEventRecorder
    from api.services.pipecat.in_memory_buffers import InMemoryLogsBuffer
    from api.services.pipecat.speech_playback import SpeechPlayback
    from api.services.pipecat.transcript_log_coordinator import (
        TranscriptLogCoordinator,
    )

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    ErrorFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    MetricsFrame,
    StopFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
    TTSTextFrame,
    UserMuteStartedFrame,
    UserMuteStoppedFrame,
    UserStartedSpeakingFrame,
    UserTurnResponseCancelFrame,
)
from pipecat.metrics.metrics import LLMUsageMetricsData, TTFBMetricsData
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.processors.frame_processor import FrameDirection
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.utils.enums import RealtimeFeedbackType

_TURN_STAGE_FRAMES = (
    (frames.UserStoppedSpeakingFrame, "caller_stop"),
    (frames.LLMContextFrame, "llm_request"),
    (frames.TTSAudioRawFrame, "tts_first_audio"),
)


class RealtimeFeedbackObserver(BaseObserver):
    """Observer that sends real-time events via WebSocket and persists final transcripts.

    WebSocket streaming (all events for live UI):
    - User transcriptions (interim and final)
    - Bot TTS text after output transport timing
    - Function calls (start/end)
    - TTFB metrics per pipeline stage (STT, LLM, TTS)

    Logs buffer persistence (only final data for post-call analysis):
    - Complete user transcripts per turn (via on_user_turn_message_added)
    - Complete assistant transcripts per turn (via on_assistant_turn_stopped)
    - Function calls and TTFB metrics

    Note: Node transitions are handled by PipecatEngine.set_node() callback.
    """

    def __init__(
        self,
        ws_sender: Callable[[dict], Awaitable[None]],
        logs_buffer: Optional["InMemoryLogsBuffer"] = None,
        selected_visit: Callable[[], str | None] | None = None,
        call_event_recorder: "CallEventRecorder | None" = None,
    ):
        """
        Args:
            ws_sender: Async function to send messages over WebSocket.
                       Expected signature: async def send(message: dict) -> None
            logs_buffer: Optional InMemoryLogsBuffer to persist events for post-call analysis.
            selected_visit: Agent visit currently allowed to speak on the call.
        """
        super().__init__()
        self._ws_sender = ws_sender
        self._logs_buffer = logs_buffer
        self._selected_visit = selected_visit
        self._call_event_recorder = call_event_recorder
        self._frames_seen: set[int] = set()
        self._turn_stages: set[tuple[int, str, object, object]] = set()
        self._llm_request: tuple[int, int] | None = None
        self._pending_llm_first_token: tuple[int, str, int | None] | None = None
        self._spec_pending = False
        self._spec_turn: int | None = None

    async def log_turn_stage(
        self, stage: str, *, once: bool = True, **details: str | int | None
    ) -> None:
        if self._logs_buffer is None:
            return
        timestamp, turn = details.pop("timestamp", None), details.pop("turn", None)
        turn_id = self._logs_buffer.current_turn if turn is None else turn
        if turn_id is None:
            return
        if once:
            key = (
                turn_id,
                stage,
                details.get("request_id"),
                details.get("tts_context_id"),
            )
            if key in self._turn_stages:
                return
            self._turn_stages.add(key)
        payload = {name: v for name, v in details.items() if v is not None}
        await self._append_to_buffer(
            {"type": "rtf-turn-latency", "payload": {"stage": stage, **payload}},
            timestamp=timestamp,
            turn=turn_id,
        )

    def _answers_current_turn(self, source) -> bool:
        if not isinstance(getattr(source, "pipeline_worker", None), AgentWorker):
            return True
        turn = self._logs_buffer.current_turn if self._logs_buffer is not None else None
        return (
            turn is not None
            and self._llm_request is not None
            and self._llm_request[0] == turn
        )

    async def _log_speculation_stage(self, stage, turn, **payload):
        if self._logs_buffer and turn is not None:
            event = {"type": "rtf-turn-latency", "payload": {"stage": stage, **payload}}
            await self._append_to_buffer(event, turn=turn)

    def _remember_llm_first_token(self, turn: int | None = None) -> None:
        if self._logs_buffer is None:
            return
        turn = self._logs_buffer.current_turn if turn is None else turn
        if turn is None:
            return
        if (
            self._pending_llm_first_token is None
            or self._pending_llm_first_token[0] != turn
        ):
            request = self._llm_request
            self._pending_llm_first_token = (
                turn,
                datetime.now(UTC).isoformat(timespec="milliseconds"),
                request[1] if request and request[0] == turn else None,
            )

    async def _commit_llm_first_token(self) -> None:
        if self._pending_llm_first_token is None:
            return
        turn, timestamp, request_id = self._pending_llm_first_token
        self._pending_llm_first_token = None
        await self.log_turn_stage(
            "llm_first_token", timestamp=timestamp, turn=turn, request_id=request_id
        )

    async def log_speech(self, text: str):
        """Persist speech that is intentionally excluded from assistant context."""
        from pipecat.utils.text.transforms.spoken_text import SpokenTextTransform

        # Queued announcements can be logged before reaching the TTS service.
        text = await SpokenTextTransform()(text, "sentence")
        if text.strip():
            await self._append_to_buffer(build_bot_text_event(text=text))

    def speech_log_context(self) -> dict:
        if self._logs_buffer is None:
            return {}
        return {
            "turn": self._logs_buffer.current_turn,
            "node_id": self._logs_buffer.current_node_id,
            "node_name": self._logs_buffer.current_node_name,
        }

    async def log_background_greeting_speech(
        self,
        speech: "SpeechPlayback",
        text: str,
        started_at: str | None,
        stopped_at: str | None,
    ) -> None:
        if not text or self._logs_buffer is None:
            return
        event = build_user_transcription_event(
            text=text, final=True, timestamp=started_at, end_timestamp=stopped_at
        )
        event["payload"]["background_greeting_id"] = speech.id
        # Group background speech before the greeting in the transcript. Actual
        # speech times remain in the payload, including their overlap.
        await self._logs_buffer.append(
            event,
            timestamp=speech.first_output_at or speech.finished_at,
            use_current_node=False,
            use_current_turn=False,
            **{
                key: speech.log_context[key]
                for key in ("turn", "node_id", "node_name")
                if key in speech.log_context
            },
        )

    async def log_greeting(self, speech: "SpeechPlayback") -> None:
        if not speech.delivered_text or self._logs_buffer is None:
            return
        event = build_bot_text_event(
            text=speech.delivered_text,
            timestamp=speech.first_output_at,
            end_timestamp=speech.finished_at,
        )
        event["payload"].update(
            speech_id=speech.id,
            outcome=speech.outcome.value,
            interrupted=speech.outcome.value == "interrupted",
            played_ms=round(speech.played_seconds * 1000),
            timing_source=speech.timing_source,
            **{
                key: speech.log_context[key]
                for key in ("pipeline_type", "interruption_mode")
                if key in speech.log_context
            },
        )
        await self._logs_buffer.append(
            event,
            timestamp=speech.first_output_at,
            use_current_node=False,
            use_current_turn=False,
            turn=speech.log_context.get("turn"),
            node_id=speech.log_context.get("node_id"),
            node_name=speech.log_context.get("node_name"),
        )

    async def on_push_frame(self, data: FramePushed):
        """Process frames and send relevant ones to the client."""
        # Diagnostics has its own schema, filtering and buffer. Capture raw
        # facts before RTF filtering/deduplication or WebSocket delivery.
        if self._call_event_recorder is not None:
            await self._call_event_recorder.on_push_frame(data)
        frame = data.frame
        frame_direction = data.direction
        source = data.source

        # Skip already processed frames (frames can be observed multiple times).
        # ErrorFrames are accepted in either direction — push_error() emits them
        # UPSTREAM, and we still want to surface them to the UI. Upstream-only
        # transcription frames are accepted too: upstream Gemini Live emits user
        # transcripts toward the user aggregator, not downstream. Broadcast
        # transcription siblings are still handled only on the downstream copy to
        # avoid duplicate live UI messages.
        if frame.id in self._frames_seen:
            return
        # Match the bridge's conversation routing while retaining diagnostics
        # from every agent. The same observer instance is shared by all workers.
        if self._selected_visit is not None and not isinstance(
            frame, (ErrorFrame, MetricsFrame)
        ):
            worker = source.pipeline_worker
            if (
                isinstance(worker, AgentWorker)
                and worker.name != self._selected_visit()
            ):
                return
        if frame_direction != FrameDirection.DOWNSTREAM:
            is_upstream_transcription = (
                isinstance(frame, (InterimTranscriptionFrame, TranscriptionFrame))
                and frame.broadcast_sibling_id is None
            )
            is_upstream_turn_withdrawal = isinstance(
                frame,
                (
                    InterruptionFrame,
                    UserStartedSpeakingFrame,
                    UserTurnResponseCancelFrame,
                ),
            )
            if (
                not isinstance(frame, ErrorFrame)
                and not is_upstream_transcription
                and not is_upstream_turn_withdrawal
            ):
                return

        # TTSTextFrame may be observed before the output transport has applied
        # its audio clock. Match RTVIObserver: leave the frame unmarked so the
        # transport-pushed copy can be handled with playback timing already done.
        if isinstance(frame, TTSTextFrame) and not isinstance(
            source, BaseOutputTransport
        ):
            return

        self._frames_seen.add(frame.id)

        log_speculation = self._log_speculation_stage
        if isinstance(frame, frames.LLMContextFrame) and frame.speculation:
            self._spec_pending = True
            self._spec_turn = (
                self._logs_buffer.current_turn if self._logs_buffer else None
            )
            await log_speculation("llm_speculation_start", self._spec_turn)
        elif isinstance(frame, frames.UserStoppedSpeakingFrame) and self._spec_pending:
            await log_speculation("llm_speculation_commit", self._spec_turn)
            self._spec_pending = False
        elif isinstance(frame, UserTurnResponseCancelFrame) and self._spec_pending:
            await log_speculation(
                "llm_speculation_discard", self._spec_turn, wasted_calls=1
            )
            self._spec_pending = False
            self._spec_turn = None

        if isinstance(
            frame,
            (
                InterruptionFrame,
                UserStartedSpeakingFrame,
                UserTurnResponseCancelFrame,
            ),
        ):
            self._pending_llm_first_token = None

        logger.trace(f"{self} Received Frame: {frame} Direction: {frame_direction}")

        answers_current_turn = self._answers_current_turn(source)
        stage = next(
            (name for kind, name in _TURN_STAGE_FRAMES if isinstance(frame, kind)), None
        )
        if stage == "caller_stop" or (stage and answers_current_turn):
            details = {}
            if stage == "llm_request":
                details["request_id"] = frame.id
                turn = self._logs_buffer.current_turn if self._logs_buffer else None
                if turn is not None:
                    self._llm_request = (turn, frame.id)
            elif stage == "tts_first_audio":
                details["tts_context_id"] = getattr(frame, "context_id", None)
            await self.log_turn_stage(stage, **details)
        if (
            answers_current_turn
            and isinstance(frame, frames.LLMTextFrame)
            and frame.text.strip()
        ):
            self._remember_llm_first_token()
        if isinstance(frame, BotStartedSpeakingFrame):
            await self._commit_llm_first_token()
        if answers_current_turn and (
            isinstance(frame, TTSSpeakFrame)
            or (isinstance(frame, frames.AggregatedTextFrame) and frame.will_be_spoken)
        ):
            await self.log_turn_stage("first_sentence_complete")
            await self.log_turn_stage("tts_request")

        if isinstance(
            frame,
            (
                EndFrame,
                CancelFrame,
                StopFrame,
                InterruptionFrame,
                UserTurnResponseCancelFrame,
            ),
        ):
            return
        # Bot speaking state - WS only (ephemeral state signals, not persisted)
        elif isinstance(frame, BotStartedSpeakingFrame):
            await self._send_ws(
                {"type": RealtimeFeedbackType.BOT_STARTED_SPEAKING.value, "payload": {}}
            )
        elif isinstance(frame, BotStoppedSpeakingFrame):
            await self._send_ws(
                {"type": RealtimeFeedbackType.BOT_STOPPED_SPEAKING.value, "payload": {}}
            )
        # User mute state - WS only (ephemeral state signals, not persisted)
        elif isinstance(frame, UserMuteStartedFrame):
            await self._send_ws(
                {"type": RealtimeFeedbackType.USER_MUTE_STARTED.value, "payload": {}}
            )
        elif isinstance(frame, UserMuteStoppedFrame):
            await self._send_ws(
                {"type": RealtimeFeedbackType.USER_MUTE_STOPPED.value, "payload": {}}
            )
        # Handle user transcriptions (interim) - WebSocket only
        elif isinstance(frame, InterimTranscriptionFrame):
            await self._send_ws(
                build_user_transcription_event(
                    text=frame.text,
                    final=False,
                    user_id=frame.user_id,
                    timestamp=frame.timestamp,
                )
            )
        elif isinstance(frame, TranscriptionFrame):
            await self._send_ws(
                build_user_transcription_event(
                    text=frame.text,
                    final=True,
                    user_id=frame.user_id,
                    timestamp=frame.timestamp,
                )
            )
        # Handle engine-queued speech (transition/tool messages) marked for
        # log persistence. The downstream TTSTextFrame(s) from the TTS service
        # still stream to WS as normal; we persist the full utterance once here
        # to avoid word-level log entries from word-timestamp providers.
        elif isinstance(frame, TTSSpeakFrame):
            if getattr(frame, "persist_to_logs", False):
                await self.log_speech(frame.text)
        elif isinstance(frame, TTSTextFrame):
            message = build_bot_text_event(text=frame.text)

            if getattr(frame, "persist_to_logs", False):
                await self._send_message(message)
            else:
                await self._send_ws(message)
        # Handle function call in progress
        elif (
            isinstance(frame, FunctionCallInProgressFrame)
            and frame_direction == FrameDirection.DOWNSTREAM
        ):
            await self._commit_llm_first_token()
            await self._send_message(
                build_function_call_start_event(
                    function_name=frame.function_name,
                    tool_call_id=frame.tool_call_id,
                    arguments=dict(frame.arguments or {}),
                )
            )
        # Handle function call result
        elif (
            isinstance(frame, FunctionCallResultFrame)
            and frame_direction == FrameDirection.DOWNSTREAM
        ):
            await self._send_message(
                build_function_call_end_event(
                    function_name=frame.function_name,
                    tool_call_id=frame.tool_call_id,
                    result=frame.result,
                )
            )
        # Handle TTFB metrics - one event per STT / LLM / TTS measurement, tagged
        # with its stage. Unrecognised processors are dropped: an unlabelled
        # measurement is worse than a missing one.
        elif isinstance(frame, MetricsFrame):
            for metric_data in frame.data:
                saved = getattr(metric_data, "speculation_saved_s", None)
                if saved is not None:
                    await log_speculation(
                        "llm_speculation_time_saved",
                        self._spec_turn,
                        time_saved_ms=round(saved * 1000),
                    )
                    self._spec_turn = None
                if isinstance(metric_data, TTFBMetricsData):
                    kind = ttfb_kind(metric_data.processor)
                    if kind:
                        await self._send_message(
                            build_ttfb_metric_event(
                                ttfb_seconds=metric_data.value,
                                processor=metric_data.processor,
                                model=metric_data.model,
                                kind=kind,
                            )
                        )
                elif isinstance(metric_data, LLMUsageMetricsData):
                    request = self._llm_request
                    await self.log_turn_stage(
                        "llm_cache_usage",
                        once=False,
                        turn=request[0] if request else None,
                        request_id=request[1] if request else None,
                        processor=str(metric_data.processor),
                        prompt_tokens=metric_data.value.prompt_tokens,
                        completion_tokens=metric_data.value.completion_tokens,
                        cache_read_input_tokens=metric_data.value.cache_read_input_tokens,
                        cache_creation_input_tokens=metric_data.value.cache_creation_input_tokens,
                    )
        # Handle pipeline errors
        elif isinstance(frame, ErrorFrame):
            processor_name = str(frame.processor) if frame.processor else None
            is_permanent = bool(
                frame.processor is not None
                and not getattr(frame.processor, "is_usable", True)
            )
            fatal = frame.fatal or is_permanent
            extra_payload: dict[str, object] = {}
            # Surface structured fields when the underlying exception carries
            # them (e.g. google.genai APIError: code=1008, status=None,
            # message="Your project has been denied access...").
            exc = frame.exception
            log_failure(classify_error_frame(frame), fatal=fatal)

            error_text = frame.error
            if exc is not None:
                exc_type = type(exc).__name__
                extra_payload["exception_type"] = exc_type
                extra_payload["exception_message"] = describe_exception(exc)
                # A rejected handshake stringifies to just the status code; the
                # server's reason is what makes the error actionable.
                detail = response_body_detail(exc)
                if detail and detail not in error_text:
                    error_text = f"{error_text} ({detail})"
                for attr in ("code", "status", "message", "details"):
                    value = getattr(exc, attr, None)
                    if value is None or attr in extra_payload:
                        continue
                    try:
                        # Ensure the value is JSON-serializable; fall back
                        # to str() for opaque objects (e.g. raw response).
                        json.dumps(value)
                        extra_payload[attr] = value
                    except (TypeError, ValueError):
                        extra_payload[attr] = str(value)
            await self._send_message(
                build_pipeline_error_event(
                    error=error_text,
                    fatal=fatal,
                    processor=processor_name,
                    extra_payload=extra_payload or None,
                )
            )

    async def _send_ws(self, message: dict):
        """Send message via WebSocket only, handling errors gracefully."""
        if not self._ws_sender:
            return
        try:
            # Inject current node info from the logs buffer
            if self._logs_buffer and self._logs_buffer.current_node_id:
                message = {
                    **message,
                    "node_id": self._logs_buffer.current_node_id,
                    "node_name": self._logs_buffer.current_node_name,
                }
            await self._ws_sender(message)
        except Exception as e:
            logger.debug(f"Failed to send real-time feedback message: {e}")

    async def _send_message(self, message: dict):
        """Send message via WebSocket AND append to logs buffer."""
        await self._send_ws(message)
        await self._append_to_buffer(message)

    async def _append_to_buffer(
        self,
        message: dict,
        *,
        timestamp: str | None = None,
        turn: int | None = None,
    ):
        """Append message to logs buffer, handling errors gracefully."""
        if self._logs_buffer:
            try:
                await self._logs_buffer.append(message, timestamp=timestamp, turn=turn)
            except Exception as e:
                logger.error(f"Failed to append to logs buffer: {e}")


def register_turn_log_handlers(
    transcript_coordinator: "TranscriptLogCoordinator",
    user_aggregator,
    assistant_aggregator,
    latency_observer: RealtimeFeedbackObserver | None = None,
):
    """Register event handlers on aggregators to persist final turn transcripts.

    Hooks into on_user_turn_message_added and on_assistant_turn_stopped to store
    complete turn text through the turn-aware coordinator. Works for both
    WebRTC and telephony calls — independent of WebSocket availability.
    """
    if latency_observer is not None:
        transcript_coordinator.attach_latency_observer(latency_observer)

    @user_aggregator.event_handler("on_user_turn_message_added")
    async def on_user_turn_message_added(aggregator, message):
        if latency_observer is not None:
            await latency_observer.log_turn_stage("final_transcript")
        try:
            await transcript_coordinator.record_user_transcript(
                text=message.content,
                timestamp=message.timestamp,
                end_timestamp=getattr(message, "end_timestamp", None),
            )
        except Exception as e:
            logger.error(f"Failed to coordinate user turn transcript: {e}")

    @user_aggregator.event_handler("on_user_turn_stopped")
    async def on_user_turn_stopped(_aggregator, *_args):
        if latency_observer is not None:
            await latency_observer.log_turn_stage("accepted_end_of_turn")

    @assistant_aggregator.event_handler("on_assistant_turn_stopped")
    async def on_assistant_turn_stopped(aggregator, message):
        # An interrupted opening can have no delivered text. Close that empty
        # transcript slot too, so the next message cannot claim its playback turn.
        try:
            await transcript_coordinator.record_assistant_transcript(
                text=message.content or "",
                timestamp=message.timestamp,
                end_timestamp=getattr(message, "end_timestamp", None),
            )
        except Exception as e:
            logger.error(f"Failed to coordinate assistant turn transcript: {e}")
