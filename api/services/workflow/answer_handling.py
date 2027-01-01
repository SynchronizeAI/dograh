"""Engine actions for the answer supervisor; no pipeline policy in Pipecat."""

import asyncio
from asyncio import wait_for
from contextlib import suppress
from copy import deepcopy
from typing import TYPE_CHECKING

from loguru import logger
from pipecat.processors.aggregators.llm_context import LLMContext

from api.enums import AnswerAction
from api.schemas.answer_supervisor import AnswerMessage
from api.services.pipecat.speech_playback import PlaybackOutcome

if TYPE_CHECKING:
    from api.services.workflow.pipecat_engine import PipecatEngine

ANSWER_TERMINAL_REASONS = (
    "machine_timeout",
    "voicemail_no_message",
    "ivr_detected",
    "screening_timeout",
    "screening_limit",
    "screening_message_missing",
    "answer_message_failed",
    "opening_notice_failed",
)

OPENING_FIRST_AUDIO_SECONDS = 5  # then the playback's own deadline bounds it
OPENING_TALKOVER_RETRIES = 2


def opening_notice_unplayed(context: dict | None) -> bool:
    """The AI/recording notice never played ("pending": the call ended first)."""
    return (context or {}).get("opening_notice") in ("pending", "failed")


def recording_refused(context: dict | None) -> bool:
    """The call reached its refusal end: only the closing sentence goes to a model."""
    return (context or {}).get("recording_refused") is True


async def _speak(
    engine: "PipecatEngine",
    message: AnswerMessage,
    *,
    mute_user: bool = True,
    append_to_context: bool = True,
) -> bool:
    """Use the existing org-scoped recording fetcher and transport playback tracker."""
    if not message.configured:
        return False
    append_to_context = append_to_context and not (
        message.recording_pk or message.recording_id
    )
    try:
        speech = await engine.queue_speech(
            **(
                {"recording_pk": message.recording_pk}
                if message.recording_pk
                else (
                    {"recording_id": message.recording_id}
                    if message.recording_id
                    else {"text": engine._format_prompt(message.text)}
                )
            ),
            mute_user=mute_user,
            append_to_context=append_to_context,
            persist_to_logs=not append_to_context,
        )
        return await speech.wait()
    except Exception:
        logger.exception("Answer-handling speech failed")
        return False


async def _speak_screening(engine: "PipecatEngine", supervisor) -> bool:
    """Play the screener's reply until it finishes or a human takes over."""

    async def accept_human():
        while True:
            verdict = await supervisor.wait_for_human()
            if supervisor.commit(verdict):
                return

    playback = asyncio.create_task(
        _speak(
            engine,
            supervisor.config.screening_message,
            mute_user=False,
            append_to_context=False,
        )
    )
    human = asyncio.create_task(accept_human())
    try:
        done, _ = await asyncio.wait(
            (playback, human), return_when=asyncio.FIRST_COMPLETED
        )
        if playback in done:
            return await playback
        await human
        # Stop preparation before interrupting so a pending recording fetch
        # cannot queue the screening reply after the human's greeting.
        playback.cancel()
        await asyncio.gather(playback, return_exceptions=True)
        return await engine.interrupt_screening_reply()
    finally:
        for task in (playback, human):
            task.cancel()
        await asyncio.gather(playback, human, return_exceptions=True)


async def _play_opening(engine, supervisor, *, provisional, context=None, replay=False):
    """Play the opening (it carries the AI and recording notice); when it is not
    heard, play the configured recording (no TTS); when that fails too, end the call."""
    speech = None
    heard = False
    talkover_state = 0
    if provisional and supervisor.config.listening_window_ms:
        with suppress(TimeoutError):
            async with asyncio.timeout(
                supervisor.config.machine_utterance_cap_ms / 1000
            ):
                await engine.opening.quiet.wait()
    try:
        for attempt in range(OPENING_TALKOVER_RETRIES + 1):
            result = await engine.queue_node_opening(
                node_id=engine.active_agent.workflow.start_node_id,
                previous_node_id=None,
                generate_if_no_greeting=True,
                wait_for_playback=False,
                mute_user=False,
                opening_context=context,
                fallback_on_greeting_failure=False,
            )
            if speech := result.playback:
                await wait_for(speech.first_output.wait(), OPENING_FIRST_AUDIO_SECONDS)
                await speech.wait()
            heard = (
                result.action in ("greeting", "llm")
                and speech
                and speech.outcome
                in (PlaybackOutcome.PLAYED, PlaybackOutcome.INTERRUPTED)
                and (speech.outcome is PlaybackOutcome.PLAYED or speech.has_output)
            )
            if heard or not (
                replay
                and speech is not None
                and speech.outcome is PlaybackOutcome.INTERRUPTED
                and not speech.has_output
                and engine.greeting.awaiting_turn
            ):
                break
            if attempt < OPENING_TALKOVER_RETRIES:
                try:
                    async with asyncio.timeout(
                        supervisor.config.human_utterance_max_ms / 1000
                    ):
                        talkover_state |= await engine.greeting.wait_for_turn()
                except TimeoutError:
                    talkover_state = 2
                    break
            else:
                talkover_state = 2
    except TimeoutError:
        logger.warning("Supervised opening was not audible in time")
    except Exception as error:  # noqa: BLE001
        logger.warning("Supervised opening failed ({})", type(error).__name__)
    notice = "played"
    if not heard:
        talkover_state = 2 if talkover_state == 1 else talkover_state
        notice = "failed"
        fixed = supervisor.config.opening_notice.model_copy(update={"text": ""})
        fallback_safe = True
        try:
            if speech:
                speech.finish(PlaybackOutcome.TIMED_OUT)  # no-op once resolved
                if not engine.is_call_disposed():
                    # A late opening must not be heard after the notice.
                    try:
                        fallback_safe = await engine.interrupt_screening_reply()
                    except Exception as error:  # noqa: BLE001
                        logger.warning(
                            "Could not stop late opening ({})", type(error).__name__
                        )
                        fallback_safe = False
            if fallback_safe and await _speak(engine, fixed):
                notice = "fallback"
        except Exception as error:  # noqa: BLE001
            logger.warning("Opening notice fallback failed ({})", type(error).__name__)
    engine.record_context({"opening_notice": notice})
    if notice == "failed":
        await engine.end_call_with_reason(
            "opening_notice_failed", abort_immediately=True
        )
        return None, talkover_state
    engine.opening.greeted.set()
    if provisional:
        supervisor.opening_finished()
    return (speech if heard else None), talkover_state


async def _handle_answer(engine: "PipecatEngine", supervisor) -> AnswerAction | None:
    rearms = 0
    opening = None
    speech = None
    screening = False
    try:
        while not engine.is_call_disposed():
            verdict = await supervisor.wait_for_verdict()
            if verdict.action == AnswerAction.CANCELLED:
                return verdict.action
            if not supervisor.commit(verdict):
                continue
            engine._gathered_context.setdefault("answer_supervisor", []).append(
                {
                    **verdict.diagnostics,
                    "action": verdict.action.value,
                    "reason": verdict.reason,
                    "subtype": verdict.subtype.value if verdict.subtype else None,
                    "screening_rearms": rearms,
                }
            )
            if verdict.action == AnswerAction.START_OPENING:
                # Do not expose later unclassified speech (or workflow tools)
                # to the provisional opening's generation.
                context = LLMContext(messages=deepcopy(engine.context.messages))
                opening = asyncio.create_task(
                    _play_opening(engine, supervisor, provisional=True, context=context)
                )
                continue
            if opening is not None:
                # Wait for completion or interruption before changing playback.
                speech, talkover_state = await opening
                if engine.is_call_disposed():
                    return  # an unheard opening ended the call; keep its disposition
            if verdict.action == AnswerAction.RELEASE:
                if opening is None:
                    replay = (
                        not (engine._is_realtime or screening)
                        and engine._call_context_vars.get("direction") != "inbound"
                        and getattr(supervisor, "config", None) is not None
                        and supervisor.config.listening_window_ms
                        and verdict.reason == "caller_turn"
                        and verdict.diagnostics.get("turn_index") == 1
                        and len(verdict.diagnostics.get("transcript", "").split()) > 1
                    )
                    speech, talkover_state = await _play_opening(
                        engine, supervisor, provisional=False, replay=replay
                    )
                interrupted = talkover_state == 1 or (
                    talkover_state != 2
                    and speech is not None
                    and speech.outcome is PlaybackOutcome.INTERRUPTED
                )
                # Only cascade greetings install the temporary turn strategy.
                # Realtime caller turns are already committed before the verdict.
                if interrupted and not engine._is_realtime and talkover_state != 1:
                    interrupted = await engine.greeting.wait_for_turn()
                if not await engine.wait_for_generation_ready():
                    return
                # Commit queued caller speech before opening the inference gate.
                if not await engine.drain_call_pipeline():
                    await engine.end_call_with_reason(
                        "answer_message_failed", abort_immediately=True
                    )
                    return
                if talkover_state != 2:
                    if not engine._is_realtime and engine.greeting.awaiting_turn:
                        interrupted = await engine.greeting.wait_for_turn()
                    interrupted = interrupted or engine.greeting.has_completed_turn
                supervisor.release()
                engine.call_monitor.activate(waiting_for_user=True)
                # A pickup after screening is a new human turn. If an opening
                # already ran, answer that turn instead of waiting for another.
                if interrupted or (screening and opening is not None):
                    engine.expect_response()
                    await engine.active_agent.run_llm(engine.context)
                return

            if verdict.action == AnswerAction.WAIT_FOR_SCREENING:
                screening = True
                supervisor.begin_screening_wait()
                continue
            if verdict.action == AnswerAction.SCREEN_THEN_REARM:
                if rearms >= supervisor.config.max_screening_rearms:
                    reason = "screening_limit"
                elif not supervisor.config.screening_message.configured:
                    reason = "screening_message_missing"
                else:
                    screening = True
                    supervisor.begin_screening_wait(start_timeout=False)
                    if await _speak_screening(engine, supervisor):
                        rearms += 1
                        supervisor.start_screening_timeout()
                        continue
                    reason = "answer_message_failed"
            elif verdict.action == AnswerAction.LEAVE_MESSAGE:
                played = await _speak(engine, supervisor.config.voicemail_message)
                reason = "voicemail_detected" if played else "answer_message_failed"
            else:
                reason = {
                    "voicemail": "voicemail_detected",
                    "no_message": "voicemail_no_message",
                    "ivr": "ivr_detected",
                }.get(verdict.reason, verdict.reason)
            engine.set_call_disposition(reason)
            await engine.end_call_with_reason(reason, abort_immediately=True)
            return
    finally:
        if opening is not None:
            opening.cancel()
            await asyncio.gather(opening, return_exceptions=True)


async def handle_answer(
    engine: "PipecatEngine",
    supervisor,
):
    """Cancel pending inference/playback as soon as the pipeline ends."""
    actions = asyncio.create_task(_handle_answer(engine, supervisor))
    disconnected = asyncio.create_task(supervisor.wait_closed())
    cancelled = False
    try:
        done, _ = await asyncio.wait(
            (actions, disconnected), return_when=asyncio.FIRST_COMPLETED
        )
        if actions in done:
            cancelled = await actions == AnswerAction.CANCELLED
    finally:
        interrupted = not actions.done()
        for task in (actions, disconnected):
            task.cancel()
        await asyncio.gather(actions, disconnected, return_exceptions=True)
        if interrupted or cancelled:
            engine.speech_playback.cancel_all()
