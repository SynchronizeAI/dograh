"""Acknowledge long caller monologues with a short backchannel.

pipecat has no backchannel support: a caller who explains a situation or vents
for half a minute hears nothing until they stop, which reads as indifference
on the phone. This processor watches the caller's voice activity, and when one
monologue runs long it queues a single short acknowledgment through the call's
own speech lane, so the caller hears the agent is still listening. The
acknowledgment is queued outside the LLM context: it is not a turn, and it
must not split the caller's monologue in the conversation the model sees.
"""

import asyncio
import random
from collections.abc import Awaitable, Callable

from loguru import logger

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

# One quiet syllable per language; anything longer stops being a backchannel
# and starts competing with the caller for the floor.
PHRASES = {
    "ko": ["네."],
    "en": ["mm-hmm."],
}

DEFAULT_THRESHOLD_SECS = 8.0
DEFAULT_FIRE_DELAY_SECS = 0.35
DEFAULT_GAP_RESET_SECS = 2.0


def language_key(language: str | None) -> str:
    return (language or "").split("-")[0].split("_")[0].lower()


class BackchannelMonitorProcessor(FrameProcessor):
    """Queue one short acknowledgment when a caller monologue runs long.

    Passive in the frame stream: every frame passes through untouched. Voice
    activity is measured from VAD frames; micro-pauses inside a monologue do
    not reset the clock, a committed turn end does. Whether speech may start
    comes from the call's own speech trackers through ``speech_busy``, so a
    response already in flight suppresses the acknowledgment instead of
    overlapping it.
    """

    def __init__(
        self,
        *,
        speak: Callable[[str], Awaitable[None]],
        speech_busy: Callable[[], bool],
        language: str | None = None,
        threshold_secs: float = DEFAULT_THRESHOLD_SECS,
        fire_delay_secs: float = DEFAULT_FIRE_DELAY_SECS,
        gap_reset_secs: float = DEFAULT_GAP_RESET_SECS,
        clock: Callable[[], float] | None = None,
    ):
        super().__init__()
        self._speak = speak
        self._speech_busy = speech_busy
        self._phrases = PHRASES.get(language_key(language), [])
        self._threshold = threshold_secs
        self._fire_delay = fire_delay_secs
        self._gap_reset = gap_reset_secs
        self._voice_time = 0.0
        self._speaking_since: float | None = None
        self._voice_ended_at: float | None = None
        self._fire_task: asyncio.Task | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._clock = clock or self._loop_time

    def _loop_time(self) -> float:
        if self._loop is None:
            self._loop = asyncio.get_running_loop()
        return self._loop.time()

    @property
    def phrase(self) -> str | None:
        return self._phrases[0] if self._phrases else None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM:
            self._observe(frame)
        await self.push_frame(frame, direction)

    def _observe(self, frame: Frame) -> None:
        now = self._clock()
        if isinstance(frame, VADUserStartedSpeakingFrame):
            if (
                self._voice_ended_at is not None
                and now - self._voice_ended_at > self._gap_reset
            ):
                self._reset()
            if self._speaking_since is None:
                self._speaking_since = now
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            if self._speaking_since is not None:
                self._voice_time += now - self._speaking_since
                self._speaking_since = None
            self._voice_ended_at = now
            self._maybe_schedule()
        elif isinstance(frame, UserStoppedSpeakingFrame):
            # A committed turn means a reply is coming; the monologue is over
            # even if the reply ends up short.
            self._reset()
        elif isinstance(frame, (EndFrame, CancelFrame)):
            self._cancel_pending()

    def _reset(self) -> None:
        self._voice_time = 0.0
        self._cancel_pending()

    def _cancel_pending(self) -> None:
        if self._fire_task is not None and not self._fire_task.done():
            self._fire_task.cancel()
        self._fire_task = None

    def _maybe_schedule(self) -> None:
        if (
            not self._phrases
            or self._voice_time < self._threshold
            or self._fire_task is not None
        ):
            return
        self._fire_task = asyncio.create_task(self._fire_after_delay())

    async def _fire_after_delay(self) -> None:
        try:
            # The pause this was scheduled on may still be a micro-pause: only
            # fire if the caller has not started up again inside it.
            await asyncio.sleep(self._fire_delay)
            if self._speaking_since is not None or self._voice_time < self._threshold:
                return
            if self._speech_busy():
                return
            # Firing spends the accumulated monologue, so the next
            # acknowledgment takes another full stretch of listening.
            self._voice_time = 0.0
            await self._speak(random.choice(self._phrases))
        except asyncio.CancelledError:
            pass
        except Exception:  # noqa: BLE001 - a lost acknowledgment must not hurt the call
            logger.exception("Backchannel delivery failed")
        finally:
            self._fire_task = None
