"""The backchannel monitor acknowledges long monologues, never short ones."""

import asyncio
from types import SimpleNamespace

import pytest
from pipecat.frames.frames import (
    EndFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from api.services.pipecat.backchannel_monitor import (
    BackchannelMonitorProcessor,
    language_key,
)
from api.services.workflow.pipecat_engine_context_composer import (
    compose_system_prompt_for_node,
)


class Harness:
    """Drives frames with a hand-controlled clock and records speech requests."""

    def __init__(self, *, language="ko", busy=False, threshold=8.0, fire_delay=0.02):
        self.now = 1000.0
        self.spoken = []
        self.busy = busy

        async def speak(text):
            self.spoken.append(text)

        self.processor = BackchannelMonitorProcessor(
            speak=speak,
            speech_busy=lambda: self.busy,
            language=language,
            threshold_secs=threshold,
            fire_delay_secs=fire_delay,
            clock=lambda: self.now,
        )
        self.pushed = []

        async def capture(frame, direction):
            self.pushed.append(frame)

        self.processor.push_frame = capture

    async def feed(self, frame):
        await self.processor.process_frame(frame, FrameDirection.DOWNSTREAM)

    async def speak_for(self, seconds, *, pause=0.5):
        """One voice segment followed by a micro-pause."""
        await self.feed(VADUserStartedSpeakingFrame())
        self.now += seconds
        await self.feed(VADUserStoppedSpeakingFrame())
        self.now += pause

    async def settle(self):
        await asyncio.sleep(0.06)


class TestTrigger:
    async def test_every_frame_passes_through_untouched(self):
        harness = Harness()
        frame = VADUserStartedSpeakingFrame()
        await harness.feed(frame)
        assert harness.pushed == [frame]

    async def test_short_speech_never_fires(self):
        harness = Harness()
        await harness.speak_for(5.0)
        await harness.settle()
        assert harness.spoken == []

    async def test_long_monologue_pause_fires_once(self):
        harness = Harness()
        await harness.speak_for(9.0)
        await harness.settle()
        assert harness.spoken == ["네."]

    async def test_micro_pauses_inside_a_monologue_count_toward_it(self):
        harness = Harness()
        await harness.speak_for(4.0, pause=0.4)
        await harness.speak_for(5.0)
        await harness.settle()
        assert harness.spoken == ["네."]

    async def test_long_gap_starts_a_new_monologue(self):
        harness = Harness()
        await harness.speak_for(6.0, pause=3.0)
        await harness.speak_for(5.0)
        await harness.settle()
        assert harness.spoken == []

    async def test_caller_resuming_inside_the_pause_cancels(self):
        harness = Harness()
        await harness.feed(VADUserStartedSpeakingFrame())
        harness.now += 9.0
        await harness.feed(VADUserStoppedSpeakingFrame())
        harness.now += 0.01
        await harness.feed(VADUserStartedSpeakingFrame())
        await harness.settle()
        assert harness.spoken == []

    async def test_committed_turn_end_cancels_the_pending_fire(self):
        harness = Harness()
        await harness.speak_for(9.0, pause=0.005)
        await harness.feed(UserStoppedSpeakingFrame())
        await harness.settle()
        assert harness.spoken == []

    async def test_busy_speech_lane_suppresses(self):
        harness = Harness()
        harness.busy = True
        await harness.speak_for(9.0)
        await harness.settle()
        assert harness.spoken == []

    async def test_firing_spends_the_accumulated_monologue(self):
        harness = Harness()
        await harness.speak_for(9.0)
        await harness.settle()
        assert harness.spoken == ["네."]
        # A short follow-up does not re-fire: listening starts over.
        await harness.speak_for(5.0)
        await harness.settle()
        assert harness.spoken == ["네."]
        await harness.speak_for(4.0)
        await harness.settle()
        assert harness.spoken == ["네.", "네."]

    async def test_end_frame_cancels_a_pending_fire(self):
        harness = Harness()
        await harness.speak_for(9.0, pause=0.0)
        await harness.feed(EndFrame())
        await harness.settle()
        assert harness.spoken == []


class TestLanguages:
    async def test_english_phrase(self):
        harness = Harness(language="en")
        await harness.speak_for(9.0)
        await harness.settle()
        assert harness.spoken == ["mm-hmm."]

    async def test_unknown_language_never_fires(self):
        harness = Harness(language="fr")
        await harness.speak_for(30.0)
        await harness.settle()
        assert harness.spoken == []

    async def test_no_language_never_fires(self):
        harness = Harness(language=None)
        await harness.speak_for(30.0)
        await harness.settle()
        assert harness.spoken == []

    def test_region_tags_resolve_to_the_base_language(self):
        assert language_key("ko-KR") == "ko"
        assert language_key("en_US") == "en"
        assert language_key(None) == ""


@pytest.mark.parametrize(
    ("language", "said"), [("ko-KR", "네."), ("en", "mm-hmm."), ("fr", None)]
)
async def test_the_model_is_told_what_the_call_itself_says(language, said):
    assert Harness(language=language).processor.phrase == said

    node = SimpleNamespace(prompt="Take the message.", add_global_prompt=False)
    text = compose_system_prompt_for_node(
        node=node,
        workflow=SimpleNamespace(global_node_id=None),
        format_prompt=lambda prompt: prompt,
        has_recordings=False,
        acknowledgment=said,
    ).text

    assert text.startswith("Take the message.")
    assert (f'says "{said}" to them' in text) if said else text == node.prompt
