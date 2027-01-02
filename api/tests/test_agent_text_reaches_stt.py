"""What the caller was said reaches the recognizer, through the call pipeline's own layout."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pipecat.bus.messages import BusFrameMessage
from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import (
    AggregationType,
    InterruptionFrame,
    LLMFullResponseStartFrame,
    SpeechBoundaryFrame,
    StartFrame,
    TTSTextFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.soniox.stt import SonioxSTTService
from pipecat.tests.mock_transport import MockOutputTransport
from pipecat.transports.base_transport import TransportParams
from pipecat.utils.asyncio.task_manager import TaskManager
from websockets.protocol import State

from api.services.pipecat.agent_bridge import AgentBridgeProcessor
from api.services.pipecat.greeting import GreetingController
from api.services.pipecat.pipeline_builder import build_pipeline
from api.services.pipecat.speech_playback import SpeechPlaybackTracker


@pytest.mark.asyncio
async def test_soniox_is_sent_the_greeting_and_a_reply_as_far_as_it_was_played():
    stt = SonioxSTTService(api_key="disposable", sample_rate=16000)
    stt._connect = AsyncMock()
    stt._disconnect = AsyncMock()
    stt._websocket = AsyncMock(state=State.OPEN)
    context = LLMContext()
    user, assistant = LLMContextAggregatorPair(context)
    bridge = AgentBridgeProcessor(
        bus=AsyncMock(),
        worker_name="call",
        selected_visit=lambda: "agent",
        allow_inference=lambda: True,
    )
    output = MockOutputTransport(TransportParams())
    transport = SimpleNamespace(input=lambda: None, output=lambda: output)
    pipeline = build_pipeline(
        transport, stt, None, user, assistant, None, [bridge], None, None
    )
    tracker = SpeechPlaybackTracker()
    controller = GreetingController(
        tracker, lambda: context, is_screening=lambda: False
    )
    controller.bind(user)
    clock = SystemClock()
    clock.start()
    await pipeline.setup(
        FrameProcessorSetup(
            clock=clock,
            task_manager=TaskManager(),
            pipeline_worker=SimpleNamespace(app_resources={}, worker_runner=None),
        )
    )
    await pipeline.queue_frame(StartFrame())
    await asyncio.sleep(0.1)

    greeting = tracker.create(greeting=True)
    greeting.text = "Is this a good time?"
    tracker.after_output(None, SpeechBoundaryFrame(greeting.id, beginning=True))
    tracker.note_output()
    tracker.after_output(None, SpeechBoundaryFrame(greeting.id, beginning=False))
    await controller.flush()
    await asyncio.sleep(0.1)

    async def from_agent(frame):
        # The agent's worker speaks to the call through the bus.
        await bridge.on_bus_message(
            BusFrameMessage(
                source="agent",
                target="call",
                frame=frame,
                direction=FrameDirection.DOWNSTREAM,
            )
        )

    def word(text, pts):
        frame = TTSTextFrame(text, aggregated_by=AggregationType.WORD)
        frame.pts = pts
        return frame

    await from_agent(LLMFullResponseStartFrame())
    await from_agent(word("We", 1))
    await from_agent(word("open", 2))
    # An hour ahead: the caller cuts in before it plays.
    await from_agent(word("tomorrow.", 3_600_000_000_000))
    await asyncio.sleep(0.2)
    await pipeline.queue_frame(InterruptionFrame())
    await asyncio.sleep(0.2)

    sent = [call.args[0] for call in stt._websocket.send.await_args_list]
    assert [
        json.loads(m)["text"] for m in sent if isinstance(m, str) and "agent_text" in m
    ] == ["Is this a good time?", "We open"]
    await pipeline.cleanup()
