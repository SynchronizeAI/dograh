"""What the caller was said reaches the recognizer, through the call pipeline's own layout."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import (
    AggregationType,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    SpeechBoundaryFrame,
    StartFrame,
    TTSTextFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
)
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.services.soniox.stt import SonioxSTTService
from pipecat.utils.asyncio.task_manager import TaskManager
from websockets.protocol import State

from api.services.pipecat.agent_bridge import AgentBridgeProcessor
from api.services.pipecat.greeting import GreetingController
from api.services.pipecat.pipeline_builder import build_pipeline
from api.services.pipecat.speech_playback import SpeechPlaybackTracker


@pytest.mark.asyncio
async def test_the_greeting_and_a_reply_are_sent_to_soniox():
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
    transport = SimpleNamespace(input=lambda: None, output=lambda: None)
    pipeline = build_pipeline(
        transport, stt, None, user, assistant, None, [bridge], None, None
    )
    tracker = SpeechPlaybackTracker()
    controller = GreetingController(
        tracker, lambda: context, is_screening=lambda: False
    )
    controller.bind(user)
    await pipeline.setup(
        FrameProcessorSetup(
            clock=SystemClock(),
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
    for frame in (
        LLMFullResponseStartFrame(),
        TTSTextFrame("Goodbye.", aggregated_by=AggregationType.SENTENCE),
        LLMFullResponseEndFrame(),
    ):
        await assistant.queue_frame(frame)
    await asyncio.sleep(0.2)

    sent = [call.args[0] for call in stt._websocket.send.await_args_list]
    assert [
        json.loads(m)["text"] for m in sent if isinstance(m, str) and "agent_text" in m
    ] == ["Is this a good time?", "Goodbye."]
    await pipeline.cleanup()
