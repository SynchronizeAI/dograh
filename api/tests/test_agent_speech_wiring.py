"""What a call's agent worker leaves as it was built: the prompt and the splitter."""

import asyncio

import pytest
from pipecat.adapters.tts.services.inworld_adapter import InworldExpressionAdapter
from pipecat.frames.frames import EndFrame, LLMUpdateSettingsFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.filters.spoken_text_processor import SpokenTextProcessor
from pipecat.services.settings import LLMSettings
from pipecat.tests.mock_tts_service import MockTTSService
from pipecat.workers.runner import WorkerRunner

from api.services.pipecat.korean_sentence_aggregator import KoreanSentenceAggregator
from api.services.pipecat.pipeline_builder import (
    build_agent_generation_pipeline,
    create_agent_worker,
)
from api.services.pipecat.service_factory import (
    DograhAnthropicLLMService,
    _enable_sentence_aggregation,
)


class ExpressiveVoice(MockTTSService):
    """A voice that can perform expression tags, as Inworld TTS-2 can."""

    expression_adapter_class = InworldExpressionAdapter


@pytest.mark.asyncio
async def test_agent_worker_keeps_the_prompt_and_the_korean_splitter():
    llm = DograhAnthropicLLMService(api_key="unused")
    tts = ExpressiveVoice()
    _enable_sentence_aggregation(tts, "ko")
    built = create_agent_worker(
        Pipeline([SpokenTextProcessor()]), name="visit", call_worker_name="call"
    )
    worker = PipelineWorker(
        build_agent_generation_pipeline(llm, tts, SpokenTextProcessor()),
        params=built._params,
        enable_rtvi=False,
    )
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)

    async def drive():
        prompt = LLMSettings(system_instruction="The prompt as written.")
        await worker.queue_frame(LLMUpdateSettingsFrame(delta=prompt))
        await worker.queue_frame(EndFrame())

    await asyncio.wait_for(asyncio.gather(runner.run(), drive()), timeout=10)

    assert llm._settings.system_instruction == "The prompt as written."
    assert isinstance(tts._text_aggregator, KoreanSentenceAggregator)
