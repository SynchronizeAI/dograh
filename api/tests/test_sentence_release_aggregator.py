import asyncio
from types import SimpleNamespace

import pytest
from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import (
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    StartFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.tests.mock_tts_service import MockTTSService
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.utils.text.simple_text_aggregator import SimpleTextAggregator

from api.services.configuration.registry import (
    DeepgramTTSConfiguration,
    ElevenlabsTTSConfiguration,
    InworldTTSConfiguration,
    XAITTSConfiguration,
)
from api.services.pipecat.agent_generation_processor import AgentGenerationProcessor
from api.services.pipecat.korean_sentence_aggregator import KoreanSentenceAggregator
from api.services.pipecat.service_factory import (
    _enable_korean_sentence_aggregation,
    create_tts_service,
)


@pytest.mark.parametrize(
    "configuration",
    [
        DeepgramTTSConfiguration,
        ElevenlabsTTSConfiguration,
        InworldTTSConfiguration,
        XAITTSConfiguration,
    ],
)
def test_sentence_release_configuration_is_default_off(configuration):
    config = configuration(api_key="test-key")

    assert config.sentence_release_enabled is False


def test_factory_installs_sentence_release_aggregator_for_opted_in_tts(monkeypatch):
    service = SimpleNamespace(
        _text_aggregator=SimpleTextAggregator(),
        add_text_transformer=lambda _transform: None,
    )
    configuration = SimpleNamespace(
        tts=SimpleNamespace(sentence_release_enabled=True, language="en"),
        stt=None,
        tts_fallback=None,
    )
    monkeypatch.setattr(
        "api.services.pipecat.service_factory.create_single_tts_service",
        lambda *_args, **_kwargs: service,
    )

    result = create_tts_service(configuration, audio_config=None)

    assert result is service
    assert isinstance(service._text_aggregator, KoreanSentenceAggregator)
    assert service._text_aggregator._release_early is True


@pytest.mark.asyncio
async def test_period_is_released_on_the_delta_that_carries_it():
    aggregator = KoreanSentenceAggregator(language="en", release_early=True)

    first = [item.text async for item in aggregator.aggregate("I can help ")]
    terminal = [item.text async for item in aggregator.aggregate("you.")]
    next_word = [item.text async for item in aggregator.aggregate(" What else?")]

    assert first == []
    assert terminal == ["I can help you."]
    assert next_word == ["What else?"]


@pytest.mark.asyncio
@pytest.mark.parametrize("punctuation", ["?", "!"])
async def test_question_and_exclamation_release_without_a_following_word(punctuation):
    aggregator = KoreanSentenceAggregator(language="en", release_early=True)

    released = [item.text async for item in aggregator.aggregate(f"Ready{punctuation}")]

    assert released == [f"Ready{punctuation}"]


@pytest.mark.asyncio
async def test_same_chunk_punctuation_and_quote_cluster_stays_together():
    aggregator = KoreanSentenceAggregator(language="en", release_early=True)

    released = [item.text async for item in aggregator.aggregate('Ready?!" next')]

    assert released == ['Ready?!"']


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first_delta", "last_delta"),
    [
        ("Ask Dr.", " Smith to call."),
        ("Drive to St.", " Louis today."),
        ("A.", " Smith called."),
        ("Meet at 9 a.m.", " tomorrow."),
    ],
)
async def test_abbreviations_and_initials_wait_for_real_sentence_boundary(
    first_delta, last_delta
):
    aggregator = KoreanSentenceAggregator(language="en", release_early=True)

    assert [item.text async for item in aggregator.aggregate(first_delta)] == []
    released = [item.text async for item in aggregator.aggregate(last_delta)]

    assert released == [first_delta + last_delta]


@pytest.mark.asyncio
@pytest.mark.parametrize("number", ["$29.95", "3.5"])
async def test_decimal_periods_do_not_split_the_sentence(number):
    aggregator = KoreanSentenceAggregator(language="en", release_early=True)

    assert [
        item.text async for item in aggregator.aggregate(f"The value is {number}")
    ] == []
    released = [item.text async for item in aggregator.aggregate(" today.")]

    assert released == [f"The value is {number} today."]


@pytest.mark.asyncio
async def test_default_off_keeps_pipecat_lookahead():
    aggregator = KoreanSentenceAggregator(language="en")

    assert [item.text async for item in aggregator.aggregate("Hello.")] == []
    assert [item.text async for item in aggregator.aggregate(" ")] == []
    released = [item.text async for item in aggregator.aggregate(" Next")]

    assert released == ["Hello."]


@pytest.mark.asyncio
async def test_pipeline_issues_first_tts_request_on_terminal_punctuation_delta():
    tts = MockTTSService(
        mock_audio_duration_ms=1,
        frame_delay=0,
        pause_frame_processing=False,
    )
    _enable_korean_sentence_aggregation(tts, "en", release_early=True)
    requests = []

    @tts.event_handler("on_tts_request")
    async def on_tts_request(_service, _context_id, text):
        requests.append(text)

    pipeline = Pipeline(
        [
            AgentGenerationProcessor(
                sentence_release_enabled=True,
                sentence_release_language="en",
            ),
            tts,
        ]
    )
    await pipeline.setup(
        FrameProcessorSetup(
            clock=SystemClock(),
            task_manager=TaskManager(),
            pipeline_worker=SimpleNamespace(app_resources={}, worker_runner=None),
        )
    )
    await pipeline.queue_frame(StartFrame())
    await pipeline.queue_frame(LLMFullResponseStartFrame())
    await pipeline.queue_frame(LLMTextFrame("The first answer ends here."))
    async with asyncio.timeout(2):
        while not requests:
            await asyncio.sleep(0.005)

    assert requests == ["The first answer ends here."]
    await pipeline.queue_frame(LLMTextFrame(" The next answer."))
    await pipeline.queue_frame(LLMFullResponseEndFrame())
    async with asyncio.timeout(2):
        while len(requests) < 2:
            await asyncio.sleep(0.005)
    await pipeline.cleanup()
