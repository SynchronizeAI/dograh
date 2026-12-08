"""Flux protocol events through Dograh's real call/agent pipeline assembly.

Only the Flux socket is stubbed. LLM and TTS use Pipecat's in-process fakes;
turn aggregation, the worker bus, speculation gates and tool runners are real.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from pipecat.frames.frames import FunctionCallResultFrame, LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.services.deepgram.flux.stt import DeepgramFluxSTTService
from pipecat.tests import MockLLMService, MockTTSService

from api.schemas.llm_fallback import NoOutputCondition
from api.services.configuration.registry import DeepgramSTTConfiguration
from api.services.pipecat.agent_bridge import AgentBridgeProcessor
from api.services.pipecat.audio_config import AudioConfig
from api.services.pipecat.fallback_llm import FallbackLLMProcessor, FallbackRoute
from api.services.pipecat.pipeline_builder import (
    build_agent_generation_pipeline,
    build_pipeline,
    create_agent_worker,
    create_pipeline_task,
)
from api.services.pipecat.run_pipeline import _create_non_realtime_user_turn_strategies
from api.services.pipecat.service_factory import create_stt_service
from api.services.pipecat.worker_runner import (
    create_worker_runner,
    wait_for_pipeline_worker_started,
)


class Probe(FrameProcessor):
    def __init__(self):
        super().__init__(enable_direct_mode=True)
        self.frames = []

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        self.frames.append(frame)
        await self.push_frame(frame, direction)


async def wait_until(predicate):
    async with asyncio.timeout(3):
        while not predicate():
            await asyncio.sleep(0.01)


@pytest_asyncio.fixture(params=[False, True], ids=["standalone", "fallback"])
async def eager_pipeline(request, monkeypatch):
    monkeypatch.setattr(DeepgramFluxSTTService, "_connect", AsyncMock())
    monkeypatch.setattr(DeepgramFluxSTTService, "_disconnect", AsyncMock())
    config = SimpleNamespace(
        stt=DeepgramSTTConfiguration(
            api_key="test-key",
            model="flux-general-en",
            enable_eager_end_of_turn=True,
            eager_eot_threshold=0.4,
        )
    )
    audio = AudioConfig(transport_in_sample_rate=16000, transport_out_sample_rate=16000)
    stt = create_stt_service(config, audio)
    primary = MockLLMService(chunk_delay=0, enable_direct_mode=request.param)
    llm = primary
    if request.param:
        llm = FallbackLLMProcessor(
            primary,
            routes=[
                FallbackRoute(
                    NoOutputCondition(after_ms=1200),
                    MockLLMService(chunk_delay=0, enable_direct_mode=True),
                )
            ],
        )
    spoken = []
    tts = MockTTSService(
        mock_audio_duration_ms=20,
        frame_delay=0,
        pause_frame_processing=False,
    )
    original_tts = tts.run_tts

    async def synthesize(text, context_id):
        spoken.append(text)
        async for frame in original_tts(text, context_id):
            yield frame

    monkeypatch.setattr(tts, "run_tts", synthesize)
    context = LLMContext()
    user, assistant = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            user_turn_strategies=_create_non_realtime_user_turn_strategies(
                {},
                uses_external_turns=True,
                track_eager_user_turns=True,
            ),
            user_idle_timeout=0,
        ),
    )
    runner = create_worker_runner()
    monitor, output = Probe(), Probe()
    transport = SimpleNamespace(input=lambda: Probe(), output=lambda: output)
    bridge = AgentBridgeProcessor(
        bus=runner.bus,
        worker_name="eager-call",
        selected_visit=lambda: "eager-agent",
        allow_inference=lambda: True,
    )
    call_pipeline = build_pipeline(
        transport,
        stt,
        None,
        user,
        assistant,
        monitor,
        [bridge],
        None,
        None,
    )
    call = create_pipeline_task(
        call_pipeline,
        workflow_run_id=1,
        audio_config=audio,
        name="eager-call",
    )
    child = create_agent_worker(
        build_agent_generation_pipeline(llm, tts, Probe()),
        "eager-agent",
        audio,
        call_worker_name=call.name,
    )
    await runner.add_workers(call)
    running = asyncio.create_task(runner.run())
    try:
        await wait_for_pipeline_worker_started(call, run_task=running)
        await call.add_workers(child)
        await wait_for_pipeline_worker_started(child, run_task=running)
        await call.activate_worker(child.name)
        await wait_until(lambda: child.active)

        async def event(name, text=""):
            await stt._handle_message(
                {"type": "TurnInfo", "event": name, "transcript": text}
            )
            # Drain the turn-start interruption before replaying the next
            # provider event, as in Pipecat's eager strategy tests.
            await asyncio.sleep(0.05)

        yield SimpleNamespace(
            primary=primary,
            llm=llm,
            spoken=spoken,
            event=event,
            requests=lambda: [
                f for f in monitor.frames if isinstance(f, LLMContextFrame)
            ],
        )
    finally:
        await runner.cancel()
        await asyncio.wait_for(running, 5)


@pytest.mark.parametrize("withdrawal", ["TurnResumed", "different transcript"])
async def test_withdrawn_flux_guess_never_reaches_tts(eager_pipeline, withdrawal):
    h = eager_pipeline
    h.primary.set_mock_steps(
        [
            MockLLMService.create_text_chunks("Wrong guess."),
            MockLLMService.create_text_chunks("Correct answer."),
        ]
    )
    await h.event("StartOfTurn", "Book")
    await h.event("EagerEndOfTurn", "Book a flight")
    await wait_until(lambda: h.primary.get_current_step() == 1)
    await asyncio.sleep(0.05)
    assert h.spoken == []
    if withdrawal == "TurnResumed":
        await h.event("TurnResumed")
    await h.event("EndOfTurn", "Book a hotel instead")
    await wait_until(lambda: bool(h.spoken))
    assert h.spoken == ["Correct answer."]
    assert [f.speculation for f in h.requests()] == [True, False]


@pytest.mark.parametrize("withdrawal", ["TurnResumed", "different transcript"])
async def test_withdrawn_flux_tool_guess_never_runs_handler(eager_pipeline, withdrawal):
    h = eager_pipeline
    h.primary.set_mock_steps(
        [
            MockLLMService.create_function_call_chunks("book", {}),
            MockLLMService.create_text_chunks("Correct answer."),
        ]
    )
    handler = AsyncMock()
    h.llm.register_function("book", handler)
    await h.event("StartOfTurn", "Book")
    await h.event("EagerEndOfTurn", "Book a flight")
    await wait_until(lambda: h.primary.get_current_step() == 1)
    await asyncio.sleep(0.05)
    handler.assert_not_awaited()
    assert h.spoken == []
    if withdrawal == "TurnResumed":
        await h.event("TurnResumed")
    await h.event("EndOfTurn", "Book a hotel instead")
    await wait_until(lambda: bool(h.spoken))
    handler.assert_not_awaited()
    assert h.spoken == ["Correct answer."]
    assert [f.speculation for f in h.requests()] == [True, False]


async def test_confirmed_flux_guess_releases_once(eager_pipeline):
    h = eager_pipeline
    h.primary.set_mock_steps([MockLLMService.create_text_chunks("Prepared answer.")])
    await h.event("StartOfTurn", "Book")
    await h.event("EagerEndOfTurn", "Book a flight")
    await wait_until(lambda: h.primary.get_current_step() == 1)
    await asyncio.sleep(0.05)
    assert h.spoken == []
    await h.event("EndOfTurn", "Book a flight")
    await wait_until(lambda: bool(h.spoken))
    assert h.spoken == ["Prepared answer."]
    assert [f.speculation for f in h.requests()] == [True]
    await asyncio.sleep(0.1)
    assert h.spoken == ["Prepared answer."]
    assert [f.speculation for f in h.requests()] == [True]


@pytest.mark.parametrize(
    "cancel_on_interruption", [True, False], ids=["ordinary", "run_async"]
)
async def test_speculative_tools_wait_for_flux_commit(
    eager_pipeline, cancel_on_interruption
):
    h = eager_pipeline
    tool_chunks = MockLLMService.create_function_call_chunks("book", {})
    h.primary.set_mock_steps(
        [
            tool_chunks,
            tool_chunks,
            MockLLMService.create_text_chunks("Booked."),
        ]
    )
    handler = AsyncMock()
    h.llm.register_function(
        "book", handler, cancel_on_interruption=cancel_on_interruption
    )
    await h.event("StartOfTurn", "Book")
    await h.event("EagerEndOfTurn", "Book a flight")
    await wait_until(lambda: h.primary.get_current_step() == 1)
    await asyncio.sleep(0.05)
    handler.assert_not_awaited()
    assert h.spoken == []
    await h.event("EndOfTurn", "Book a flight")
    await wait_until(lambda: handler.await_count > 0)
    handler.assert_awaited_once()
    assert [f.speculation for f in h.requests()] == (
        [True] if isinstance(h.llm, FallbackLLMProcessor) else [True, False]
    )


@pytest.mark.parametrize("run_async", [False, True], ids=["ordinary", "run_async"])
@pytest.mark.parametrize(
    ("release_at", "ending"),
    [
        ("before_eager", "commit"),
        pytest.param(
            "between",
            "commit",
            marks=pytest.mark.xfail(
                strict=True,
                raises=TimeoutError,
                reason=(
                    "pipecat user aggregator holds a speculation it never ran (fix in pipecat fork); "
                    "the confirming EndOfTurn then runs no inference"
                ),
            ),
        ),
        ("between", "TurnResumed"),
        ("between", "different transcript"),
        ("after_end", "commit"),
    ],
)
async def test_async_tool_result_after_eager_end_reaches_the_caller_turn(
    eager_pipeline, run_async, release_at, ending
):
    h = eager_pipeline
    call_chunks = MockLLMService.create_function_call_chunks(
        "lookup", {}, tool_call_id="lookup-first"
    )
    tool_chunks = MockLLMService.create_text_chunks("I am checking.")[:-1] + call_chunks
    h.primary.set_mock_steps(
        [tool_chunks, MockLLMService.create_text_chunks("Correct answer.")]
    )
    entered, release = asyncio.Event(), asyncio.Event()
    calls, results, provider_requests, request_frames = [], [], [], []

    async def lookup(params):
        calls.append(params.tool_call_id)
        entered.set()
        await release.wait()
        await params.result_callback({"found": "yes"})

    h.llm.register_function("lookup", lookup, cancel_on_interruption=run_async)
    for service in getattr(h.llm, "_services", [h.primary]):
        original = service.get_chat_completions
        process_frame = service.process_frame

        async def observe_frame(frame, direction, original=process_frame):
            if isinstance(frame, LLMContextFrame):
                request_frames.append(frame)
            return await original(frame, direction)

        async def observe_request(context, original=original):
            provider_requests.append([dict(m) for m in context.messages])
            return await original(context)

        service.process_frame = observe_frame
        service.get_chat_completions = observe_request
    observed_requests = h.requests
    h.requests = lambda: (
        observed_requests() + request_frames[len(observed_requests()) :]
    )
    broadcast = h.primary.broadcast_frame

    async def observe_result(frame_cls, **kwargs):
        result = await broadcast(frame_cls, **kwargs)
        results.extend(
            [kwargs["result"]] if frame_cls is FunctionCallResultFrame else []
        )
        return result

    async def finish_tool():
        release.set()
        await wait_until(lambda: len(results) == 1)

    h.primary.broadcast_frame = observe_result
    await h.event("StartOfTurn", "Look up the status.")
    await h.event("EndOfTurn", "Look up the status.")
    await wait_until(entered.is_set)
    await h.event("StartOfTurn", "What else should I know?")
    if release_at == "before_eager":
        await finish_tool()
    await h.event("EagerEndOfTurn", "What else should I know?")
    if release_at == "between":
        await finish_tool()
    if ending == "TurnResumed":
        await h.event("TurnResumed")
    transcript = (
        "What else should I know?"
        if ending == "commit"
        else "Tell me about the price instead."
    )
    await h.event("EndOfTurn", transcript)
    if release_at == "after_end":
        await finish_tool()
    await wait_until(lambda: len(h.spoken) == 2)
    assert calls == ["lookup-first"] and results == [{"found": "yes"}]
    assert len(provider_requests) == 2 and [f.speculation for f in h.requests()] == [
        False,
        release_at == "before_eager",
    ]
    messages = {m.get("role"): m.get("content", "") for m in provider_requests[-1]}
    assert transcript in messages["user"] and "found" in messages["tool"]
    assert h.spoken == ["I am checking.", "Correct answer."]
