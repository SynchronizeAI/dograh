"""Flux protocol events through Dograh's real call/agent pipeline assembly.

Only the Flux socket is stubbed. LLM and TTS use Pipecat's in-process fakes;
turn aggregation, the worker bus, speculation gates and tool runners are real.
"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from pipecat.frames.frames import (
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    LLMContextFrame,
)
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


async def wait_until(predicate, timeout=10):
    async with asyncio.timeout(timeout):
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
            user_aggregator=user,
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
        ("between", "commit"),
        ("between", "TurnResumed"),
        ("between", "different transcript"),
        ("after_end", "commit"),
    ],
)
async def test_async_tool_result_after_eager_end_reaches_the_caller_turn(
    eager_pipeline, run_async, release_at, ending
):
    h = eager_pipeline
    initial_transcript = "Look up the status."
    eager_transcript = "What else should I know?"
    call_chunks = MockLLMService.create_function_call_chunks(
        "lookup", {}, tool_call_id="lookup-first"
    )
    tool_chunks = MockLLMService.create_text_chunks("I am checking.")[:-1] + call_chunks
    if not run_async:
        follow_up_responses = ["Correct answer."]
        expected_spoken = ["I am checking.", "Correct answer."]
    elif release_at == "before_eager":
        follow_up_responses = ["The status is yes, and I heard your question."]
        expected_spoken = ["I am checking.", follow_up_responses[0]]
    elif ending == "TurnResumed":
        follow_up_responses = [
            "Obsolete speculative answer.",
            "The status is yes, and I heard your question.",
        ]
        expected_spoken = ["I am checking.", follow_up_responses[1]]
    elif ending == "different transcript":
        follow_up_responses = [
            "Obsolete speculative answer.",
            "I heard your question about price.",
            "The lookup returned yes.",
        ]
        expected_spoken = [
            "I am checking.",
            follow_up_responses[1],
            follow_up_responses[2],
        ]
    else:
        follow_up_responses = [
            "I heard your question.",
            "The lookup returned yes.",
        ]
        expected_spoken = ["I am checking.", *follow_up_responses]
    h.primary.set_mock_steps(
        [tool_chunks]
        + [MockLLMService.create_text_chunks(text) for text in follow_up_responses]
    )
    entered, release = asyncio.Event(), asyncio.Event()
    function_in_progress = asyncio.Event()
    calls, results, provider_requests, request_frames = [], [], [], []

    process_user_frame = h.user_aggregator.process_frame

    async def observe_user_frame(frame, direction):
        result = await process_user_frame(frame, direction)
        if (
            isinstance(frame, FunctionCallInProgressFrame)
            and frame.tool_call_id == "lookup-first"
        ):
            function_in_progress.set()
        return result

    h.user_aggregator.process_frame = observe_user_frame

    async def lookup(params):
        calls.append(params.tool_call_id)
        entered.set()
        await release.wait()
        await params.result_callback({"found": "yes"})

    # Pipecat uses cancel_on_interruption=False for async tools.
    h.llm.register_function("lookup", lookup, cancel_on_interruption=not run_async)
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
    await h.event("StartOfTurn", initial_transcript)
    await h.event("EndOfTurn", initial_transcript)
    await wait_until(entered.is_set)
    # The function handler can start before its in-progress frame reaches the
    # user aggregator. Wait for that frame before starting the next user turn,
    # so the aggregator has classified the call using its cancellation policy.
    await wait_until(function_in_progress.is_set)
    await h.event("StartOfTurn", "What else should I know?")
    if release_at == "before_eager":
        await finish_tool()
    await h.event("EagerEndOfTurn", "What else should I know?")
    if release_at == "between":
        # Ensure the eager request has captured the running-tool placeholder
        # before the result is released. The STT helper's short drain delay
        # alone does not guarantee that the worker processed the eager frame.
        if run_async:
            await wait_until(
                lambda: any(
                    request[-1] == {"role": "user", "content": eager_transcript}
                    and len(request) > 3
                    and request[3].get("role") == "tool"
                    and request[3].get("tool_call_id") == "lookup-first"
                    and json.loads(request[3]["content"]).get("status") == "running"
                    for request in provider_requests[1:]
                )
            )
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
    await wait_until(lambda: h.spoken == expected_spoken)
    # Let any duplicate result-triggered response become visible before checking
    # the exact speech sequence.
    await asyncio.sleep(0.1)
    assert calls == ["lookup-first"] and results == [{"found": "yes"}]
    assert h.spoken == expected_spoken

    first_context = [
        {"role": "user", "content": initial_transcript},
        {"role": "assistant", "content": "I am checking."},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "lookup-first",
                    "function": {"name": "lookup", "arguments": "{}"},
                    "type": "function",
                }
            ],
        },
    ]
    assert provider_requests[0] == [{"role": "user", "content": initial_transcript}]
    for request in provider_requests[1:]:
        assert request[:3] == first_context

    if not run_async:
        assert len(provider_requests) == 2
        final_context = provider_requests[1]
        assert [m["role"] for m in final_context] == [
            "user", "assistant", "assistant", "tool", "user"
        ]
        assert final_context[3] == {
            "role": "tool",
            "content": '{"found": "yes"}',
            "tool_call_id": "lookup-first",
        }
        assert [m["content"] for m in final_context if m["role"] == "user"] == [
            initial_transcript,
            transcript,
        ]
        assert [f.speculation for f in h.requests()] == [
            False,
            release_at == "before_eager",
        ]
    else:
        expected_request_count = {
            ("before_eager", "commit"): 2,
            ("between", "commit"): 3,
            ("between", "TurnResumed"): 3,
            ("between", "different transcript"): 4,
            ("after_end", "commit"): 3,
        }[(release_at, ending)]
        assert len(provider_requests) == expected_request_count
        assert [f.speculation for f in h.requests()] == [
            False,
            True,
            *([False] * (expected_request_count - 2)),
        ]

        if release_at == "before_eager":
            result_context = provider_requests[1]
            assert [m["role"] for m in result_context] == [
                "user", "assistant", "assistant", "tool", "user"
            ]
            assert result_context[3] == {
                "role": "tool",
                "content": '{"found": "yes"}',
                "tool_call_id": "lookup-first",
            }
            assert [m["content"] for m in result_context if m["role"] == "user"] == [
                initial_transcript,
                transcript,
            ]
        else:
            speculative_context = provider_requests[1]
            assert [m["role"] for m in speculative_context] == [
                "user", "assistant", "assistant", "tool", "user"
            ]
            assert speculative_context[3]["tool_call_id"] == "lookup-first"
            assert json.loads(speculative_context[3]["content"])["status"] == "running"
            assert speculative_context[4] == {
                "role": "user",
                "content": eager_transcript,
            }

            if ending == "TurnResumed":
                committed_context = provider_requests[2]
                assert [m["role"] for m in committed_context] == [
                    "user", "assistant", "assistant", "tool", "user"
                ]
                assert committed_context[3] == {
                    "role": "tool",
                    "content": '{"found": "yes"}',
                    "tool_call_id": "lookup-first",
                }
                assert committed_context[4] == {"role": "user", "content": transcript}
            elif ending == "different transcript":
                caller_context = provider_requests[2]
                assert [m["role"] for m in caller_context] == [
                    "user", "assistant", "assistant", "tool", "user"
                ]
                assert json.loads(caller_context[3]["content"])["status"] == "running"
                assert caller_context[4] == {"role": "user", "content": transcript}

                result_context = provider_requests[3]
                assert [m["role"] for m in result_context] == [
                    "user", "assistant", "assistant", "tool", "user", "developer", "assistant"
                ]
                assert result_context[3]["tool_call_id"] == "lookup-first"
                assert json.loads(result_context[3]["content"])["status"] == "running"
                caller_answer = follow_up_responses[1]
                assert result_context[5]["role"] == "developer"
                assert result_context[-1] == {
                    "role": "assistant",
                    "content": caller_answer,
                }
                deferred_result = json.loads(result_context[5]["content"])
                assert deferred_result["status"] == "finished"
                assert deferred_result["tool_call_id"] == "lookup-first"
                assert json.loads(deferred_result["result"]) == {"found": "yes"}
                assert [m["content"] for m in result_context if m["role"] == "user"] == [
                    initial_transcript,
                    transcript,
                ]
            else:
                result_context = provider_requests[2]
                assert [m["role"] for m in result_context] == [
                    "user", "assistant", "assistant", "tool", "user", "assistant", "developer"
                ]
                assert result_context[3]["tool_call_id"] == "lookup-first"
                assert json.loads(result_context[3]["content"])["status"] == "running"
                assert result_context[5] == {
                    "role": "assistant",
                    "content": follow_up_responses[0],
                }
                deferred_result = json.loads(result_context[6]["content"])
                assert deferred_result["status"] == "finished"
                assert deferred_result["tool_call_id"] == "lookup-first"
                assert json.loads(deferred_result["result"]) == {"found": "yes"}
                assert [m["content"] for m in result_context if m["role"] == "user"] == [
                    initial_transcript,
                    transcript,
                ]
