import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from google.genai.types import FunctionCall, Part
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import (
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    InterruptionFrame,
    LLMContextFrame,
    StartFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMAssistantAggregator,
)
from pipecat.processors.frame_processor import (
    FrameDirection,
    FrameProcessorSetup,
)
from pipecat.utils.asyncio.task_manager import TaskManager

from api.schemas.llm_fallback import ErrorCondition, NoOutputCondition
from api.services.pipecat.fallback_llm import FallbackLLMProcessor, FallbackRoute
from api.services.pipecat.service_factory import create_llm_service_from_provider
from api.services.workflow.pipecat_engine import PipecatEngine
from api.tests.test_fallback_llm_processor import Capture, Stream, chunk, generate


def make_google_service(model="gemini-2.5-flash"):
    return create_llm_service_from_provider(
        "google", model, "offline-key", enable_direct_mode=True
    )


def context(*names):
    return LLMContext(
        tools=ToolsSchema(
            standard_tools=[FunctionSchema(name, name, {}, []) for name in names]
        )
    )


@pytest_asyncio.fixture
async def fallback_harness():
    primary, backup = make_google_service("primary"), make_google_service("backup")
    llm = FallbackLLMProcessor(
        primary,
        routes=[
            FallbackRoute(NoOutputCondition.model_construct(after_ms=20), backup),
            FallbackRoute(ErrorCondition(), backup),
        ],
        first_output_timeout_secs=0.3,
    )
    upstream, downstream = Capture(), Capture()
    pipeline = Pipeline([upstream, llm, downstream])
    manager = TaskManager()
    await pipeline.setup(
        FrameProcessorSetup(
            clock=SystemClock(),
            task_manager=manager,
            pipeline_worker=SimpleNamespace(app_resources={}, worker_runner=None),
            enable_metrics=True,
            enable_usage_metrics=True,
        )
    )
    await pipeline.queue_frame(StartFrame())
    await asyncio.wait_for(downstream.started.wait(), 1)
    yield SimpleNamespace(llm=llm, downstream=downstream)
    await pipeline.cleanup()
    assert not manager.current_tasks()


@pytest.mark.asyncio
async def test_factory_fallback_backup_tool_frames_reach_downstream(
    fallback_harness, monkeypatch
):
    release_primary = asyncio.Event()
    streams = [
        Stream(release_primary),
        Stream(
            chunk(
                parts=[
                    Part(
                        function_call=FunctionCall(
                            name="save", args={}, id="backup-call"
                        )
                    )
                ]
            )
        ),
    ]
    for service, stream in zip(fallback_harness.llm._services, streams):
        monkeypatch.setattr(
            service, "_stream_content", AsyncMock(side_effect=lambda _, s=stream: s())
        )
    completed = asyncio.Event()

    async def save(params):
        await params.result_callback({"saved": True})
        completed.set()

    fallback_harness.llm.register_function("save", save)
    await generate(fallback_harness, context=context("save"))
    await asyncio.wait_for(completed.wait(), 1)

    frames = fallback_harness.downstream.frames
    assert any(
        isinstance(frame, FunctionCallInProgressFrame)
        and frame.tool_call_id == "backup-call"
        for frame in frames
    )
    assert any(
        isinstance(frame, FunctionCallResultFrame)
        and frame.tool_call_id == "backup-call"
        and frame.result == {"saved": True}
        for frame in frames
    )
    assert fallback_harness.llm.fallback_metrics == {"started": 1, "won": 1}


@pytest.mark.asyncio
async def test_factory_batch_runs_one_inference_after_both_results():
    service = make_google_service()
    ctx = context("first", "second")
    both_started, release_tools, second_inference = (
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
    )
    started = set()
    inference_results_seen = []

    class TrackingAssistant(LLMAssistantAggregator):
        def __init__(self, llm_context):
            super().__init__(llm_context)
            self.results_seen = 0

        async def process_frame(self, frame, direction):
            if isinstance(frame, FunctionCallResultFrame):
                self.results_seen += 1
            await super().process_frame(frame, direction)

    async def tool(params):
        started.add(params.function_name)
        if len(started) == 2:
            both_started.set()
        await release_tools.wait()
        await params.result_callback({"ok": True})

    service.register_function("first", tool)
    service.register_function("second", tool)
    assistant = TrackingAssistant(ctx)
    sink = Capture()
    pipeline = Pipeline([service, assistant, sink])
    manager = TaskManager()
    await pipeline.setup(
        FrameProcessorSetup(
            clock=SystemClock(),
            task_manager=manager,
            pipeline_worker=SimpleNamespace(app_resources={}, worker_runner=None),
        )
    )
    await pipeline.queue_frame(StartFrame())
    await asyncio.wait_for(sink.started.wait(), 1)
    inferences = 0

    async def stream(_):
        nonlocal inferences
        inferences += 1
        if inferences == 1:
            response = chunk(
                parts=[
                    Part(function_call=FunctionCall(name="first", args={}, id="one")),
                    Part(function_call=FunctionCall(name="second", args={}, id="two")),
                ]
            )
        else:
            inference_results_seen.append(assistant.results_seen)
            second_inference.set()
            response = chunk("finished")

        async def responses():
            yield response

        return responses()

    service._stream_content = stream
    try:
        await pipeline.queue_frame(LLMContextFrame(ctx))
        await asyncio.wait_for(both_started.wait(), 1)
        release_tools.set()
        await asyncio.wait_for(second_inference.wait(), 1)
        assert inferences == 2
        assert inference_results_seen == [2]
    finally:
        release_tools.set()
        await pipeline.cleanup()
    assert not manager.current_tasks()


async def run_transition_batch(*, interrupt):
    service = make_google_service()
    ctx = context("slow", "move")
    engine = PipecatEngine(
        llm=service,
        context=ctx,
        workflow=SimpleNamespace(),
        call_context_vars={},
        workflow_run_id=123,
    )
    ordinary_started, release_ordinary = asyncio.Event(), asyncio.Event()
    transition_started = asyncio.Event()
    transition_saw_result = asyncio.Event()

    async def slow(params):
        ordinary_started.set()
        await release_ordinary.wait()
        await params.result_callback({"saved": True})

    async def move(params):
        transition_saw_result.set() if any(
            result["tool_call_id"] == "slow-call"
            for result in engine._gathered_context.get("tool_results", [])
        ) else None
        transition_started.set()
        await params.result_callback({"moved": True})

    service.register_function("slow", engine.active_agent.bind_tool(engine, slow))
    service.register_function(
        "move",
        engine.active_agent.bind_tool(engine, move, is_node_transition=True),
        is_node_transition=True,
    )
    sink = Capture()
    pipeline = Pipeline([service, sink])
    manager = TaskManager()
    await pipeline.setup(
        FrameProcessorSetup(
            clock=SystemClock(),
            task_manager=manager,
            pipeline_worker=SimpleNamespace(app_resources={}, worker_runner=None),
        )
    )
    await pipeline.queue_frame(StartFrame())
    await asyncio.wait_for(sink.started.wait(), 1)

    async def stream(_):
        async def responses():
            yield chunk(
                parts=[
                    Part(
                        function_call=FunctionCall(name="slow", args={}, id="slow-call")
                    ),
                    Part(
                        function_call=FunctionCall(name="move", args={}, id="move-call")
                    ),
                ]
            )

        return responses()

    service._stream_content = stream
    try:
        await service._process_context(ctx)
        await asyncio.wait_for(ordinary_started.wait(), 1)
        if interrupt:
            await service.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        else:
            await asyncio.sleep(0)
            assert not transition_started.is_set()
        release_ordinary.set()
        await asyncio.wait_for(engine.finish_tool_calls(), 1)
        if interrupt:
            assert not transition_started.is_set()
        else:
            await asyncio.wait_for(transition_started.wait(), 1)
            assert transition_saw_result.is_set()
    finally:
        release_ordinary.set()
        await pipeline.cleanup()
    assert not manager.current_tasks()
    return engine, transition_started


@pytest.mark.asyncio
async def test_transition_waits_for_sibling_tool_result():
    engine, transition_started = await run_transition_batch(interrupt=False)
    assert transition_started.is_set()
    assert engine._gathered_context["tool_results"] == [
        {
            "visit_id": engine.active_agent.visit_id,
            "tool_call_id": "slow-call",
            "function_name": "slow",
            "arguments": {},
            "status": "completed",
            "result": {"saved": True},
            "caller_heard_reply": False,
        }
    ]


@pytest.mark.asyncio
async def test_interrupted_transition_waiter_does_not_cancel_ordinary_tool():
    engine, transition_started = await run_transition_batch(interrupt=True)
    assert not transition_started.is_set()
    assert engine._gathered_context["tool_results"][0]["result"] == {"saved": True}


@pytest.mark.asyncio
async def test_lone_transition_does_not_wait_for_siblings():
    service = make_google_service()
    ctx = context("move")
    engine = PipecatEngine(
        llm=service,
        context=ctx,
        workflow=SimpleNamespace(),
        call_context_vars={},
        workflow_run_id=123,
    )
    started = asyncio.Event()

    async def move(params):
        started.set()
        await params.result_callback({"moved": True})

    service.register_function(
        "move",
        engine.active_agent.bind_tool(engine, move, is_node_transition=True),
        is_node_transition=True,
    )
    pipeline = Pipeline([service, Capture()])
    manager = TaskManager()
    await pipeline.setup(
        FrameProcessorSetup(
            clock=SystemClock(),
            task_manager=manager,
            pipeline_worker=SimpleNamespace(app_resources={}, worker_runner=None),
        )
    )
    await pipeline.queue_frame(StartFrame())

    async def stream(_):
        async def responses():
            yield chunk(
                parts=[
                    Part(
                        function_call=FunctionCall(name="move", args={}, id="move-call")
                    )
                ]
            )

        return responses()

    service._stream_content = stream
    try:
        await service._process_context(ctx)
        await asyncio.wait_for(started.wait(), 1)
    finally:
        await pipeline.cleanup()
    assert not manager.current_tasks()
