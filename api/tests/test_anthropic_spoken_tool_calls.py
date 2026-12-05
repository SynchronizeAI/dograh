"""Exercise spoken-tool recovery through Anthropic's message stream."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from anthropic.types.beta import BetaRawMessageStreamEvent
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    FunctionCallResultProperties,
    InterruptionFrame,
    LLMTextFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.utils.asyncio.task_manager import TaskManager
from pydantic import TypeAdapter

from api.services.pipecat.service_factory import DograhAnthropicLLMService

event_adapter = TypeAdapter(BetaRawMessageStreamEvent)


def event(data):
    return event_adapter.validate_python(data)


def text_stream(text, stop="end_turn"):
    return [
        event(
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            }
        ),
        event(
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": text},
            }
        ),
        event({"type": "content_block_stop", "index": 0}),
        event(
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop},
                "usage": {"output_tokens": 1},
            }
        ),
    ]


def context():
    return LLMContext(
        messages=[{"role": "user", "content": "save this"}],
        tools=ToolsSchema(
            standard_tools=[
                FunctionSchema(
                    "save", "Save an answer", {"answer": {"type": "string"}}, ["answer"]
                ),
                FunctionSchema(
                    "record_answer_ko",
                    "Save a Korean answer",
                    {"answer": {"type": "string"}},
                    ["answer"],
                ),
                FunctionSchema("end_call", "End the call", {}, []),
            ]
        ),
    )


def instrument():
    service = DograhAnthropicLLMService(api_key="offline-key")
    service._setup = FrameProcessorSetup(
        clock=SystemClock(),
        task_manager=TaskManager(),
        pipeline_worker=SimpleNamespace(app_resources={}, worker_runner=None),
    )
    service._client = SimpleNamespace(
        beta=SimpleNamespace(messages=SimpleNamespace(create=AsyncMock()))
    )
    frames, calls = [], []
    service.push_error = AsyncMock()

    async def push(frame, direction=FrameDirection.DOWNSTREAM):
        frames.append(frame)

    async def broadcast(cls, **kwargs):
        frames.append(cls(**kwargs))

    async def handler(params):
        calls.append((params.function_name, params.arguments, params.tool_call_id))
        await params.result_callback(
            {"ok": True}, properties=FunctionCallResultProperties(run_llm=False)
        )

    async def run_items(items):
        for item in items:
            await service._run_function_call(item)

    service.push_frame = push
    service.broadcast_frame = broadcast
    service._run_parallel_function_calls = run_items
    service.register_function("save", handler)
    service.register_function("record_answer_ko", handler)
    service.register_function("end_call", handler, is_node_transition=True)
    return service, frames, calls


def install(service, steps):
    closed = asyncio.Event()

    async def stream():
        try:
            for step in steps:
                if isinstance(step, asyncio.Event):
                    await step.wait()
                else:
                    yield step
        finally:
            closed.set()

    service._client.beta.messages.create.return_value = stream()
    return closed


def speech(frames):
    return "".join(frame.text for frame in frames if isinstance(frame, LLMTextFrame))


@pytest.mark.asyncio
async def test_xml_invoke_recovers_and_never_reaches_speech():
    service, frames, calls = instrument()
    xml = (
        '<function_calls><invoke name="record_answer_ko">'
        '<parameter name="answer">내부 답변</parameter></invoke></function_calls>'
    )
    install(service, text_stream("안녕하세요. " + xml + " 확인했습니다."))

    await service._process_context(context())

    assert [(name, args) for name, args, _ in calls] == [
        ("record_answer_ko", {"answer": "내부 답변"})
    ]
    assert "function_calls" not in speech(frames)
    assert "내부 답변" not in speech(frames)
    assert "안녕하세요." in speech(frames) and "확인했습니다." in speech(frames)


@pytest.mark.asyncio
async def test_recovered_text_call_executes_with_one_response_generation():
    service, _frames, calls = instrument()
    generation = service._tool_response_generation
    install(
        service,
        text_stream(
            '<function_calls><invoke name="save">'
            '<parameter name="answer">recovered</parameter>'
            "</invoke></function_calls>"
        ),
    )

    await service._process_context(context())

    assert service._tool_response_generation == generation + 1
    assert [(name, args) for name, args, _ in calls] == [
        ("save", {"answer": "recovered"})
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupted", [False, True])
async def test_recovered_speech_save_transition_waits_for_stop_and_drops_on_interruption(
    interrupted,
):
    service, frames, calls = instrument()
    install(
        service,
        text_stream(
            "Goodbye. <function_calls>"
            '<invoke name="save"><parameter name="answer">saved</parameter></invoke>'
            '<invoke name="end_call"></invoke>'
            "</function_calls>"
        ),
    )

    await service._process_context(context())

    assert "Goodbye." in speech(frames)
    assert calls == []
    pending = [
        call.function_name for call in service._pending_node_transition_function_calls
    ]
    assert pending == ["save", "end_call"]
    if interrupted:
        await service.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
    await service.process_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)

    assert [(name, args) for name, args, _ in calls] == (
        []
        if interrupted
        else [("save", {"answer": "saved"}), ("end_call", {})]
    )


@pytest.mark.asyncio
async def test_two_native_calls_and_ordinary_text_pass_unchanged():
    service, frames, calls = instrument()
    steps = [
        *text_stream("Thanks for calling.")[:-1],
        event(
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {
                    "type": "tool_use",
                    "id": "native-1",
                    "name": "save",
                    "input": {},
                },
            }
        ),
        event(
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": '{"answer":"one"}',
                },
            }
        ),
        event({"type": "content_block_stop", "index": 1}),
        event(
            {
                "type": "content_block_start",
                "index": 2,
                "content_block": {
                    "type": "tool_use",
                    "id": "native-2",
                    "name": "record_answer_ko",
                    "input": {},
                },
            }
        ),
        event(
            {
                "type": "content_block_delta",
                "index": 2,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": '{"answer":"two"}',
                },
            }
        ),
        event({"type": "content_block_stop", "index": 2}),
        event(
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use"},
                "usage": {"output_tokens": 1},
            }
        ),
    ]
    install(service, steps)

    await service._process_context(context())

    assert speech(frames) == "Thanks for calling."
    assert [(name, args, call_id) for name, args, call_id in calls] == [
        ("save", {"answer": "one"}, "native-1"),
        ("record_answer_ko", {"answer": "two"}, "native-2"),
    ]


@pytest.mark.asyncio
async def test_max_tokens_does_not_recover_xml_call():
    service, frames, calls = instrument()
    xml = '<invoke name="save"><parameter name="answer">private</parameter></invoke>'
    install(service, text_stream(xml, "max_tokens"))

    await service._process_context(context())

    assert calls == []
    assert speech(frames) == ""


@pytest.mark.asyncio
async def test_cancellation_closes_anthropic_stream():
    service, _frames, calls = instrument()
    release = asyncio.Event()
    closed = install(service, [*text_stream("default_api:save{}")[:-1], release])
    task = asyncio.create_task(service._process_context(context()))
    await asyncio.sleep(0)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert closed.is_set()
    assert calls == []
