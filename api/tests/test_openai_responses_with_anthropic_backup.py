"""Terra on the Responses API with Haiku behind it, both against stand-ins."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from loguru import logger
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import LLMContextFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
)
from pipecat.tests.utils import SleepFrame, run_test
from websockets.asyncio.server import serve

from api.schemas.ai_model_configuration import EffectiveAIModelConfiguration
from api.services.configuration.registry import AnthropicLLMConfiguration
from api.services.configuration.registry import OpenAILLMService as OpenAIConfig
from api.services.pipecat.service_factory import create_llm_service

CALL = {"type": "function_call", "id": "i", "call_id": "call_1", "name": "look_up"}
CALL["arguments"] = '{"job": "sink"}'
WHOLE_CALL = [
    {"type": "response.output_item.added", "item": CALL},
    {"type": "response.output_item.done", "item": CALL},
    {"type": "response.completed", "response": {"id": "r1", "output": [CALL]}},
]
ERROR = {"type": "error", "error": {"message": "overloaded"}}


async def _run(*terra_replies, first_output_timeout_secs=20):
    """One visit: what Terra was asked, what Haiku was sent, tools run, words."""
    asked, sent, ran = [], [], []
    replies = list(terra_replies)

    async def stand_in(socket):
        async for raw in socket:
            asked.append(request := json.loads(raw))
            for event in replies.pop(0):
                await socket.send(
                    json.dumps(event | {"stream_id": request["stream_id"]})
                )

    async def haiku(api_call, params):
        sent.append(params["messages"])

        async def events():
            yield SimpleNamespace(
                type="content_block_start",
                index=0,
                content_block=SimpleNamespace(type="text"),
            )
            yield SimpleNamespace(
                type="content_block_delta",
                index=0,
                delta=SimpleNamespace(text="From Haiku."),
            )
            yield SimpleNamespace(
                type="message_delta",
                delta=SimpleNamespace(stop_reason="end_turn", stop_details=None),
                usage=None,
            )

        return events()

    async def look_up(params):
        ran.append(params.arguments)
        await params.result_callback({"status": "found"})

    async with serve(stand_in, "127.0.0.1", 0) as server:
        terra = OpenAIConfig(
            api_key="k",
            model="gpt-6.1-terra",
            base_url=f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1",
            use_responses_api=True,
        )
        backup = AnthropicLLMConfiguration(api_key="k", model="claude-haiku-5-5")
        policy = {"rules": [{"condition": {"type": "error"}, "target": backup}]}
        service = create_llm_service(
            EffectiveAIModelConfiguration(llm=terra, llm_fallback=policy)
        )
        service._first_output_timeout_secs = first_output_timeout_secs
        service._services[1]._create_message_stream = haiku
        service.register_function("look_up", look_up)
        context = LLMContext(
            [{"role": "user", "content": "my sink"}],
            ToolsSchema(
                [FunctionSchema("look_up", "Look up", {"job": {"type": "string"}}, [])]
            ),
        )
        await asyncio.wait_for(
            run_test(
                Pipeline([service, LLMContextAggregatorPair(context).assistant()]),
                frames_to_send=[LLMContextFrame(context), SleepFrame(sleep=2)],
            ),
            30,
        )
    said = [
        m["content"]
        for m in context.messages
        if isinstance(m, dict) and m.get("role") == "assistant" and m.get("content")
    ]
    return asked, sent, ran, said


@pytest.mark.asyncio
async def test_a_failure_half_way_through_a_tool_call_runs_no_tool():
    half = [
        {"type": "response.output_item.added", "item": CALL | {"arguments": ""}},
        {
            "type": "response.function_call_arguments.delta",
            "item_id": "i",
            "delta": '{"jo',
        },
        ERROR,
    ]
    asked, sent, ran, _ = await _run(half)
    assert (len(asked), len(sent), ran) == (1, 1, [])


@pytest.mark.asyncio
async def test_haiku_takes_over_after_terra_called_a_tool():
    asked, sent, ran, said = await _run(WHOLE_CALL, [ERROR])
    assert len(asked) == 2 and ran == [{"job": "sink"}] and said == ["From Haiku."]
    [history] = sent
    blocks = [
        b for m in history if isinstance(m["content"], list) for b in m["content"]
    ]
    assert [b["id"] for b in blocks if b["type"] == "tool_use"] == ["call_1"]
    assert [b["tool_use_id"] for b in blocks if b["type"] == "tool_result"] == [
        "call_1"
    ]


@pytest.mark.asyncio
async def test_words_already_spoken_are_not_said_again_by_the_backup():
    spoken = [{"type": "response.output_text.delta", "delta": "One moment."}, ERROR]
    asked, sent, ran, said = await _run(spoken)
    assert said == ["One moment."] and sent == [] and ran == []


@pytest.mark.asyncio
async def test_a_request_that_hangs_goes_to_haiku_when_the_time_is_up():
    asked, sent, _, said = await _run([], first_output_timeout_secs=0.5)
    assert len(asked) == 1 and len(sent) == 1 and said == ["From Haiku."]


@pytest.mark.asyncio
async def test_a_one_shot_that_fails_on_both_logs_the_backups_own_error():
    haiku = AnthropicLLMConfiguration(api_key="k", model="claude-haiku-5-5")
    service = create_llm_service(
        EffectiveAIModelConfiguration(
            llm=OpenAIConfig(api_key="k", model="gpt-6.1-terra"),
            llm_fallback={"rules": [{"condition": {"type": "error"}, "target": haiku}]},
        )
    )
    first, backup = service._services
    first.run_inference = AsyncMock(side_effect=RuntimeError("429 from the first"))
    backup.run_inference = AsyncMock(side_effect=RuntimeError("400 from the backup"))
    lines = []
    sink = logger.add(lines.append, level="WARNING", format="{message}")
    try:
        with pytest.raises(RuntimeError, match="429 from the first"):
            await service.run_inference(LLMContext([]))
    finally:
        logger.remove(sink)

    assert any("400 from the backup" in line for line in lines)
