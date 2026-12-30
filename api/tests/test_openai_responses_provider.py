"""A call on OpenAI's Responses API, against a stand-in for the WebSocket."""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import LLMContextFrame, LLMTextFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
)
from pipecat.tests.utils import SleepFrame, run_test
from websockets.asyncio.server import serve

from api.schemas.ai_model_configuration import EffectiveAIModelConfiguration
from api.services.configuration.registry import OpenAILLMService as OpenAIConfig
from api.services.pipecat.service_factory import (
    DograhOpenAIResponsesLLMService,
    OpenAILLMService,
    create_llm_service,
)
from api.services.pipecat.usage_metrics import on_inference_usage
from api.services.workflow.final_extraction import _close_llm


def _service(**llm):
    llm = OpenAIConfig(api_key="k", model="gpt-6.1-terra", **llm)
    return create_llm_service(EffectiveAIModelConfiguration(llm=llm))


def test_only_the_configured_model_uses_the_responses_api():
    assert type(_service()) is OpenAILLMService
    service = _service(use_responses_api=True)
    assert type(service) is DograhOpenAIResponsesLLMService
    assert service._ws_url == "wss://api.openai.com/v1/responses"


@pytest.mark.asyncio
async def test_a_tool_is_answered_over_one_connection():
    requests, connections, answered = [], [], []
    call = {"type": "function_call", "id": "i", "call_id": "c", "name": "look_up"}
    call["arguments"] = '{"job": "sink"}'

    async def stand_in(socket):
        connections.append(socket)
        async for raw in socket:
            requests.append(json.loads(raw))
            events = (
                [
                    {"type": "response.output_item.added", "item": call},
                    {"type": "response.output_item.done", "item": call},
                ]
                if len(requests) == 1
                else [{"type": "response.output_text.delta", "delta": "Found it."}]
            )
            done = {
                "id": f"r{len(requests)}",
                "output": [call] if len(requests) == 1 else [],
            }
            events.append({"type": "response.completed", "response": done})
            for event in events:
                event["stream_id"] = requests[-1]["stream_id"]
                await socket.send(json.dumps(event))

    async def look_up(params):
        answered.append(params.arguments)
        await params.result_callback({"status": "found"})

    async with serve(stand_in, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        service = _service(
            use_responses_api=True, base_url=f"http://127.0.0.1:{port}/v1"
        )
        service.register_function("look_up", look_up)
        optional = {"job": {"type": "string"}, "address": {"type": "string"}}
        context = LLMContext(
            [{"role": "user", "content": "my sink"}],
            ToolsSchema([FunctionSchema("look_up", "Look up", optional, ["job"])]),
        )
        await run_test(
            Pipeline([service, LLMContextAggregatorPair(context).assistant()]),
            frames_to_send=[LLMContextFrame(context), SleepFrame(sleep=1)],
        )

    assert answered == [{"job": "sink"}]
    assert len(connections) == 1 and len(requests) == 2
    first, second = requests
    assert (first["store"], first["reasoning"]) == (False, {"effort": "none"})
    assert "temperature" not in first
    [tool] = first["tools"]
    assert tool["strict"] is False and tool["parameters"]["required"] == ["job"]
    assert second["previous_response_id"] == "r1"
    [output] = second["input"]
    assert output["type"] == "function_call_output" and output["call_id"] == "c"


@pytest.mark.asyncio
async def test_one_shot_usage_is_recorded_and_its_client_closed():
    from openai.types.responses import Response

    service = _service(use_responses_api=True)
    response = Response.model_construct(
        output=[],
        usage=type(
            "Usage",
            (),
            {
                "input_tokens": 7,
                "output_tokens": 2,
                "total_tokens": 9,
                "input_tokens_details": None,
                "output_tokens_details": None,
            },
        )(),
    )
    service._client = AsyncMock()
    service._client.responses.create.return_value = response
    reports = []
    on_inference_usage(service, lambda _service, data: reports.append(data.value))
    await service.run_inference(LLMContext([{"role": "user", "content": "hi"}]))
    await asyncio.sleep(0)
    assert [(u.prompt_tokens, u.completion_tokens) for u in reports] == [(7, 2)]

    await _close_llm(service)
    service._client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_responses_backup_answers_when_the_first_model_fails():
    asked = []

    async def stand_in(socket):
        async for raw in socket:
            request = json.loads(raw)
            asked.append(request["model"])
            if request["model"] == "gpt-6.1-terra":
                events = [{"type": "error", "error": {"message": "overloaded"}}]
            else:
                events = [
                    {"type": "response.output_text.delta", "delta": "From backup."},
                    {"type": "response.completed", "response": {"id": "r"}},
                ]
            for event in events:
                event["stream_id"] = request["stream_id"]
                await socket.send(json.dumps(event))

    async with serve(stand_in, "127.0.0.1", 0) as server:
        base_url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1"
        first, backup = (
            OpenAIConfig(
                api_key="k", model=model, base_url=base_url, use_responses_api=True
            )
            for model in ("gpt-6.1-terra", "gpt-6-luna")
        )
        policy = {"rules": [{"condition": {"type": "error"}, "target": backup}]}
        service = create_llm_service(
            EffectiveAIModelConfiguration(llm=first, llm_fallback=policy)
        )
        context = LLMContext([{"role": "user", "content": "hi"}])
        down, _ = await run_test(
            service,
            frames_to_send=[LLMContextFrame(context), SleepFrame(sleep=1)],
        )
        said = [f.text for f in down if isinstance(f, LLMTextFrame)]

    assert asked == ["gpt-6.1-terra", "gpt-6-luna"]
    assert said == ["From backup."]
