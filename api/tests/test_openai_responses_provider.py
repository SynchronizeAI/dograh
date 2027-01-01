"""A call on OpenAI's Responses API, against a stand-in for the WebSocket."""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import (
    ErrorFrame,
    LLMContextFrame,
    LLMTextFrame,
    UserStoppedSpeakingFrame,
    UserTurnResponseCancelFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
)
from pipecat.tests import MockLLMService
from pipecat.tests.utils import SleepFrame, run_test
from websockets.asyncio.server import serve

from api.schemas.ai_model_configuration import EffectiveAIModelConfiguration
from api.schemas.llm_fallback import ErrorCondition
from api.services.configuration.registry import OpenAILLMService as OpenAIConfig
from api.services.pipecat.fallback_llm import FallbackLLMProcessor, FallbackRoute
from api.services.pipecat.gemini_prefix_cache import warm_prompt_cache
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


def test_fast_mode_is_asked_for_only_when_configured():
    assert _service(use_responses_api=True)._service_tier is None
    assert _service(use_responses_api=True, service_tier="fast")._service_tier == "fast"
    with pytest.raises(ValueError):
        _service(use_responses_api=True, service_tier="ultrafast")


def test_only_a_silent_turn_thinks_before_it_answers():
    service = _service(use_responses_api=True)
    asked = {"input": [{"role": "user", "content": "삐."}]}
    spoken = service._build_response_params(asked)
    service.empty_reply_answers = lambda: True
    silent = service._build_response_params(asked)

    assert spoken["reasoning"] == {"effort": "none"} and "include" not in spoken
    assert silent["reasoning"] == {"effort": "low"}
    assert silent["include"] == ["reasoning.encrypted_content"]
    assert silent["input"] == spoken["input"]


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


@pytest.mark.parametrize("backup", [False, True])
@pytest.mark.parametrize("commit", [False, True])
@pytest.mark.asyncio
async def test_a_speculative_tool_call_waits_for_the_turn(commit, backup):
    requests, ran = [], []
    call = {"type": "function_call", "id": "i", "call_id": "c", "name": "look_up"}
    call["arguments"] = "{}"

    async def stand_in(socket):
        async for raw in socket:
            requests.append(request := json.loads(raw))
            events = [
                {"type": "response.output_item.added", "item": call},
                {"type": "response.output_item.done", "item": call},
                {"type": "response.completed", "response": {"id": "r"}},
            ]
            for event in events:
                event["stream_id"] = request["stream_id"]
                await socket.send(json.dumps(event))

    async def look_up(params):
        ran.append(True)
        await params.result_callback({}, properties=None)

    async with serve(stand_in, "127.0.0.1", 0) as server:
        llm = OpenAIConfig(
            api_key="k",
            model="gpt-6.1-terra",
            base_url=f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1",
            use_responses_api=True,
        )
        policy = None
        if backup:
            target = llm.model_copy(update={"model": "gpt-6-luna"})
            policy = {"rules": [{"condition": {"type": "error"}, "target": target}]}
        service = create_llm_service(
            EffectiveAIModelConfiguration(llm=llm, llm_fallback=policy)
        )
        service.register_function("look_up", look_up)
        context = LLMContext(
            [{"role": "user", "content": "my sink"}],
            ToolsSchema([FunctionSchema("look_up", "Look up", {}, [])]),
        )
        task = asyncio.create_task(
            run_test(
                service,
                frames_to_send=[
                    LLMContextFrame(context, speculation=True),
                    SleepFrame(sleep=1),
                    UserStoppedSpeakingFrame()
                    if commit
                    else UserTurnResponseCancelFrame(),
                    SleepFrame(sleep=1),
                ],
            )
        )
        await asyncio.sleep(0.8)
        before = list(ran)
        await task

    assert before == []
    # A backup composite holds the call; a lone service withdraws and asks again.
    assert ran == ([True] if commit and backup else [])
    assert len(requests) == 1


@pytest.mark.asyncio
async def test_the_prompt_is_prewarmed_once_when_configured():
    tools = ToolsSchema([FunctionSchema("look_up", "Look up", {}, [])])
    context = LLMContext([{"role": "assistant", "content": "Hello."}], tools)
    for enabled, expected in ((False, 0), (True, 1)):
        service = _service(use_responses_api=True, enable_prompt_cache_warmup=enabled)
        service._settings.system_instruction = "Answer the phone."
        service._client = AsyncMock()
        service._client.responses.create.return_value.usage = None
        await warm_prompt_cache(service, context)
        await warm_prompt_cache(service, context)
        await asyncio.sleep(0.1)
        sent = service._client.responses.create
        assert sent.await_count == expected

    request = sent.await_args.kwargs
    assert request["extra_body"] == {"prompt_cache_options": {"prewarm": True}}
    assert request["input"] == [{"role": "developer", "content": "Answer the phone."}]
    assert request["tools"][0]["name"] == "look_up" and request["stream"] is False

    # A real turn opens with the same prompt, so it can read what was prewarmed.
    adapter = service.get_llm_adapter()
    turn = service._build_response_params(
        await adapter.get_llm_invocation_params(
            context, system_instruction="Answer the phone."
        )
    )
    assert turn["input"][0] == request["input"][0] and "instructions" not in turn
    assert turn["tools"] == request["tools"]


@pytest.mark.asyncio
async def test_a_changed_prompt_is_sent_again_in_full():
    service = _service(use_responses_api=True)
    first = [{"role": "user", "content": "hi"}]
    for prompt, continued in (("A", False), ("A", True), ("B", False)):
        service._settings.system_instruction = prompt
        full_input = first + [{"role": "user", "content": "more"}] * continued
        if prompt == "B":
            full_input = first * 3
        params = service._apply_previous_response_optimization(
            {"input": full_input}, full_input
        )
        assert ("previous_response_id" in params) is continued
        service._store_previous_response_state("r", first, [])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "empty_reply_answers", [True, False], ids=["silence", "speech"]
)
async def test_an_empty_answer_to_silence_asks_no_stand_in(empty_reply_answers):
    async def stand_in(socket):
        async for raw in socket:
            done = {"type": "response.completed", "response": {"id": "r1"}}
            done["stream_id"] = json.loads(raw)["stream_id"]
            await socket.send(json.dumps(done))

    async with serve(stand_in, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        primary = DograhOpenAIResponsesLLMService(
            api_key="k",
            ws_url=f"ws://127.0.0.1:{port}/v1/responses",
            enable_direct_mode=True,
        )
        spare = MockLLMService(
            mock_steps=[MockLLMService.create_text_chunks("네.")],
            enable_direct_mode=True,
        )
        llm = FallbackLLMProcessor(
            primary, routes=[FallbackRoute(ErrorCondition(type="error"), spare)]
        )
        llm.empty_reply_answers = lambda: empty_reply_answers
        context = LLMContext([{"role": "user", "content": "여보세요"}])
        down, up = await run_test(
            llm, frames_to_send=[LLMContextFrame(context), SleepFrame(sleep=1)]
        )

    assert llm.fallback_metrics["started"] == (0 if empty_reply_answers else 1)
    said = [frame.text for frame in down if isinstance(frame, LLMTextFrame)]
    assert said == ([] if empty_reply_answers else ["네."])
    assert not [frame for frame in up if isinstance(frame, ErrorFrame)]
