from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from pipecat.frames.frames import LLMMessagesAppendFrame
from pipecat.services.openai.realtime import events

from api.services.pipecat.realtime.openai_realtime import (
    DograhOpenAIRealtimeLLMService,
)
from api.services.workflow.pipecat_engine_callbacks import handle_user_idle


@pytest.mark.asyncio
async def test_openai_realtime_messages_append_frame_sends_conversation_item():
    service = DograhOpenAIRealtimeLLMService(api_key="test")
    service._api_session_ready = True
    service.send_client_event = AsyncMock()
    service._send_manual_response_create = AsyncMock()

    await service._handle_messages_append(
        LLMMessagesAppendFrame(
            [{"role": "user", "content": "Are you still there?"}],
            run_llm=True,
        )
    )

    service.send_client_event.assert_awaited_once()
    event = service.send_client_event.await_args.args[0]
    assert isinstance(event, events.ConversationItemCreateEvent)
    assert event.item.role == "user"
    assert event.item.type == "message"
    assert event.item.content == [
        events.ItemContent(type="input_text", text="Are you still there?")
    ]
    service._send_manual_response_create.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("language", "reminder"),
    [
        ("en-US", "Hello, are you still there?"),
        ("ko-KR", "여보세요, 듣고 계세요?"),
    ],
)
async def test_user_idle_handler_speaks_fixed_reminder(language, reminder):
    speech = SimpleNamespace(wait=AsyncMock(return_value=True))
    engine = SimpleNamespace(
        _idle_reminder_language=language,
        _is_realtime=False,
        queue_speech=AsyncMock(return_value=speech),
        call_monitor=SimpleNamespace(),
        end_call_with_reason=AsyncMock(),
    )
    aggregator = SimpleNamespace(push_frame=AsyncMock())
    await handle_user_idle(engine, aggregator, 1)

    engine.queue_speech.assert_awaited_once_with(
        reminder,
        append_to_context=True,
        persist_to_logs=False,
        interrupt_on_user_speech=True,
    )
    speech.wait.assert_awaited_once()
    aggregator.push_frame.assert_not_awaited()


@pytest.mark.asyncio
async def test_realtime_idle_reminder_uses_engine_speech_path():
    speech = SimpleNamespace(wait=AsyncMock(return_value=True), manage_text=True)
    llm = SimpleNamespace()
    agent = SimpleNamespace(speak=AsyncMock(), llm=llm)
    engine = SimpleNamespace(
        _idle_reminder_language="ko-KR",
        _is_realtime=True,
        active_agent=agent,
        speech_playback=SimpleNamespace(
            expect_response=Mock(return_value=speech)
        ),
        call_monitor=SimpleNamespace(),
        end_call_with_reason=AsyncMock(),
    )

    await handle_user_idle(engine, None, 1)

    assert not speech.manage_text
    engine.speech_playback.expect_response.assert_called_once_with(
        source=llm, interrupt_on_user_speech=True
    )
    agent.speak.assert_awaited_once_with(
        "여보세요, 듣고 계세요?", append_to_context=True, persist_to_logs=False
    )
    speech.wait.assert_awaited_once()


@pytest.mark.asyncio
async def test_second_idle_attempt_ends_call_without_speaking():
    engine = SimpleNamespace(
        end_call_with_reason=AsyncMock(),
        queue_speech=AsyncMock(),
    )
    await handle_user_idle(engine, None, 2)

    engine.end_call_with_reason.assert_awaited_once()
    engine.queue_speech.assert_not_awaited()
