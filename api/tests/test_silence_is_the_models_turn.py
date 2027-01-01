"""On silence the model is told how long it has lasted and decides what follows."""

import asyncio
import time
from types import SimpleNamespace

import pytest
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    HeartbeatFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.tests import MockLLMService
from pipecat.utils.enums import EndTaskReason

from api.services.pipecat import call_monitor_processor
from api.services.workflow.conversation_history import (
    build_conversation_history,
    normalize_conversation,
)
from api.tests.test_end_is_a_wish import FAILS, Call, end_call

IDLE = 1.0
NOTE = "Nobody has spoken for"
OPENING = "안녕하세요, 지금 통화 괜찮으세요?"
MAILBOX = "연결이 되지 않아 음성사서함으로 연결됩니다."
MESSAGE = "주문하신 지갑이 나왔어요."


def text(words):
    return MockLLMService.create_text_chunks(words)


def scripted(steps, **kwargs):
    """A call whose model records what each of its requests was asked to read."""
    call = Call(steps, idle=IDLE, **kwargs)
    call.asked, call.asked_at, call.may_think = [], [], []
    generate = call.model.get_chat_completions

    async def record(context):
        call.asked.append([dict(m) for m in context.get_messages()])
        call.asked_at.append(time.monotonic())
        call.may_think.append(
            getattr(call.model, "empty_reply_answers", lambda: False)()
        )
        return await generate(context)

    call.model.get_chat_completions = record
    return call


def notes(messages):
    return [m for m in messages if str(m.get("content")).startswith(NOTE)]


@pytest.mark.asyncio
async def test_a_mailbox_greeting_and_then_silence_get_the_message():
    call = scripted(
        [text(OPENING), text("네."), text(MESSAGE), end_call("안녕히 계세요.")]
    )

    async def mailbox(call):
        await call.until(lambda: call.said and not call.speaking)
        await call.hears(MAILBOX)

    context = await call.run(mailbox)

    assert MESSAGE in "".join(call.said)
    silent = call.asked[2]
    assert [m["content"] for m in silent if m["role"] == "user"] == [MAILBOX]
    assert [m["role"] for m in notes(silent)] == ["developer"]
    assert context["call_status"] == EndTaskReason.END_CALL.value


@pytest.mark.asyncio
@pytest.mark.parametrize("wrapped", [False, True], ids=["plain", "behind_fallback"])
async def test_a_wordless_turn_leaves_the_line_open(wrapped):
    call = scripted(
        [text(OPENING), text(""), text(""), text("네, 적었어요."), end_call()],
        wrapped=wrapped,
    )

    async def looking(call):
        # Two silences pass without a word before the person comes back.
        await call.until(lambda: len(call.asked) == 3)
        await asyncio.sleep(0.2)
        assert "".join(call.said) == OPENING
        await call.hears("주소 찾았어요")

    context = await call.run(looking)

    assert "네, 적었어요." in "".join(call.said)
    assert context["call_status"] == EndTaskReason.END_CALL.value


def seconds(message):
    return int(message["content"].removeprefix(NOTE).split()[0])


@pytest.mark.asyncio
async def test_each_silence_stays_with_how_long_the_line_had_been_quiet():
    replies = [text("네, 말씀하세요."), text("여보세요?"), text(""), text("")]
    call = scripted([text(OPENING), *replies])
    heard, stopped = [], []

    async def falls_silent(call):
        await call.until(lambda: call.said and not call.speaking)
        heard.append(time.monotonic())
        await call.hears("잠시만요")
        # The AI speaks on the first silence, then noise without words.
        await call.until(lambda: len(call.asked) == 3)
        await call.until(lambda: "여보세요" in "".join(call.said) and not call.speaking)
        stopped.append(call.stopped_at)
        await call.until(lambda: len(call.asked) == 4)
        await asyncio.sleep(0.3)
        await call.task.queue_frame(VADUserStartedSpeakingFrame())
        await call.task.queue_frame(VADUserStoppedSpeakingFrame())
        await call.until(lambda: len(call.asked) == 5)

    await call.run(falls_silent)

    last = notes(call.asked[4])
    assert len(last) == 3
    assert [notes(a) for a in call.asked[2:4]] == [last[:1], last[:2]]
    # The first follows the AI's answer; after its next words the count is new.
    assert seconds(last[0]) == 1
    for note, asked_at in zip(last[1:], call.asked_at[3:5]):
        assert abs(seconds(note) - (asked_at - stopped[0])) < 0.7


@pytest.mark.asyncio
async def test_the_ais_own_talking_is_not_quiet(monkeypatch):
    now = [100.0]
    clock = SimpleNamespace(monotonic=lambda: now[0])
    monitor = Call([]).engine.call_monitor
    monkeypatch.setattr(call_monitor_processor, "time", clock)
    monitor.quiet_since = now[0]  # their last words

    for frame, at in (
        (BotStartedSpeakingFrame(), 105),
        (BotStoppedSpeakingFrame(), 125),
    ):
        now[0] = at
        await monitor.process_frame(frame, FrameDirection.UPSTREAM)
    now[0] = 135

    assert monitor.seconds_quiet() == 10


@pytest.mark.asyncio
async def test_extraction_reads_how_long_a_call_that_trailed_off_was_silent():
    call = scripted([text(OPENING), end_call("다시 연락드릴게요.")])

    await call.run()

    [note] = notes(call.asked[1])
    fact = f"event: {NOTE} {seconds(note)} seconds."
    history = build_conversation_history(call.context)
    assert fact in history.splitlines()
    assert "empty reply" not in history
    # The saved conversation is read again after the call.
    saved = LLMContext(messages=normalize_conversation(call.context))
    assert build_conversation_history(saved) == history


@pytest.mark.asyncio
async def test_the_model_can_end_a_dead_line_itself():
    call = scripted([text(OPENING), end_call("다시 연락드릴게요.")])

    context = await call.run()

    assert len(notes(call.asked[1])) == 1
    assert "".join(call.said).endswith("다시 연락드릴게요.")
    assert context["call_status"] == EndTaskReason.END_CALL.value


@pytest.mark.asyncio
async def test_a_line_left_quiet_ends_at_the_calls_own_limit():
    call = scripted([text(OPENING), *[text("")] * 9])
    call.engine.call_monitor.max_call_duration_seconds = 5
    call.engine.call_monitor._max_duration_end_task_callback = (
        call.engine.create_max_duration_callback()
    )

    async def nobody(call):
        while not call.engine.is_call_disposed():
            await call.task.queue_frame(HeartbeatFrame(timestamp=0))
            await asyncio.sleep(0.2)

    context = await call.run(nobody)

    assert len(call.asked) > 2
    assert "".join(call.said) == OPENING
    assert context["call_status"] == EndTaskReason.CALL_DURATION_EXCEEDED.value


@pytest.mark.asyncio
async def test_words_said_during_the_models_silent_turn_are_answered():
    call = scripted(
        [text(OPENING), text(MESSAGE * 5), text("네, 말씀하세요."), end_call()]
    )

    async def cuts_in(call):
        await call.until(lambda: len(call.asked) == 2)
        await call.hears("잠깐만요 지금 받았어요")

    await call.run(cuts_in)

    assert call.heard == ["잠깐만요 지금 받았어요"]
    assert "네, 말씀하세요." in "".join(call.said)
    # The silent turn may think; the turn that answers the person does not.
    assert call.may_think[:3] == [False, True, False]


@pytest.mark.asyncio
@pytest.mark.parametrize("wrapped", [False, True], ids=["plain", "behind_fallback"])
async def test_the_follow_up_after_a_tool_on_a_silent_line_may_think_too(wrapped):
    call = scripted([text(OPENING), end_call(None), text("")], wrapped=wrapped)

    await call.run()

    assert call.may_think == [False, True, True]


def behind_stand_in(steps):
    spare = [text("네, 여기 있어요."), text("네, 여기 있어요.")]
    return scripted(steps, wrapped=True, backup=spare)


@pytest.mark.asyncio
async def test_no_stand_in_answers_the_models_silence():
    call = behind_stand_in([text(OPENING), text(""), end_call("들어가세요.")])

    context = await call.run()

    assert "".join(call.said) == OPENING + "들어가세요."
    assert call.llm.fallback_metrics["started"] == 0
    assert context["call_status"] == EndTaskReason.END_CALL.value


@pytest.mark.asyncio
async def test_a_stand_in_still_covers_a_failure_on_silence():
    call = behind_stand_in([text(OPENING), FAILS, end_call("들어가세요.")])

    await call.run()

    assert "여기 있어요." in "".join(call.said)
    assert call.llm.fallback_metrics["started"] == 1


@pytest.mark.asyncio
async def test_an_empty_answer_to_speech_after_a_silence_is_still_a_failure():
    call = behind_stand_in([text(OPENING), text(""), text(""), end_call()])

    async def speaks_up(call):
        await call.until(lambda: len(call.asked) == 2)
        await asyncio.sleep(0.2)
        assert call.llm.fallback_metrics["started"] == 0
        await call.hears("여보세요 거기 있어요")

    await call.run(speaks_up)

    assert call.llm.fallback_metrics["started"] == 1
    assert "여기 있어요." in "".join(call.said)


def ask_lookup(words):
    """The model asks someone outside the call, in the background."""
    call = {"function_name": "lookup", "arguments": {}, "tool_call_id": "l1"}
    if words:
        return MockLLMService.create_mixed_chunks(text=words, **call)
    return MockLLMService.create_function_call_chunks(**call)


@pytest.mark.asyncio
@pytest.mark.parametrize("words", ["", "찾아볼게요."], ids=["tool_only", "with_words"])
async def test_silence_is_told_while_a_question_is_open(words):
    quiet = [text("")] * 3
    call = scripted(
        [text(OPENING), ask_lookup(words), *quiet, text("금요일이래요."), end_call()],
        wrapped=True,
        limit=60,  # three real silences: a loaded machine is not a stuck call
    )

    async def falls_silent(call):
        await call.until(lambda: call.said and not call.speaking)
        await call.hears("주차 되나요")
        await call.until(lambda: len(call.asked) == 5)
        await asyncio.sleep(0.2)
        call.looked_up.set()

    context = await call.run(falls_silent)

    waited = [seconds(note) for note in notes(call.asked[4])]
    assert waited == sorted(set(waited)) and len(waited) == 3
    assert "금요일이래요." in "".join(call.said)
    assert "friday" in str(call.asked[5])
    assert context["call_status"] == EndTaskReason.END_CALL.value


@pytest.mark.asyncio
async def test_an_answer_during_the_silent_turn_is_told():
    call = scripted(
        [text(OPENING), ask_lookup(""), text(""), text("금요일이래요."), end_call()],
        wrapped=True,
    )
    record = call.model.get_chat_completions

    async def answer_meanwhile(context):
        if len(call.asked) == 2:  # the turn silence asked for is on its way
            call.looked_up.set()
            await asyncio.sleep(0.1)
        return await record(context)

    call.model.get_chat_completions = answer_meanwhile

    async def falls_silent(call):
        await call.until(lambda: call.said and not call.speaking)
        await call.hears("주차 되나요")

    await call.run(falls_silent)

    assert "금요일이래요." in "".join(call.said)


@pytest.mark.asyncio
async def test_the_model_can_end_the_call_with_a_question_open():
    call = scripted(
        [text(OPENING), ask_lookup(""), end_call("다시 연락드릴게요.")], wrapped=True
    )

    async def falls_silent(call):
        await call.until(lambda: call.said and not call.speaking)
        await call.hears("주차 되나요")

    context = await call.run(falls_silent)

    assert "".join(call.said).endswith("다시 연락드릴게요.")
    assert context["call_status"] == EndTaskReason.END_CALL.value
    assert not call.looked_up.is_set()
