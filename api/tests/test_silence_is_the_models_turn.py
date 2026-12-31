"""On silence the model is told how long it has lasted and decides what follows."""

import asyncio

import pytest
from pipecat.frames.frames import HeartbeatFrame
from pipecat.tests import MockLLMService
from pipecat.utils.enums import EndTaskReason

from api.tests.test_end_is_a_wish import FAILS, Call, end_call

IDLE = 1.0
NOTE = "The other side has said nothing for"
OPENING = "안녕하세요, 지금 통화 괜찮으세요?"
MAILBOX = "연결이 되지 않아 음성사서함으로 연결됩니다."
MESSAGE = "주문하신 지갑이 나왔어요."


def text(words):
    return MockLLMService.create_text_chunks(words)


def scripted(steps, **kwargs):
    """A call whose model records what each of its requests was asked to read."""
    call = Call(steps, idle=IDLE, **kwargs)
    call.asked = []
    generate = call.model.get_chat_completions

    async def record(context):
        call.asked.append([dict(m) for m in context.get_messages()])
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


@pytest.mark.asyncio
async def test_the_context_holds_one_silence_note_the_latest():
    quiet = [text("")] * 3
    call = scripted(
        [text(OPENING), *quiet, text("네, 적었어요."), end_call("들어가세요.")]
    )

    async def looking(call):
        await call.until(lambda: len(call.asked) == 4)
        await asyncio.sleep(0.2)
        await call.hears("주소 찾았어요")

    await call.run(looking)

    def note(seconds):
        return f"{NOTE} {seconds} seconds. An empty reply leaves the line quiet."

    # Three silences in a row: each request holds only the newest length.
    assert [[m["content"] for m in notes(a)] for a in call.asked[1:4]] == [
        [note(1)],
        [note(2)],
        [note(3)],
    ]
    # A new silence after speech: the old note is gone, the new one is last.
    assert [m["content"] for m in notes(call.asked[5])] == [note(1)]
    assert [m["role"] for m in call.asked[5]][-3:] == [
        "user",
        "assistant",
        "developer",
    ]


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
