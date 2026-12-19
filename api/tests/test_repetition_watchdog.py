"""The repetition watchdog notes verbatim repeats into the inference's own context."""

import pytest
from pipecat.frames.frames import LLMContextFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.processors.aggregators.llm_context import LLMContext

from api.services.pipecat.repetition_watchdog import (
    RepetitionNoteMessage,
    RepetitionWatchdogProcessor,
    normalize_sentence,
    repeated_sentences,
    split_sentences,
)


def context_with(*messages):
    context = LLMContext()
    for message in messages:
        context.add_message(message)
    return context


async def run_through(processor, frame):
    pushed = []

    async def capture(out, direction):
        pushed.append(out)

    processor.push_frame = capture
    await processor.process_frame(frame, FrameDirection.DOWNSTREAM)
    return pushed


class TestHelpers:
    def test_normalization_drops_spaces_and_punctuation(self):
        assert normalize_sentence("전해 드릴게요.") == normalize_sentence("전해드릴게요")
        assert normalize_sentence("I'll pass that on.") == normalize_sentence(
            "ill pass that on"
        )

    def test_split_on_punctuation_and_newlines(self):
        assert split_sentences("안녕하세요. 무엇을 도와드릴까요?") == [
            "안녕하세요.",
            "무엇을 도와드릴까요?",
        ]
        assert split_sentences("one. two! three?") == ["one.", "two!", "three?"]

    def test_a_sentence_said_twice_is_repeated_once_is_not(self):
        repeated = repeated_sentences(
            [
                {"role": "assistant", "content": "네. 전해 드릴게요."},
                {"role": "user", "content": "전해 드릴게요."},
                {"role": "assistant", "content": "전해드릴게요. 곧 연락드릴게요."},
            ]
        )
        # The caller saying it does not count; spacing does not matter.
        assert list(repeated.values()) == ["전해 드릴게요."]

    def test_short_sentences_never_count(self):
        repeated = repeated_sentences(
            [
                {"role": "assistant", "content": "네. 알겠어요."},
                {"role": "assistant", "content": "네. 알겠어요."},
            ]
        )
        assert repeated == {}

    def test_list_content_is_read_like_a_string(self):
        repeated = repeated_sentences(
            [
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "I'll check and call back."}],
                },
                {"role": "assistant", "content": "I'll check and call back."},
            ]
        )
        assert len(repeated) == 1


class TestProcessor:
    @pytest.mark.asyncio
    async def test_a_repeat_appends_one_note_to_the_passing_context(self):
        processor = RepetitionWatchdogProcessor(language="ko")
        context = context_with(
            {"role": "assistant", "content": "전해 드릴게요."},
            {"role": "assistant", "content": "전해 드릴게요."},
        )
        pushed = await run_through(processor, LLMContextFrame(context=context))
        notes = [m for m in context.messages if isinstance(m, RepetitionNoteMessage)]
        assert len(notes) == 1
        assert "전해 드릴게요" in notes[0]["content"]
        assert notes[0]["role"] == "user"
        assert pushed and isinstance(pushed[-1], LLMContextFrame)

    @pytest.mark.asyncio
    async def test_no_repeat_means_no_note(self):
        processor = RepetitionWatchdogProcessor(language="ko")
        context = context_with(
            {"role": "assistant", "content": "전해 드릴게요."},
            {"role": "assistant", "content": "다른 말이에요."},
        )
        await run_through(processor, LLMContextFrame(context=context))
        assert not [m for m in context.messages if isinstance(m, RepetitionNoteMessage)]

    @pytest.mark.asyncio
    async def test_the_same_repeat_is_noted_once_across_inferences(self):
        processor = RepetitionWatchdogProcessor(language="en")
        context = context_with(
            {"role": "assistant", "content": "I'll pass that on."},
            {"role": "assistant", "content": "I'll pass that on."},
        )
        await run_through(processor, LLMContextFrame(context=context))
        context.add_message({"role": "assistant", "content": "I'll pass that on."})
        await run_through(processor, LLMContextFrame(context=context))
        notes = [m for m in context.messages if isinstance(m, RepetitionNoteMessage)]
        assert len(notes) == 1

    @pytest.mark.asyncio
    async def test_a_second_distinct_repeat_earns_a_second_note(self):
        processor = RepetitionWatchdogProcessor(language="en")
        context = context_with(
            {"role": "assistant", "content": "I'll pass that on."},
            {"role": "assistant", "content": "I'll pass that on."},
        )
        await run_through(processor, LLMContextFrame(context=context))
        context.add_message({"role": "assistant", "content": "Let me check that for you."})
        context.add_message({"role": "assistant", "content": "Let me check that for you."})
        await run_through(processor, LLMContextFrame(context=context))
        notes = [m for m in context.messages if isinstance(m, RepetitionNoteMessage)]
        assert len(notes) == 2
        assert "check that for you" in notes[-1]["content"]

    @pytest.mark.asyncio
    async def test_speculation_contexts_are_left_untouched(self):
        processor = RepetitionWatchdogProcessor(language="ko")
        context = context_with(
            {"role": "assistant", "content": "전해 드릴게요."},
            {"role": "assistant", "content": "전해 드릴게요."},
        )
        await run_through(processor, LLMContextFrame(context=context, speculation=True))
        assert not [m for m in context.messages if isinstance(m, RepetitionNoteMessage)]

    @pytest.mark.asyncio
    async def test_notes_are_capped(self):
        processor = RepetitionWatchdogProcessor(language="en")
        context = context_with()
        for index in range(5):
            line = f"This is sentence number {index} repeated."
            context.add_message({"role": "assistant", "content": line})
            context.add_message({"role": "assistant", "content": line})
            await run_through(processor, LLMContextFrame(context=context))
        notes = [m for m in context.messages if isinstance(m, RepetitionNoteMessage)]
        assert len(notes) == 3

    @pytest.mark.asyncio
    async def test_english_template_when_language_is_not_korean(self):
        processor = RepetitionWatchdogProcessor(language="en")
        context = context_with(
            {"role": "assistant", "content": "I'll pass that on."},
            {"role": "assistant", "content": "I'll pass that on."},
        )
        await run_through(processor, LLMContextFrame(context=context))
        note = [m for m in context.messages if isinstance(m, RepetitionNoteMessage)][0]
        assert note["content"].startswith("Note:")
