"""Break exact-repeat loops in what the agent says.

pipecat has no repetition guard: the aggregator writes whatever the model
generates into the context, and a model that settles on one sentence says it
again every turn. This processor reads each inference's context frame as it
passes, and when the agent has already said a sentence verbatim it appends a
control note to that very context before the frame moves on, so the inference
starting right then is told not to repeat it. Speech is never suppressed: a
dropped sentence would be silence on the line, and a note in context breaks
the loop after at most one extra repetition.
"""

import re
from collections import Counter

from pipecat.frames.frames import Frame, LLMContextFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

# A sentence ends at closing punctuation or a line break; the models write
# punctuation even in casual Korean speech.
_SENTENCE_END = re.compile(r"(?<=[.!?。！？…])\s+|\n+")
_STRIP = re.compile(r"[\s,.!?。！？…\"'「」『』\"'()\-~…]+")

MIN_SENTENCE_CHARS = 5
MIN_OCCURRENCES = 2
MAX_NOTES = 3

_TEMPLATES = {
    "ko": (
        "안내: 이 통화에서 이미 그대로 말한 문장이에요: {sentences}. "
        "같은 문장을 반복하지 말고, 다른 표현으로 대화를 이어가세요."
    ),
    "en": (
        "Note: you have already said these exact sentences on this call: "
        "{sentences}. Do not repeat them; move the conversation forward in "
        "different words."
    ),
}


def normalize_sentence(sentence: str) -> str:
    """Lowercase letters with every space and punctuation mark removed."""
    return _STRIP.sub("", sentence).lower()


def split_sentences(text: str) -> list[str]:
    return [part for part in _SENTENCE_END.split(text) if part.strip()]


def _message_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part["text"]
            for part in content
            if isinstance(part, dict)
            and part.get("type") == "text"
            and isinstance(part.get("text"), str)
        )
    return ""


def repeated_sentences(
    messages: list,
    *,
    min_chars: int = MIN_SENTENCE_CHARS,
    min_occurrences: int = MIN_OCCURRENCES,
) -> dict[str, str]:
    """Normalized -> original form of assistant sentences said more than once."""
    counts: Counter[str] = Counter()
    original: dict[str, str] = {}
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        for sentence in split_sentences(_message_text(message.get("content"))):
            normalized = normalize_sentence(sentence)
            if len(normalized) < min_chars:
                continue
            counts[normalized] += 1
            original.setdefault(normalized, sentence.strip())
    return {
        normalized: original[normalized]
        for normalized, count in counts.items()
        if count >= min_occurrences
    }


class RepetitionNoteMessage(dict):
    """A control note the agent reads, never the caller's or the agent's speech.

    Handoff transcripts skip it through this class rather than by matching
    its wording.
    """

    def __init__(self, content: str):
        super().__init__(role="user", content=content)


class RepetitionWatchdogProcessor(FrameProcessor):
    """Tell the inference starting now which sentences it must not repeat.

    One instance rides with the call pipeline for the whole call, so its
    memory spans every agent visit. Speech frames pass through untouched.
    """

    def __init__(self, *, language: str | None = None, **kwargs):
        super().__init__(**kwargs)
        self._template = _TEMPLATES["ko" if (language or "").startswith("ko") else "en"]
        self._noted: set[str] = set()
        self._notes_sent = 0

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if (
            isinstance(frame, LLMContextFrame)
            and not frame.speculation
            and self._notes_sent < MAX_NOTES
        ):
            repeated = repeated_sentences(frame.context.messages)
            fresh = {
                normalized: sentence
                for normalized, sentence in repeated.items()
                if normalized not in self._noted
            }
            if fresh:
                self._noted.update(fresh)
                listed = ", ".join(f"'{sentence}'" for sentence in list(fresh.values())[:3])
                frame.context.add_message(
                    RepetitionNoteMessage(self._template.format(sentences=listed))
                )
                self._notes_sent += 1

        await self.push_frame(frame, direction)
