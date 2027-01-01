"""An end transition is a wish: whoever is on the line can still go on speaking.

The pipeline uses production's turn-start and mute strategies, so a short word
said over the goodbye is held and accepted as it would be on a real call.
"""

import asyncio
import time
from unittest.mock import AsyncMock, patch

import pytest
from pipecat.frames.frames import LLMContextFrame, TranscriptionFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMAssistantAggregatorParams,
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.tests import MockLLMService, MockTTSService
from pipecat.tests.mock_transport import MockTransport
from pipecat.transports.base_transport import TransportParams
from pipecat.utils.enums import EndTaskReason

from api.schemas.llm_fallback import ErrorCondition
from api.schemas.workflow_configurations import CallDispositionOption
from api.services.pipecat.agent_generation_processor import AgentGenerationProcessor
from api.services.pipecat.fallback_llm import FallbackLLMProcessor, FallbackRoute
from api.services.pipecat.run_pipeline import (
    _create_non_realtime_user_turn_strategies,
    _create_user_mute_strategies,
)
from api.services.workflow.conversation_history import build_conversation_history
from api.services.workflow.dto import (
    EdgeDataDTO,
    EndCallNodeData,
    ExtractionVariableDTO,
    Position,
    ReactFlowDTO,
    RFEdgeDTO,
    RFNodeDTO,
    StartCallNodeData,
)
from api.services.workflow.conversation_history import OverSpeechMessage
from api.services.workflow.pipecat_engine import PipecatEngine
from api.services.workflow.pipecat_engine_variable_extractor import (
    VariableExtractionManager,
)
from api.services.workflow.workflow_graph import WorkflowGraph
from api.tests.pipecat_test_utils import run_engine_test_pipeline

IDLE = 1.0
# The turn-start settings the phone workflows run with.
TURNS = {"turn_start_min_words": 2, "turn_start_ack_filter": True}
ANSWER = "네, 듣고 있어요."
NOTE = "Nobody has spoken for"


def workflow(refusal: bool, extract: bool = False) -> WorkflowGraph:
    at = Position(x=0, y=0)
    return WorkflowGraph(
        ReactFlowDTO(
            nodes=[
                RFNodeDTO(
                    id="talk",
                    type="startCall",
                    position=at,
                    data=StartCallNodeData(
                        name="talk",
                        prompt="talk",
                        allow_interrupt=True,
                        extraction_enabled=extract,
                        extraction_variables=[
                            ExtractionVariableDTO(name="topic", type="string")
                        ],
                    ),
                ),
                # An end node does not allow interruption; a wished end still
                # mutes nobody.
                RFNodeDTO(
                    id="bye",
                    type="endCall",
                    position=at,
                    data=EndCallNodeData(
                        name="bye", prompt="say goodbye", ends_at_once=refusal
                    ),
                ),
            ],
            edges=[
                RFEdgeDTO(
                    id="talk-bye",
                    source="talk",
                    target="bye",
                    data=EdgeDataDTO(label="end_call", condition="nothing is left"),
                )
            ],
        )
    )


def end_call(words: str | None = "네, 말씀하세요."):
    if words is None:
        return MockLLMService.create_function_call_chunks("end_call", {}, "c1")
    return MockLLMService.create_mixed_chunks(
        text=words, function_name="end_call", arguments={}, tool_call_id="c1"
    )


def end_call_beside_a_tool():
    calls = MockLLMService.create_multiple_function_call_chunks(
        [
            {"name": "note", "arguments": {}, "tool_call_id": "n1"},
            {"name": "end_call", "arguments": {}, "tool_call_id": "c1"},
        ]
    )
    return MockLLMService.create_text_chunks("네, 말씀하세요.")[:-1] + calls


FAILS = "the model fails"


class Model(MockLLMService):
    async def get_chat_completions(self, context):
        if self._get_current_chunks() == FAILS:
            self._advance_step()
            raise RuntimeError("model unavailable")
        return await super().get_chat_completions(context)


class Call:
    def __init__(
        self,
        steps,
        *,
        wrapped=False,
        refusal=False,
        idle=IDLE,
        backup=(),
        extract=False,
        limit=10.0,  # how long a step, or the call, may take before it is stuck
    ):
        self.limit = limit
        self.model = Model(
            mock_steps=steps, chunk_delay=0.05, enable_direct_mode=wrapped
        )
        llm = self.model
        if wrapped:
            self.spare = spare = MockLLMService(
                mock_steps=list(backup), enable_direct_mode=True
            )
            llm = FallbackLLMProcessor(
                self.model,
                routes=[FallbackRoute(ErrorCondition(type="error"), spare)],
            )

        async def note(params):
            await params.result_callback({"status": "ok"})

        llm.register_function("note", note)
        self.looked_up = asyncio.Event()

        async def lookup(params):
            await self.looked_up.wait()
            await params.result_callback({"answer": "friday"})

        llm.register_function("lookup", lookup, cancel_on_interruption=False)
        tts = MockTTSService(mock_audio_duration_ms=800, frame_delay=0)
        self.transport = MockTransport(
            generate_audio=True,
            params=TransportParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                audio_out_end_silence_secs=0,
            ),
        )
        self.llm, self.context = llm, LLMContext()
        self.engine = engine = PipecatEngine(
            llm=llm,
            context=self.context,
            workflow=workflow(refusal, extract),
            call_dispositions=(
                [CallDispositionOption(code="asked", description="Asked")]
                if extract
                else None
            ),
            defer_final_extraction=extract,
            call_context_vars={},
            workflow_run_id=1,
        )
        pair = LLMContextAggregatorPair(
            self.context,
            assistant_params=LLMAssistantAggregatorParams(),
            user_params=LLMUserAggregatorParams(
                user_turn_strategies=_create_non_realtime_user_turn_strategies(
                    TURNS, uses_external_turns=False
                ),
                should_interrupt=engine.should_interrupt_user_turn,
                user_mute_strategies=_create_user_mute_strategies(engine, None),
                user_idle_timeout=0,
            ),
        )
        self.task = PipelineWorker(
            Pipeline(
                [
                    self.transport.input(),
                    pair.user(),
                    engine.call_monitor,
                    llm,
                    AgentGenerationProcessor(
                        generation_started_callback=engine.create_generation_started_callback(),
                        llm_text_frame_callback=engine.create_llm_text_frame_callback(),
                    ),
                    tts,
                    self.transport.output(),
                    pair.assistant(),
                ]
            ),
            enable_rtvi=False,
        )
        engine.call_worker = self.task
        pair.assistant().add_event_handler(
            "on_assistant_turn_stopped", engine.tell_unheard
        )
        engine.call_monitor.bind_user(pair.user(), idle_timeout=idle)
        self.said: list[str] = []
        self.speaking = False
        self.stopped_at = 0.0
        self.transport.output().add_event_handler("on_before_push_frame", self._out)

    def _out(self, _processor, frame):
        name = type(frame).__name__
        if name == "BotStartedSpeakingFrame":
            self.speaking = True
        elif name == "BotStoppedSpeakingFrame":
            self.speaking = False
            self.stopped_at = time.monotonic()
        elif name == "TTSTextFrame":
            self.said.append(frame.text)

    async def until(self, condition):
        async with asyncio.timeout(self.limit):
            while not condition():
                await asyncio.sleep(0.01)

    async def hears(self, words):
        await self.task.queue_frame(TranscriptionFrame(words, "u", "now"))

    async def run(self, person=None):
        async def ready():
            await self.engine.set_node("talk")
            speaker.append(asyncio.create_task(person(self) if person else idle()))
            await self.llm.queue_frame(LLMContextFrame(self.context))

        async def idle():
            return None

        speaker: list[asyncio.Task] = []
        with patch(
            "api.db:db_client.get_organization_id_by_workflow_run_id",
            new_callable=AsyncMock,
            return_value=1,
        ):
            await run_engine_test_pipeline(
                self.task,
                self.engine,
                self.transport,
                on_ready=ready,
                timeout=self.limit,
            )
        await speaker[0]
        self.ended_at = time.monotonic()
        return await self.engine.get_gathered_context()

    @property
    def heard(self):
        return [
            m["content"] for m in self.context.get_messages() if m.get("role") == "user"
        ]


def speaks(words, when):
    async def person(call):
        await call.until(lambda: when(call))
        await asyncio.sleep(0.2)
        await call.hears(words)

    return person


def over_the_goodbye(call):
    return call.speaking


def after_the_wish(call):
    return call.engine.end_wished


def after_the_goodbye(call):
    return call.engine.end_wished and call.said and not call.speaking


@pytest.fixture(params=[False, True], ids=["plain", "behind_fallback"])
def wrapped(request):
    return request.param


@pytest.mark.asyncio
@pytest.mark.parametrize("when", [over_the_goodbye, after_the_wish, after_the_goodbye])
async def test_the_person_goes_on_and_is_answered(wrapped, when):
    call = Call(
        [
            end_call(),
            MockLLMService.create_text_chunks(ANSWER),
            end_call("네, 들어가세요."),
        ],
        wrapped=wrapped,
    )
    await call.run(speaks("나도 할 말 있어요", when))

    assert call.heard == ["나도 할 말 있어요"]
    assert ANSWER in "".join(call.said)
    # The talk went on: the silence after it asks the model; no old wish ends it.
    assert call.model.get_current_step() == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("word", ["저기", "네"])
async def test_one_word_over_the_goodbye_is_answered(wrapped, word):
    call = Call(
        [end_call(), MockLLMService.create_text_chunks(ANSWER)], wrapped=wrapped
    )
    await call.run(speaks(word, over_the_goodbye))

    assert call.heard == [word]
    assert ANSWER in "".join(call.said)


@pytest.mark.asyncio
async def test_an_acknowledgement_over_the_goodbye_takes_the_wish_back(wrapped):
    # It does not stop the goodbye, and is its turn once the goodbye is over.
    call = Call(
        [
            end_call(),
            MockLLMService.create_text_chunks(ANSWER),
            end_call("네, 들어가세요."),
        ],
        wrapped=wrapped,
    )
    call.engine.call_monitor.response_timeout = 4.0

    async def person(call):
        await call.until(lambda: call.speaking)
        await asyncio.sleep(0.3)
        await call.hears("네네")

    context = await call.run(person)

    assert ANSWER in "".join(call.said)
    assert context["call_status"] != EndTaskReason.PIPELINE_ERROR.value


@pytest.mark.asyncio
async def test_an_end_beside_another_tool_can_be_taken_back(wrapped):
    call = Call(
        [end_call_beside_a_tool(), MockLLMService.create_text_chunks(ANSWER)],
        wrapped=wrapped,
    )
    await call.run(speaks("하나 더 있어요", over_the_goodbye))

    assert call.heard == ["하나 더 있어요"]
    assert ANSWER in "".join(call.said)


@pytest.mark.asyncio
async def test_a_goodbye_generated_for_a_wordless_end_can_be_answered(wrapped):
    call = Call(
        [
            end_call(None),
            MockLLMService.create_text_chunks("좋은 하루 보내세요."),
            MockLLMService.create_text_chunks(ANSWER),
        ],
        wrapped=wrapped,
    )
    await call.run(speaks("잠시만 더 여쭐게요", over_the_goodbye))

    assert call.heard == ["잠시만 더 여쭐게요"]
    assert ANSWER in "".join(call.said)


@pytest.mark.asyncio
async def test_thanks_after_the_goodbye_then_silence_is_end_call(wrapped):
    call = Call(
        [end_call("좋은 하루 보내세요."), end_call("네, 들어가세요.")], wrapped=wrapped
    )
    context = await call.run(speaks("네, 감사합니다", after_the_goodbye))

    assert "네, 들어가세요." in "".join(call.said)
    assert context["call_status"] == EndTaskReason.END_CALL.value


@pytest.mark.asyncio
@pytest.mark.parametrize("words", ["네, 말씀하세요.", None])
async def test_no_answer_to_the_goodbye_is_end_call_without_a_reminder(wrapped, words):
    goodbye = [MockLLMService.create_text_chunks("좋은 하루 보내세요.")]
    call = Call([end_call(words), *([] if words else goodbye)], wrapped=wrapped)
    context = await call.run()

    assert context["call_status"] == EndTaskReason.END_CALL.value
    assert "".join(call.said) == (words or "좋은 하루 보내세요.")
    assert call.ended_at - call.stopped_at >= IDLE * 0.9


@pytest.mark.asyncio
async def test_an_open_background_question_does_not_hold_end_call():
    call = Call([end_call()])

    async def person(call):
        await call.until(lambda: call.engine.end_wished)
        call.engine.call_monitor._background_tools["q"] = call.llm

    context = await call.run(person)

    assert context["call_status"] == EndTaskReason.END_CALL.value


@pytest.mark.asyncio
async def test_a_hang_up_after_the_goodbye_is_user_hangup():
    call = Call([end_call()], idle=30)

    async def person(call):
        await call.until(lambda: after_the_goodbye(call))
        await call.engine.end_call_with_reason(
            EndTaskReason.USER_HANGUP.value, abort_immediately=True
        )

    context = await call.run(person)

    assert context["call_status"] == EndTaskReason.USER_HANGUP.value


@pytest.mark.asyncio
@pytest.mark.parametrize("words", [None, "네, 알겠어요."])
async def test_a_refusal_says_its_own_sentence_hears_nothing_and_is_end_call(
    wrapped, words
):
    sentence = "이 전화에서는 녹음을 끌 수 없어 지금 통화를 마칠게요."
    call = Call(
        [end_call(words), MockLLMService.create_text_chunks(sentence)],
        wrapped=wrapped,
        refusal=True,
        idle=30,
    )

    async def person(call):
        await call.until(lambda: sentence[:5] in "".join(call.said) and call.speaking)
        await call.hears("잠깐만 더 얘기할게요")

    context = await call.run(person)

    assert "".join(call.said) == (words or "") + sentence
    assert call.heard == []
    assert call.model.get_current_step() == 2
    assert context["call_status"] == EndTaskReason.END_CALL.value


GOODBYE = "좋은 하루 보내세요."
NOTHING = MockLLMService.create_text_chunks("")


@pytest.mark.asyncio
@pytest.mark.parametrize("closed_before", [False, True])
async def test_a_wordless_end_answered_with_nothing_waits_and_ends_once(
    wrapped, closed_before
):
    first = [end_call(None), MockLLMService.create_text_chunks(GOODBYE)]
    steps = [*(first if closed_before else []), end_call(None), NOTHING]
    call = Call(steps, wrapped=wrapped)
    reminders = AsyncMock(wraps=call.engine.end_call_with_reason)
    call.engine.end_call_with_reason = reminders
    person = speaks("네, 감사합니다", after_the_goodbye) if closed_before else None
    started = time.monotonic()
    context = await call.run(person)

    assert call.model.get_current_step() == len(steps)
    assert "".join(call.said) == (GOODBYE if closed_before else "")
    assert context["call_status"] == EndTaskReason.END_CALL.value
    assert reminders.await_count == 1
    assert call.ended_at - max(call.stopped_at, started) >= IDLE * 0.9


@pytest.mark.asyncio
async def test_a_closing_asked_for_is_played_once_then_the_call_ends(wrapped):
    call = Call(
        [end_call(None), MockLLMService.create_text_chunks(GOODBYE)], wrapped=wrapped
    )
    context = await call.run()

    assert "".join(call.said) == GOODBYE
    assert call.model.get_current_step() == 2
    assert context["call_status"] == EndTaskReason.END_CALL.value


@pytest.mark.asyncio
async def test_words_beside_an_earlier_end_do_not_stand_for_a_later_goodbye(wrapped):
    call = Call(
        [
            end_call("메모해 둘게요."),
            MockLLMService.create_text_chunks(ANSWER),
            MockLLMService.create_text_chunks("네, 그렇게 할게요."),
            end_call(None),
            MockLLMService.create_text_chunks(GOODBYE),
        ],
        wrapped=wrapped,
    )

    async def person(call):
        for words, after in (
            ("나도 할 말 있어요", "메모"),
            ("하나 더 있어요", ANSWER[-4:]),
            ("이제 다 됐어요", "할게요."),
        ):
            await call.until(lambda: after in "".join(call.said) and not call.speaking)
            await asyncio.sleep(0.2)
            await call.hears(words)

    context = await call.run(person)

    assert "".join(call.said).endswith(GOODBYE)
    assert call.model.get_current_step() == 5
    assert context["call_status"] == EndTaskReason.END_CALL.value


@pytest.mark.asyncio
async def test_a_goodbye_cut_off_is_said_again_for_a_wordless_end(wrapped):
    call = Call(
        [
            end_call(None),
            MockLLMService.create_text_chunks("좋은 하루 보내세요."),
            end_call(None),
            MockLLMService.create_text_chunks("들어가세요."),
        ],
        wrapped=wrapped,
    )
    context = await call.run(speaks("아직 말할 게 있어요", over_the_goodbye))

    assert "들어가세요." in "".join(call.said)
    assert context["call_status"] == EndTaskReason.END_CALL.value


@pytest.mark.asyncio
async def test_an_interrupted_answer_tells_the_model_what_was_not_played(wrapped):
    answer = "방문은 목요일 오후에 가능해요. 주차할 곳이 있는지도 알려 주세요."
    call = Call(
        [
            MockLLMService.create_text_chunks(answer),
            MockLLMService.create_text_chunks(ANSWER),
            end_call("네, 들어가세요."),
        ],
        wrapped=wrapped,
    )
    await call.run(speaks("잠깐만 그날은 안 돼요", over_the_goodbye))

    told = [
        m["content"]
        for m in call.context.get_messages()
        if m.get("role") == "developer" and "cut off" in m["content"]
    ]
    assert len(told) == 1
    assert answer in told[0]


def look_up_then_end():
    return [
        MockLLMService.create_mixed_chunks(
            text="찾아볼게요.", function_name="lookup", arguments={}, tool_call_id="l1"
        ),
        end_call(),
    ]


async def ends_while_a_question_is_open(call):
    await call.until(lambda: "찾아" in "".join(call.said) and not call.speaking)
    await asyncio.sleep(0.2)
    await call.hears("네, 부탁드려요")
    await call.until(lambda: after_the_goodbye(call) and "말씀" in "".join(call.said))
    await asyncio.sleep(0.2)
    call.looked_up.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["", "금요일로 확인됐어요."])
async def test_a_background_result_during_the_wish_then_silence_ends(wrapped, answer):
    call = Call(
        [*look_up_then_end(), MockLLMService.create_text_chunks(answer)],
        wrapped=wrapped,
    )
    call.engine.call_monitor.response_timeout = 4.0
    context = await call.run(ends_while_a_question_is_open)

    assert call.model.get_current_step() == 3
    assert "".join(call.said).endswith("말씀하세요." + answer)
    assert context["call_status"] == EndTaskReason.END_CALL.value


@pytest.mark.asyncio
@pytest.mark.parametrize("backup", [True, False])
async def test_a_failed_generation_during_the_wish_is_not_an_answer(backup):
    goodbye = MockLLMService.create_text_chunks(GOODBYE)
    call = Call(
        [end_call(None), FAILS],
        wrapped=backup,
        backup=[goodbye] if backup else (),
    )
    call.engine.call_monitor.response_timeout = 3.0
    context = await call.run()

    assert "".join(call.said) == (GOODBYE if backup else "")
    assert (
        context["call_status"]
        == (EndTaskReason.END_CALL if backup else EndTaskReason.PIPELINE_ERROR).value
    )


async def speaks_over_the_refusal(call):
    await call.until(lambda: call.speaking)
    await asyncio.sleep(0.2)
    await call.hears("그리고 지금 녹음도 지워 주세요")


@pytest.mark.asyncio
async def test_a_refusal_the_model_called_is_not_talked_out_of(wrapped):
    sentence = "이 전화에서는 녹음을 끌 수 없어 지금 통화를 마칠게요."
    call = Call(
        [end_call("네, 알겠어요."), MockLLMService.create_text_chunks(sentence)],
        wrapped=wrapped,
        refusal=True,
        idle=30,
    )
    context = await call.run(speaks_over_the_refusal)

    assert "".join(call.said) == "네, 알겠어요." + sentence
    assert call.heard == []
    assert "bye" in context["nodes_visited"]
    assert context["call_status"] == EndTaskReason.END_CALL.value


@pytest.mark.asyncio
async def test_a_hang_up_right_after_the_refusal_keeps_the_node_visited(wrapped):
    call = Call([end_call("네, 알겠어요.")], wrapped=wrapped, refusal=True, idle=30)

    async def person(call):
        await call.until(lambda: call.engine._mute_pipeline)
        await call.engine.end_call_with_reason(
            EndTaskReason.USER_HANGUP.value, abort_immediately=True
        )

    context = await call.run(person)

    assert "bye" in context["nodes_visited"]
    assert context["call_status"] == EndTaskReason.USER_HANGUP.value


@pytest.mark.asyncio
async def test_an_ordinary_end_is_still_held_for_its_words(wrapped):
    call = Call(
        [end_call("네, 알겠어요."), MockLLMService.create_text_chunks(ANSWER)],
        wrapped=wrapped,
    )
    context = await call.run(speaks_over_the_refusal)

    assert "bye" not in context["nodes_visited"]
    assert ANSWER in "".join(call.said)


@pytest.mark.asyncio
@pytest.mark.parametrize("refusal", [True, False])
async def test_a_refused_call_is_not_read_again(wrapped, refusal):
    call = Call(
        [end_call(None), MockLLMService.create_text_chunks(GOODBYE)],
        wrapped=wrapped,
        refusal=refusal,
        extract=True,
    )
    with patch.object(
        VariableExtractionManager,
        "_perform_extraction",
        new_callable=AsyncMock,
        return_value={},
    ) as extraction:
        context = await call.run()

    final = call.engine.final_extraction_logs()["final_extraction"]
    assert "".join(call.said) == GOODBYE
    assert context.get("recording_refused", False) is refusal
    # A wished end leaves the node: the call's end reads it, once and whole.
    assert extraction.await_count == 0
    assert [r["node_id"] for r in final["requests"]] == ([] if refusal else ["talk"])
    assert bool(final["disposition"]["options"]) is not refusal
    assert call.engine.final_extraction_metadata()["status"] == (
        "skipped" if refusal else "pending"
    )


@pytest.mark.asyncio
async def test_extraction_reads_an_answer_that_arrived_after_more_talk():
    call = Call(
        [
            MockLLMService.create_mixed_chunks(
                text="찾아볼게요.",
                function_name="lookup",
                arguments={},
                tool_call_id="l1",
            ),
            MockLLMService.create_text_chunks("네, 말씀하세요."),
            MockLLMService.create_text_chunks("금요일이래요."),
            end_call("들어가세요."),
        ]
    )

    async def person(call):
        await call.until(lambda: "찾아" in "".join(call.said) and not call.speaking)
        await call.hears("그리고 주차도 되나요")
        await call.until(lambda: "말씀" in "".join(call.said))
        call.looked_up.set()

    await call.run(person)

    history = build_conversation_history(call.context)
    final = '[Tool Response: lookup]\nResponse: {"answer": "friday"}'
    assert history.index("주차도") < history.index(final)
    # Of the silence note only the fact is read, not the choice it offered.
    assert f"event: {NOTE}" in history
    assert "empty reply" not in history
    assert any(NOTE in str(m.get("content")) for m in call.context.get_messages())


def asked(call):
    """What each request to the model was given: its prompt, tools and talk."""
    requests = []
    generate = call.model.get_chat_completions

    async def record(context):
        requests.append(
            (
                call.model._settings.system_instruction,
                [tool.name for tool in context.tools.standard_tools],
                [dict(m) for m in context.get_messages()],
            )
        )
        return await generate(context)

    call.model.get_chat_completions = record
    return requests


@pytest.mark.asyncio
async def test_a_wordless_end_is_asked_once_for_its_last_words_with_the_whole_call():
    call = Call([end_call(None), MockLLMService.create_text_chunks(GOODBYE)])
    requests = asked(call)

    context = await call.run()

    [first, last] = [(prompt, tools) for prompt, tools, _ in requests]
    assert first == last and last[0].startswith("talk")
    assert last[1] == ["end_call"]
    assert "say goodbye" in str(requests[-1][2])
    assert "".join(call.said) == GOODBYE
    assert context["call_status"] == EndTaskReason.END_CALL.value
    assert context["nodes_visited"] == ["talk", "bye"]


@pytest.mark.asyncio
async def test_an_end_said_with_words_is_one_request():
    call = Call([end_call(GOODBYE)])
    requests = asked(call)

    await call.run()

    assert len(requests) == 1
    assert "".join(call.said) == GOODBYE


@pytest.mark.asyncio
async def test_a_wish_that_already_stands_asks_for_no_further_turn():
    call = Call([end_call(None), end_call(None)])
    requests = asked(call)

    context = await call.run()

    assert len(requests) == 2
    assert context["call_status"] == EndTaskReason.END_CALL.value


@pytest.mark.asyncio
async def test_a_mailbox_that_is_ended_without_a_word_is_still_told_why():
    reason = "주문하신 지갑이 나왔다고 알려 드려요."
    # Nothing to the opening, the announcement and the beep; then silence.
    call = Call(
        [
            *[MockLLMService.create_text_chunks("")] * 3,
            end_call(None),
            MockLLMService.create_text_chunks(GOODBYE),
        ],
        wrapped=True,
    )
    call.engine.active_agent.workflow.nodes["talk"].prompt = reason
    requests = asked(call)

    async def mailbox(call):
        await call.hears("연결이 되지 않아 음성사서함으로 연결됩니다")
        await call.hears("삐 소리 후 말씀해 주세요")

    await call.run(mailbox)

    prompt, _, messages = requests[-1]
    assert prompt.startswith(reason)
    assert any(str(m.get("content")).startswith(NOTE) for m in messages)
    assert "".join(call.said) == GOODBYE


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [ANSWER, ""], ids=["answered", "left_unanswered"])
async def test_words_that_did_not_stop_the_ai_are_its_next_turn(wrapped, reply):
    question = "내일 오전에 방문해도 될까요?"
    call = Call(
        [
            MockLLMService.create_text_chunks(question),
            MockLLMService.create_text_chunks(reply),
            end_call("네, 들어가세요."),
        ],
        wrapped=wrapped,
    )
    context = await call.run(speaks("네네", lambda call: call.speaking))

    assert call.heard == ["네네"]
    said, note, words = [
        m for m in call.context.get_messages() if m.get("role") != "system"
    ][:3]
    assert (said["content"], note["content"], words["content"]) == (
        question,
        OverSpeechMessage()["content"],
        "네네",
    )
    assert "".join(call.said) == question + reply + "네, 들어가세요."
    if wrapped:
        assert call.spare.get_current_step() == 0  # nothing stood in
    assert context["call_status"] == EndTaskReason.END_CALL.value


@pytest.mark.asyncio
async def test_a_call_ends_after_an_acknowledgement_of_its_goodbye(wrapped):
    call = Call(
        [end_call(), NOTHING, end_call("네, 들어가세요.")],
        wrapped=wrapped,
    )
    context = await call.run(speaks("네", over_the_goodbye))

    assert call.heard == ["네"]
    assert call.model.get_current_step() == 3
    assert context["call_status"] == EndTaskReason.END_CALL.value


@pytest.mark.asyncio
@pytest.mark.parametrize("last", ["", ANSWER], ids=["nothing_more", "last_words"])
async def test_a_wordless_end_after_their_silence_waits_no_second_time(wrapped, last):
    call = Call(
        [
            MockLLMService.create_text_chunks(GOODBYE),
            end_call(None),
            MockLLMService.create_text_chunks(last),
        ],
        wrapped=wrapped,
    )
    context = await call.run()

    assert call.model.get_current_step() == 3  # its last words are still asked for
    assert "".join(call.said) == GOODBYE + last
    assert context["call_status"] == EndTaskReason.END_CALL.value
    # Nothing more: no second silence. Last words: one silence after them.
    wait = call.ended_at - call.stopped_at
    assert IDLE * 0.9 <= wait < IDLE * 1.8
