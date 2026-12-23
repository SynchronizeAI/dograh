import asyncio
from types import SimpleNamespace

import pytest
from pipecat.audio.vad.vad_analyzer import VADState
from pipecat.frames.frames import EndFrame, InputAudioRawFrame
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.tests.mock_transport import MockTransport
from pipecat.tests.utils import run_test
from pipecat.transports.base_transport import TransportParams

from api.schemas.answer_supervisor import resolve_answer_supervisor_config
from api.services.pipecat.call_opening import CallerAudioHold
from api.services.pipecat.pipeline_builder import (
    build_pipeline,
    build_realtime_pipeline,
)
from api.services.pipecat.processors.answer_supervisor import AnswerSupervisor
from api.services.pipecat.run_pipeline import _create_user_mute_strategies
from api.services.pipecat.worker_runner import run_pipeline_worker
from api.services.workflow.pipecat_engine import PipecatEngine
from pipecat.tests import MockLLMService, MockTTSService

SPOKEN = b"\x01\x02" * 320
SILENT = bytes(640)


class Heard(FrameProcessor):
    def __init__(self):
        super().__init__()
        self.audio: list[bytes] = []

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, InputAudioRawFrame):
            self.audio.append(frame.audio)
        await self.push_frame(frame, direction)


def caller_speaks():
    return InputAudioRawFrame(SPOKEN, 16000, 1)


class Line:
    def __init__(self):
        self.state = VADState.QUIET
        self.sample_rate = None
        self.audio: list[bytes] = []

    def set_sample_rate(self, sample_rate):
        self.sample_rate = sample_rate

    async def analyze_audio(self, audio):
        self.audio.append(audio)
        return self.state

    async def cleanup(self):
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize("delayed_start", [None, 0.05], ids=["answered", "placed"])
@pytest.mark.parametrize(
    "greeting, notice, recorded",
    [(True, True, "played"), (False, True, "fallback"), (False, False, "failed")],
)
async def test_caller_is_heard_only_after_the_notice(
    simple_workflow, delayed_start, greeting, notice, recorded
):
    node = simple_workflow.nodes[simple_workflow.start_node_id]
    node.delayed_start = delayed_start is not None
    node.delayed_start_duration = delayed_start
    node.greeting_type = "audio"
    node.greeting = None
    node.greeting_recording_id = "9"
    node.allow_greeting_interrupt = False
    context = LLMContext()
    llm = MockLLMService(mock_steps=[], chunk_delay=0.001)
    transport = MockTransport(
        params=TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=16000,
            audio_out_sample_rate=16000,
            audio_out_end_silence_secs=0,
        )
    )
    engine = PipecatEngine(
        llm=llm,
        workflow=simple_workflow,
        context=context,
        call_context_vars={},
        workflow_run_id=1,
    )
    engine.set_transport_output(transport.output())
    fetching, fetched = asyncio.Event(), asyncio.Event()

    async def fetch(recording_pk=None, recording_id=None):
        fetching.set()
        await fetched.wait()
        if greeting if recording_pk == 9 else notice:
            return SimpleNamespace(audio=b"\0\0" * 640, transcript="Recorded.")
        return None

    engine.set_fetch_recording_audio(fetch)
    supervisor = AnswerSupervisor(
        resolve_answer_supervisor_config(
            {"opening_notice": {"recording_id": "notice"}},
            is_realtime=False,
            start_node=node,
        ),
        context=context,
    )
    aggregators = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            user_mute_strategies=_create_user_mute_strategies(engine, supervisor),
        ),
    )
    supervisor.bind(aggregators.user())
    engine.set_answer_supervisor(supervisor, aggregators.user(), 10)
    stt, recorder = Heard(), Heard()
    pipeline = build_pipeline(
        transport=transport,
        stt=stt,
        audio_buffer=recorder,
        user_context_aggregator=aggregators.user(),
        assistant_context_aggregator=aggregators.assistant(),
        call_monitor_processor=Heard(),
        generation_stage=[llm, MockTTSService(frame_delay=0)],
        pipeline_metrics_aggregator=Heard(),
        termination_funnel=Heard(),
        answer_supervisor=supervisor,
        caller_audio_hold=CallerAudioHold(engine.opening.greeted),
    )
    worker = PipelineWorker(pipeline, enable_rtvi=False)
    engine.call_worker = worker
    started = asyncio.Event()

    @worker.event_handler("on_pipeline_started")
    async def on_started(*_):
        supervisor.arm()
        started.set()

    async def hear_one_frame():
        count = len(recorder.audio)
        await worker.queue_frame(caller_speaks())
        async with asyncio.timeout(2):
            while len(recorder.audio) == count:
                await asyncio.sleep(0.01)
        return stt.audio[-1], recorder.audio[-1]

    runner = asyncio.create_task(run_pipeline_worker(worker))
    action = None
    try:
        await asyncio.wait_for(started.wait(), 2)
        assert await hear_one_frame() == (SILENT, SILENT)
        action = asyncio.create_task(engine.handle_answer_supervision())
        await asyncio.wait_for(fetching.wait(), 2)
        assert await hear_one_frame() == (SILENT, SILENT)
        fetched.set()
        await asyncio.wait_for(action, 8)
        assert engine._gathered_context["opening_notice"] == recorded
        if recorded == "failed":
            assert not engine.opening.greeted.is_set()
        else:
            assert await hear_one_frame() == (SPOKEN, SPOKEN)
    finally:
        if action:
            action.cancel()
            await asyncio.gather(action, return_exceptions=True)
        if not runner.done():
            await worker.queue_frame(EndFrame())
        await asyncio.wait_for(runner, 3)


@pytest.mark.asyncio
@pytest.mark.parametrize("falls_quiet", [True, False], ids=["quiet", "never-quiet"])
async def test_placed_call_greets_once_the_other_side_stops_talking(
    simple_workflow, falls_quiet
):
    node = simple_workflow.nodes[simple_workflow.start_node_id]
    node.delayed_start = True
    node.delayed_start_duration = 0.05
    node.greeting_type = "audio"
    node.greeting = None
    node.greeting_recording_id = "9"
    node.allow_greeting_interrupt = False
    context = LLMContext()
    llm = MockLLMService(mock_steps=[], chunk_delay=0.001)
    transport = MockTransport(
        params=TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=16000,
            audio_out_sample_rate=16000,
            audio_out_end_silence_secs=0,
        )
    )
    engine = PipecatEngine(
        llm=llm,
        workflow=simple_workflow,
        context=context,
        call_context_vars={},
        workflow_run_id=1,
    )
    engine.set_transport_output(transport.output())
    fetching = asyncio.Event()

    async def fetch(recording_pk=None, recording_id=None):
        fetching.set()
        return SimpleNamespace(audio=b"\0\0" * 640, transcript="Recorded.")

    engine.set_fetch_recording_audio(fetch)
    config = resolve_answer_supervisor_config(
        {"opening_notice": {"recording_id": "notice"}},
        is_realtime=False,
        start_node=node,
    )
    if not falls_quiet:
        config.machine_utterance_cap_ms = 3000
    supervisor = AnswerSupervisor(config, context=context)
    aggregators = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            user_mute_strategies=_create_user_mute_strategies(engine, supervisor),
        ),
    )
    supervisor.bind(aggregators.user())
    engine.set_answer_supervisor(supervisor, aggregators.user(), 10)
    stt, recorder, line = Heard(), Heard(), Line()
    pipeline = build_pipeline(
        transport=transport,
        stt=stt,
        audio_buffer=recorder,
        user_context_aggregator=aggregators.user(),
        assistant_context_aggregator=aggregators.assistant(),
        call_monitor_processor=Heard(),
        generation_stage=[llm, MockTTSService(frame_delay=0)],
        pipeline_metrics_aggregator=Heard(),
        termination_funnel=Heard(),
        answer_supervisor=supervisor,
        caller_audio_hold=CallerAudioHold(
            engine.opening.greeted, quiet=engine.opening.quiet, vad=line
        ),
    )
    worker = PipelineWorker(pipeline, enable_rtvi=False)
    engine.call_worker = worker
    started = asyncio.Event()

    @worker.event_handler("on_pipeline_started")
    async def on_started(*_):
        supervisor.arm()
        started.set()

    async def hear_one_frame():
        count = len(recorder.audio)
        await worker.queue_frame(caller_speaks())
        async with asyncio.timeout(2):
            while len(recorder.audio) == count:
                await asyncio.sleep(0.01)
        return stt.audio[-1], recorder.audio[-1]

    runner = asyncio.create_task(run_pipeline_worker(worker))
    action = None
    try:
        await asyncio.wait_for(started.wait(), 2)
        line.state = VADState.SPEAKING
        assert await hear_one_frame() == (SILENT, SILENT)
        assert line.audio == [SPOKEN] and line.sample_rate == 16000
        action = asyncio.create_task(engine.handle_answer_supervision())
        await asyncio.sleep(0.3)
        assert not fetching.is_set()
        if falls_quiet:
            line.state = VADState.QUIET
            assert await hear_one_frame() == (SILENT, SILENT)
        await asyncio.wait_for(action, 8)
        assert fetching.is_set()
        assert await hear_one_frame() == (SPOKEN, SPOKEN)
        assert line.audio == [SPOKEN] * (2 if falls_quiet else 1)
    finally:
        if action:
            action.cancel()
            await asyncio.gather(action, return_exceptions=True)
        if not runner.done():
            await worker.queue_frame(EndFrame())
        await asyncio.wait_for(runner, 3)


@pytest.mark.asyncio
async def test_realtime_pipeline_silences_the_caller_until_greeted():
    heard = Heard()
    transport = SimpleNamespace(input=Heard, output=Heard)
    pipeline = build_realtime_pipeline(
        transport,
        heard,
        Heard(),
        Heard(),
        Heard(),
        Heard(),
        Heard(),
        Heard(),
        Heard(),
        caller_audio_hold=CallerAudioHold(asyncio.Event()),
    )
    await run_test(pipeline, frames_to_send=[caller_speaks()])
    assert heard.audio == [SILENT]
