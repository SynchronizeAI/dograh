"""Dograh and pipecat ship eval and mock transports (pipecat src/pipecat/evals/*, pipecat src/pipecat/tests/mock_transport.py, and Dograh api/tests/pipecat_test_utils.py run_engine_test_pipeline). Neither has a loader that replays a recorded Dograh run's caller track through that run's configuration."""

import argparse
import asyncio
import json
import os
import re
import wave
from pathlib import Path

import pipecat.frames.frames as F
import pipecat.pipeline.pipeline as P
import pipecat.pipeline.worker as W
from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.processors.aggregators import llm_context as C
from pipecat.processors.aggregators import llm_response_universal as A
from pipecat.tests import MockLLMService, MockTTSService
from pipecat.tests.mock_transport import MockInputTransport
from pipecat.workers.runner import WorkerRunner

from api.schemas.ai_model_configuration import EffectiveAIModelConfiguration
from api.services.configuration.registry import ServiceType, get_service_configuration
from api.services.pipecat.audio_config import AudioConfig
from evals.stt import audio_streamer

FIELDS = (
    ["endpoint_latency_ms"]
    + [f"eager_{name}" for name in ("armed", "committed", "discarded")]
    + ["false_interruptions", "premature_endpoint"]
)
COUNTS = ("armed", "committed", "discarded", "interruptions")
STOP_FRAMES = F.ProposedUserStoppedSpeakingFrame, F.VADUserStoppedSpeakingFrame


def configuration(workflow_path, stt_json, turn_json):
    wf = json.loads(Path(workflow_path).read_text()).get("workflow_configurations", {})
    turn, base = json.loads(turn_json or "{}"), json.loads(stt_json)
    configured = (wf.get("model_configuration_override") or {}).get("stt") or {}
    configured.pop("provider_connection_uuid", None)
    provider = turn.get("provider") or base.get("provider")
    provider = turn.get("stt", {}).get("provider") or provider
    model = get_service_configuration(ServiceType.STT, provider)
    if model is None:
        raise ValueError("STT provider is not registered")
    blocked = {"stt"} | model.model_fields.keys()
    run_config = wf | {k: v for k, v in turn.items() if k not in blocked}
    overrides = turn.get("stt", {}) | {
        k: v for k, v in turn.items() if k in model.model_fields
    }
    values = configured | base | overrides
    values.pop("api_key", None)
    env_name = f"{values.get('provider', provider).upper()}_API_KEY"
    if not os.getenv(env_name):
        raise ValueError(f"Missing required environment variable {env_name}")
    values["api_key"] = os.environ[env_name]
    return EffectiveAIModelConfiguration(stt=model(**values)), run_config


async def replay(path, config, run_config, stt=None):
    logger.remove()
    from api import constants

    constants.ENVIRONMENT = "test"
    from api.services.pipecat import run_pipeline as rp
    from api.services.pipecat import service_factory as sf
    from api.services.pipecat.worker_runner import wait_for_pipeline_worker_started

    with wave.open(str(path)) as audio:
        rate = audio.getframerate()
    audio_config = AudioConfig(rate, rate, rate if rate in (8000, 16000) else 16000)
    stop = run_config.get("turn_stop_strategy", rp.DEFAULT_TURN_STOP_STRATEGY)
    stt = stt or sf.create_stt_service(config, audio_config, turn_stop_strategy=stop)
    external = sf.cascade_uses_external_turns(config, stop)
    eager = rp._eager_end_of_turn_enabled(config, False, stop)
    strategies = rp._create_non_realtime_user_turn_strategies(
        run_config,
        uses_external_turns=external,
        track_eager_user_turns=eager,
        eager_match_policy=rp._eager_match_policy(stt) if eager else None,
        stt_config=config.stt,
    )
    s = dict.fromkeys((*COUNTS, "pending", "digits", "audio_at", "stop_at"), 0)
    rows = []
    timeout = rp._resolve_user_turn_stop_timeout(
        run_config, uses_external_turns=external
    )
    params = A.LLMUserAggregatorParams(
        user_turn_strategies=strategies,
        user_idle_timeout=0,
        user_turn_stop_timeout=timeout,
        vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.2)),
    )
    user, _ = A.LLMContextAggregatorPair(C.LLMContext(), user_params=params)
    process_user = user.process_frame

    async def track_text(frame, direction):
        if isinstance(frame, (F.TranscriptionFrame, F.InterimTranscriptionFrame)):
            s["digits"] = bool(re.search(r"\d+\s*$", frame.text))
        await process_user(frame, direction)

    user.process_frame = track_text
    controller = user.user_turn_controller
    process = controller.process_frame

    async def track_stop(frame):
        if isinstance(frame, STOP_FRAMES):
            s["stop_at"] = s["stop_at"] or asyncio.get_running_loop().time()
        await process(frame)

    controller.process_frame = track_stop

    @controller.event_handler("on_user_turn_inference_triggered")
    async def armed(_, _strategy, speculation):
        s["armed"] += bool(speculation)
        s["pending"] |= bool(speculation)

    @controller.event_handler("on_user_turn_speculation_cancelled")
    async def discarded(*_):
        s["discarded"], s["pending"] = s["discarded"] + s["pending"], False

    @controller.event_handler("on_user_turn_started")
    async def started(_, _strategy, turn):
        s["interruptions"] += (
            turn.enable_interruptions and not user._user_turn_interrupted_bot
        )

    @controller.event_handler("on_user_turn_stopped")
    async def stopped(_, _strategy, result):
        pending = s["pending"]
        s["committed"] += int(pending and result.confirms_speculation)
        s["discarded"] += int(pending and not result.confirms_speculation)
        latency = 1000 * (
            asyncio.get_running_loop().time() - (s["stop_at"] or s["audio_at"])
        )
        rows.append([latency, *(s[k] for k in COUNTS), int(s.pop("digits", False))])
        s.update(dict.fromkeys(COUNTS, 0), pending=0, stop_at=0)

    pipeline = P.Pipeline(
        [
            MockInputTransport(sample_rate=rate),
            stt,
            user,
            MockLLMService(),
            MockTTSService(),
        ]
    )
    params = W.PipelineParams(audio_in_sample_rate=rate, audio_out_sample_rate=rate)
    worker = W.PipelineWorker(pipeline, params=params, name="audio-replay")
    runner = WorkerRunner(handle_sigint=False, handle_sigterm=False)
    await runner.add_workers(worker)
    running = asyncio.create_task(runner.run())
    await wait_for_pipeline_worker_started(worker, run_task=running)
    streamer = audio_streamer.AudioStreamer(audio_streamer.AudioConfig(rate))
    async for chunk in streamer.stream_file(Path(path), realtime=True):
        s["audio_at"] = asyncio.get_running_loop().time()
        await worker.queue_frame(F.InputAudioRawFrame(chunk, rate, 1))
    await worker.stop_when_done()
    await running
    return rows


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav", action="append", required=True)
    parser.add_argument("--workflow", required=True)
    parser.add_argument("--stt", required=True)
    parser.add_argument("--turn-config")
    args = parser.parse_args()
    config, run_config = configuration(args.workflow, args.stt, args.turn_config)
    for file_id, path in enumerate(args.wav, 1):
        turns = await replay(path, config, run_config)
        for turn_id, values in enumerate(turns, 1):
            row = {"file_id": file_id, "turn_id": turn_id}
            row.update(zip(FIELDS, values))
            print(json.dumps(row))
        totals = {k: sum(v) for k, v in zip(FIELDS, zip(*turns))}
        print(json.dumps({"file_id": file_id, "turns": len(turns)} | totals))


if __name__ == "__main__":
    asyncio.run(main())
