import asyncio
import wave
from types import SimpleNamespace

from pipecat.frames.frames import (
    EagerTranscriptionFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    TranscriptionFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameProcessor

from api.services.configuration.registry import DeepgramSTTConfiguration
from evals.replay.replay_run_audio import configuration, replay


class StubSTT(FrameProcessor):
    def service_metadata_frame(self):
        return SimpleNamespace(user_turn_strategies=None)

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, InputAudioRawFrame) and not getattr(self, "sent", False):
            self.sent = True
            await self.push_frame(frame, direction)
            await self.push_frame(ProposedUserStartedSpeakingFrame(), direction)
            await self.push_frame(
                InterimTranscriptionFrame("Order 4 2", "caller", ""), direction
            )
            await asyncio.sleep(0.01)
            for event in (
                EagerTranscriptionFrame("Order 4 2", "caller", ""),
                TranscriptionFrame("Order 4 2", "caller", "", finalized=True),
                VADUserStoppedSpeakingFrame(),
            ):
                await self.push_frame(event, direction)
            await asyncio.sleep(0.02)
            await self.push_frame(ProposedUserStoppedSpeakingFrame(), direction)
            return
        await self.push_frame(frame, direction)


def test_replay_reports_endpoint_metrics_without_transcript(tmp_path):
    path = tmp_path / "caller.wav"
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(8000)
        audio.writeframes(bytes(3200))
    config = SimpleNamespace(
        stt=DeepgramSTTConfiguration(
            api_key="offline", model="flux-general-en", enable_eager_end_of_turn=True
        )
    )
    rows = asyncio.run(
        replay(path, config, {"turn_stop_strategy": "transcription"}, StubSTT())
    )
    assert len(rows) == 1
    assert rows[0][0] >= 15
    assert rows[0][5] == 1
    assert rows[0][1:3] == [1, 1]
    assert rows[0][3] == 0
    assert all(not isinstance(value, str) for value in rows[0])


def test_configuration_uses_provider_key_and_drops_connection_id(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "offline")
    workflow = tmp_path / "workflow.json"
    workflow.write_text(
        '{"workflow_configurations":{"model_configuration_override":{"stt":{"provider_connection_uuid":"local","language":"en"}}}}'
    )
    config, _ = configuration(
        workflow, '{"provider":"deepgram","model":"flux-general-en"}', None
    )
    assert config.stt.api_key == "offline" and config.stt_fallback is None
