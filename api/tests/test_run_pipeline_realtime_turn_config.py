from types import SimpleNamespace

import pytest
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    EndFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMContextFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMUserAggregator,
    LLMUserAggregatorParams,
)
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.turns.user_start import (
    ExternalUserTurnStartStrategy,
    MinWordsUserTurnStartStrategy,
    TranscriptionUserTurnStartStrategy,
)
from pipecat.turns.user_start.barge_in_words import (
    ACKNOWLEDGEMENT_TOKENS,
    INTERRUPTION_TOKENS,
)
from pipecat.turns.user_start.vad_user_turn_start_strategy import (
    VADUserTurnStartStrategy,
)
from pipecat.turns.user_stop import (
    EagerUserTurnStopStrategy,
    ExternalUserTurnStopStrategy,
    SpeechTimeoutUserTurnStopStrategy,
    TurnAnalyzerUserTurnStopStrategy,
)
from pipecat.turns.user_turn_strategies import (
    EagerUserTurnStrategies,
    UserTurnStrategies,
)

import api.services.pipecat.run_pipeline as run_pipeline_module
from api.schemas.workflow_configurations import WorkflowConfigurationDefaults
from api.services.configuration.registry import (
    AssemblyAISTTConfiguration,
    ServiceProviders,
    SonioxSTTConfiguration,
)
from api.services.pipecat.run_pipeline import (
    DEFAULT_TURN_START_MIN_WORDS,
    DEFAULT_USER_TURN_STOP_TIMEOUT,
    EXTERNAL_TURN_USER_STOP_TIMEOUT,
    _bind_stt_fallback_turns,
    _create_non_realtime_user_turn_start_strategies,
    _create_non_realtime_user_turn_stop_strategies,
    _create_non_realtime_user_turn_strategies,
    _create_realtime_user_turn_config,
    _resolve_user_turn_stop_timeout,
)


@pytest.mark.parametrize(
    ("provider", "model", "language", "flux"),
    [
        ("deepgram", "flux-general-en", "en", True),
        ("deepgram", "flux-general-multi", "multi", True),
        ("dograh", "default", "multi", True),
        ("dograh", "default", "en", True),
        ("dograh", "default", "ta", False),
        ("deepgram", "nova-3-general", "multi", False),
        ("cartesia", "ink-2", "en", False),
    ],
)
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("start", ["default", "min_words"])
def test_non_realtime_eager_strategies_only_for_enabled_flux(
    provider, model, language, flux, enabled, start
):
    from api.services.pipecat.service_factory import (
        stt_uses_eager_end_of_turn,
        stt_uses_external_turns,
    )

    config = SimpleNamespace(
        stt=SimpleNamespace(
            provider=provider,
            model=model,
            language=language,
            enable_eager_end_of_turn=enabled,
        )
    )
    external = stt_uses_external_turns(config)
    strategies = _create_non_realtime_user_turn_strategies(
        {"turn_start_strategy": start, "turn_start_min_words": 3},
        uses_external_turns=external,
        track_eager_user_turns=stt_uses_eager_end_of_turn(config),
    )
    assert isinstance(strategies, EagerUserTurnStrategies) is (flux and enabled)
    expected_stop = (
        EagerUserTurnStopStrategy
        if flux and enabled
        else ExternalUserTurnStopStrategy
        if external
        else SpeechTimeoutUserTurnStopStrategy
    )
    assert len(strategies.stop) == 1
    assert isinstance(strategies.stop[0], expected_stop)
    if start == "min_words":
        assert isinstance(strategies.start[0], MinWordsUserTurnStartStrategy)
        assert strategies.start[0]._min_words == 3
    elif external:
        assert isinstance(strategies.start[0], ExternalUserTurnStartStrategy)
        assert strategies.start[0]._enable_interruptions is True


def test_eager_external_turns_preserve_min_words_barge_in_policy_and_match_policy():
    from pipecat.services.soniox.stt import _SonioxWhitespaceMatch

    policy = _SonioxWhitespaceMatch()
    strategies = _create_non_realtime_user_turn_strategies(
        {"turn_start_strategy": "min_words", "turn_start_min_words": 4},
        uses_external_turns=True,
        track_eager_user_turns=True,
        eager_match_policy=policy,
    )

    assert isinstance(strategies, EagerUserTurnStrategies)
    assert isinstance(strategies.start[0], MinWordsUserTurnStartStrategy)
    assert strategies.start[0]._min_words == 4
    assert strategies.stop[0].match_policy is policy


def test_gemini_realtime_uses_local_vad_without_local_interruptions():
    strategies, vad_analyzer = _create_realtime_user_turn_config(
        ServiceProviders.GOOGLE_REALTIME.value
    )

    assert isinstance(vad_analyzer, SileroVADAnalyzer)
    assert len(strategies.start) == 1
    assert isinstance(strategies.start[0], VADUserTurnStartStrategy)
    assert strategies.start[0]._enable_interruptions is False
    assert len(strategies.stop) == 1
    assert isinstance(strategies.stop[0], SpeechTimeoutUserTurnStopStrategy)
    assert strategies.stop[0].wait_for_transcript is False


def test_gemini_vertex_realtime_uses_same_turn_config_as_gemini_live():
    strategies, vad_analyzer = _create_realtime_user_turn_config(
        ServiceProviders.GOOGLE_VERTEX_REALTIME.value
    )

    assert isinstance(vad_analyzer, SileroVADAnalyzer)
    assert len(strategies.start) == 1
    assert isinstance(strategies.start[0], VADUserTurnStartStrategy)
    assert strategies.start[0]._enable_interruptions is False
    assert len(strategies.stop) == 1
    assert isinstance(strategies.stop[0], SpeechTimeoutUserTurnStopStrategy)
    assert strategies.stop[0].wait_for_transcript is False


def test_nova_sonic_uses_local_vad_without_local_interruptions():
    strategies, vad_analyzer = _create_realtime_user_turn_config(
        ServiceProviders.AWS_NOVA_SONIC.value
    )

    assert isinstance(vad_analyzer, SileroVADAnalyzer)
    assert len(strategies.start) == 1
    assert isinstance(strategies.start[0], VADUserTurnStartStrategy)
    assert strategies.start[0]._enable_interruptions is False
    assert len(strategies.stop) == 1
    assert isinstance(strategies.stop[0], SpeechTimeoutUserTurnStopStrategy)
    assert strategies.stop[0].wait_for_transcript is False


def test_openai_realtime_uses_provider_turn_frames_without_local_vad():
    strategies, vad_analyzer = _create_realtime_user_turn_config(
        ServiceProviders.OPENAI_REALTIME.value
    )

    assert vad_analyzer is None
    assert len(strategies.start) == 1
    assert isinstance(strategies.start[0], ExternalUserTurnStartStrategy)
    assert strategies.start[0]._enable_interruptions is True
    assert len(strategies.stop) == 1
    assert isinstance(strategies.stop[0], ExternalUserTurnStopStrategy)
    assert strategies.stop[0].wait_for_transcript is False


def test_azure_realtime_uses_provider_turn_frames_without_local_vad():
    strategies, vad_analyzer = _create_realtime_user_turn_config(
        ServiceProviders.AZURE_REALTIME.value
    )

    assert vad_analyzer is None
    assert len(strategies.start) == 1
    assert isinstance(strategies.start[0], ExternalUserTurnStartStrategy)
    assert strategies.start[0]._enable_interruptions is True
    assert len(strategies.stop) == 1
    assert isinstance(strategies.stop[0], ExternalUserTurnStopStrategy)
    assert strategies.stop[0].wait_for_transcript is False


def test_grok_realtime_uses_provider_turn_frames_without_local_vad():
    strategies, vad_analyzer = _create_realtime_user_turn_config(
        ServiceProviders.GROK_REALTIME.value
    )

    assert vad_analyzer is None
    assert len(strategies.start) == 1
    assert isinstance(strategies.start[0], ExternalUserTurnStartStrategy)
    assert strategies.start[0]._enable_interruptions is True
    assert len(strategies.stop) == 1
    assert isinstance(strategies.stop[0], ExternalUserTurnStopStrategy)
    assert strategies.stop[0].wait_for_transcript is False


def test_ultravox_realtime_uses_local_vad_with_local_interruptions():
    strategies, vad_analyzer = _create_realtime_user_turn_config(
        ServiceProviders.ULTRAVOX_REALTIME.value
    )

    assert isinstance(vad_analyzer, SileroVADAnalyzer)
    assert len(strategies.start) == 1
    assert isinstance(strategies.start[0], VADUserTurnStartStrategy)
    assert strategies.start[0]._enable_interruptions is True
    assert len(strategies.stop) == 1
    assert isinstance(strategies.stop[0], SpeechTimeoutUserTurnStopStrategy)
    assert strategies.stop[0].wait_for_transcript is False


def test_unknown_realtime_providers_keep_local_vad():
    strategies, vad_analyzer = _create_realtime_user_turn_config("other_realtime")

    assert isinstance(vad_analyzer, SileroVADAnalyzer)
    assert len(strategies.start) == 1
    assert isinstance(strategies.start[0], VADUserTurnStartStrategy)
    assert strategies.start[0]._enable_interruptions is True
    assert len(strategies.stop) == 1
    assert isinstance(strategies.stop[0], SpeechTimeoutUserTurnStopStrategy)
    assert strategies.stop[0].wait_for_transcript is False


def test_non_realtime_voice_activity_uses_external_start_for_external_turn_stt():
    strategies = _create_non_realtime_user_turn_start_strategies(
        {"turn_start_strategy": "default"},
        uses_external_turns=True,
    )

    assert len(strategies) == 1
    assert isinstance(strategies[0], ExternalUserTurnStartStrategy)
    assert strategies[0]._enable_interruptions is True


def test_non_realtime_voice_activity_uses_transcription_and_vad_for_standard_stt():
    strategies = _create_non_realtime_user_turn_start_strategies(
        {"turn_start_strategy": "default"},
        uses_external_turns=False,
    )

    assert len(strategies) == 2
    assert isinstance(strategies[0], TranscriptionUserTurnStartStrategy)
    assert isinstance(strategies[1], VADUserTurnStartStrategy)


def test_non_realtime_can_use_min_words_start_strategy():
    strategies = _create_non_realtime_user_turn_start_strategies(
        {"turn_start_strategy": "min_words", "turn_start_min_words": 4},
        uses_external_turns=False,
    )

    assert len(strategies) == 1
    assert isinstance(strategies[0], MinWordsUserTurnStartStrategy)
    assert strategies[0]._min_words == 4


def test_ack_filter_is_opt_in_and_wires_shared_english_korean_lexicon():
    defaults = WorkflowConfigurationDefaults(turn_start_strategy="min_words")
    assert defaults.turn_start_ack_filter is False
    disabled = _create_non_realtime_user_turn_start_strategies(
        defaults.model_dump(), uses_external_turns=False
    )[0]
    assert disabled._ack_tokens == frozenset()
    assert disabled._interrupt_tokens == frozenset()

    enabled = WorkflowConfigurationDefaults(
        turn_start_strategy="min_words", turn_start_ack_filter=True
    )
    strategy = _create_non_realtime_user_turn_start_strategies(
        enabled.model_dump(), uses_external_turns=False
    )[0]
    assert strategy._ack_tokens == ACKNOWLEDGEMENT_TOKENS
    assert strategy._interrupt_tokens == INTERRUPTION_TOKENS


def test_external_turn_stt_honors_an_explicit_min_words_request():
    strategies = _create_non_realtime_user_turn_start_strategies(
        {"turn_start_strategy": "min_words", "turn_start_min_words": 4},
        uses_external_turns=True,
    )

    assert len(strategies) == 1
    assert isinstance(strategies[0], MinWordsUserTurnStartStrategy)
    assert strategies[0]._min_words == 4


@pytest.mark.parametrize("uses_external_turns", [False, True])
@pytest.mark.parametrize(
    "config",
    [
        {},
        {"turn_start_strategy": None, "turn_start_min_words": None},
        {"turn_start_strategy": "provisional_vad"},
    ],
    ids=["unset", "null", "retired"],
)
def test_non_realtime_defaults_to_two_word_interruptions(config, uses_external_turns):
    strategies = _create_non_realtime_user_turn_start_strategies(
        config,
        uses_external_turns=uses_external_turns,
    )

    assert len(strategies) == 1
    assert isinstance(strategies[0], MinWordsUserTurnStartStrategy)
    assert strategies[0]._min_words == 2


@pytest.mark.parametrize("uses_external_turns", [False, True])
def test_non_realtime_min_words_start_strategy_has_default_threshold(
    uses_external_turns,
):
    strategies = _create_non_realtime_user_turn_start_strategies(
        {"turn_start_strategy": "min_words"},
        uses_external_turns=uses_external_turns,
    )

    assert len(strategies) == 1
    assert isinstance(strategies[0], MinWordsUserTurnStartStrategy)
    assert strategies[0]._min_words == DEFAULT_TURN_START_MIN_WORDS


def test_non_realtime_uses_external_stop_for_external_turn_stt():
    strategies = _create_non_realtime_user_turn_stop_strategies(
        {},
        uses_external_turns=True,
    )

    assert len(strategies) == 1
    assert isinstance(strategies[0], ExternalUserTurnStopStrategy)


@pytest.mark.parametrize(
    ("stt_config", "expected_timeout"),
    [
        (SonioxSTTConfiguration(api_key="test-key", number_hold_ms=700), 0.7),
        (SonioxSTTConfiguration(api_key="test-key"), 0),
        (AssemblyAISTTConfiguration(api_key="test-key", number_hold_ms=700), 0),
    ],
    ids=["soniox-hold", "soniox-default", "assemblyai-in-service"],
)
def test_external_turn_stop_uses_soniox_number_hold_only(stt_config, expected_timeout):
    strategies = _create_non_realtime_user_turn_strategies(
        {}, uses_external_turns=True, stt_config=stt_config
    )

    assert isinstance(strategies.stop[0], ExternalUserTurnStopStrategy)
    assert strategies.stop[0]._number_hold_timeout == expected_timeout


def test_non_realtime_default_uses_speech_timeout_stop():
    strategies = _create_non_realtime_user_turn_stop_strategies(
        {},
        uses_external_turns=False,
    )

    assert len(strategies) == 1
    assert isinstance(strategies[0], SpeechTimeoutUserTurnStopStrategy)


def test_non_realtime_can_use_turn_analyzer_stop_strategy(monkeypatch):
    monkeypatch.setattr(
        run_pipeline_module,
        "LocalSmartTurnAnalyzerV3",
        lambda *, params: params,
    )

    strategies = _create_non_realtime_user_turn_stop_strategies(
        {"turn_stop_strategy": "turn_analyzer", "smart_turn_stop_secs": 1.5},
        uses_external_turns=False,
    )

    assert len(strategies) == 1
    assert isinstance(strategies[0], TurnAnalyzerUserTurnStopStrategy)
    assert strategies[0]._turn_analyzer.stop_secs == 1.5


async def test_assemblyai_failover_keeps_default_pause_window(monkeypatch):
    from api.services.pipecat import fallback_stt

    class Fallback:
        on_switched = None

    class Greeting:
        async def use_transcription_turns(self, strategies):
            self.strategies = strategies

    monkeypatch.setattr(fallback_stt, "FallbackSTTService", Fallback)
    stt = Fallback()
    aggregator = SimpleNamespace(
        user_turn_controller=SimpleNamespace(_user_turn_stop_timeout=None)
    )
    greeting = Greeting()

    _bind_stt_fallback_turns(
        stt,
        aggregator,
        greeting,
        {"smart_turn_stop_secs": 1.4},
        uses_external_turns=True,
    )
    await stt.on_switched()

    stop_strategy = greeting.strategies.stop[0]
    assert isinstance(stop_strategy, TurnAnalyzerUserTurnStopStrategy)
    assert (
        type(stop_strategy._turn_analyzer)
        is run_pipeline_module._FallbackSmartTurnAnalyzer
    )
    assert stop_strategy._turn_analyzer.params.stop_secs == (
        run_pipeline_module.DEFAULT_SMART_TURN_STOP_SECS
    )


def test_external_turn_stt_uses_longer_stop_timeout():
    assert (
        _resolve_user_turn_stop_timeout({}, uses_external_turns=True)
        == EXTERNAL_TURN_USER_STOP_TIMEOUT
    )


def test_standard_stt_keeps_default_stop_timeout():
    assert (
        _resolve_user_turn_stop_timeout({}, uses_external_turns=False)
        == DEFAULT_USER_TURN_STOP_TIMEOUT
    )


def test_workflow_config_can_override_user_turn_stop_timeout():
    assert (
        _resolve_user_turn_stop_timeout(
            {"user_turn_stop_timeout": "12.5"},
            uses_external_turns=True,
        )
        == 12.5
    )


@pytest.mark.parametrize(
    "bot_speaking,text,send_interim,accepted",
    [
        (True, "okay", True, False),
        (True, "please wait", True, True),
        (False, "yes", True, True),
        (True, "please wait", False, True),
    ],
    ids=["below-threshold", "interim-interruption", "silent-bot", "final-only"],
)
async def test_default_min_words_with_provider_turn_markers(
    bot_speaking, text, send_interim, accepted
):
    config = {}
    context = LLMContext()
    user = LLMUserAggregator(
        context,
        params=LLMUserAggregatorParams(
            user_turn_strategies=UserTurnStrategies(
                start=_create_non_realtime_user_turn_start_strategies(
                    config, uses_external_turns=True
                ),
                stop=_create_non_realtime_user_turn_stop_strategies(
                    config, uses_external_turns=True
                ),
            ),
        ),
    )
    snapshots = {}

    @user.event_handler("on_before_process_frame")
    async def capture_turn_state(aggregator, frame):
        if isinstance(
            frame,
            (
                InterimTranscriptionFrame,
                TranscriptionFrame,
                ProposedUserStoppedSpeakingFrame,
                EndFrame,
            ),
        ):
            snapshots[type(frame)] = (
                aggregator.user_turn_controller.has_active_user_turn,
                [message["content"] for message in context.messages],
            )

    frames = [BotStartedSpeakingFrame(), SleepFrame()] if bot_speaking else []
    frames.extend([ProposedUserStartedSpeakingFrame(), VADUserStartedSpeakingFrame()])
    if send_interim:
        frames.extend([InterimTranscriptionFrame(text, "user", "now"), SleepFrame()])
    frames.extend(
        [
            VADUserStoppedSpeakingFrame(),
            TranscriptionFrame(text, "user", "now", finalized=True),
            ProposedUserStoppedSpeakingFrame(),
            SleepFrame(),
        ]
    )
    down, _ = await run_test(user, frames_to_send=frames)

    # Neither the provider's onset nor local VAD bypasses the word threshold.
    if send_interim:
        assert snapshots[InterimTranscriptionFrame] == (False, [])
    assert snapshots[TranscriptionFrame] == (accepted and send_interim, [])
    # The complete transcript waits for the provider's stop before running the LLM.
    assert snapshots[ProposedUserStoppedSpeakingFrame] == (accepted, [])
    assert snapshots[EndFrame] == (False, [text] if accepted else [])
    for frame_type in (
        UserStartedSpeakingFrame,
        InterruptionFrame,
        UserStoppedSpeakingFrame,
    ):
        assert sum(isinstance(frame, frame_type) for frame in down) == int(accepted)
    # Words below the threshold stop nothing and still reach the context.
    assert [message["content"] for message in context.messages] == [text]


@pytest.mark.asyncio
@pytest.mark.parametrize("word", ["어.", "음.", "Um.", "Uh.", "네."])
async def test_one_word_said_into_silence_is_answered(word):
    """A provider-ended turn hands its words to the LLM, however short."""
    context = LLMContext()
    user_aggregator = LLMUserAggregator(
        context,
        params=LLMUserAggregatorParams(
            user_turn_strategies=_create_non_realtime_user_turn_strategies(
                {
                    "turn_start_strategy": "min_words",
                    "turn_start_min_words": 2,
                    "turn_start_ack_filter": True,
                },
                uses_external_turns=True,
            )
        ),
    )

    down, _ = await run_test(
        Pipeline([user_aggregator]),
        frames_to_send=[
            ProposedUserStartedSpeakingFrame(),
            TranscriptionFrame(word, "caller", "now", finalized=True),
            ProposedUserStoppedSpeakingFrame(),
            SleepFrame(sleep=0.1),
        ],
    )

    assert context.get_messages() == [{"role": "user", "content": word}]
    assert any(isinstance(frame, LLMContextFrame) for frame in down)
