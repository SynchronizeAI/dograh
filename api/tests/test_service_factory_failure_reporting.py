from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import HTTPException

from api.errors.failure import ErrorSource, ErrorType, failure_metadata_for_processor
from api.services.pipecat.service_factory import create_llm_service_from_provider


def test_service_factory_classifies_constructor_failure_and_reraises(monkeypatch):
    captured = []
    monkeypatch.setattr(
        "api.services.pipecat.service_factory.log_failure",
        lambda failure: captured.append(failure),
    )

    with pytest.raises(HTTPException):
        create_llm_service_from_provider(
            provider="not-a-provider",
            model="model",
            api_key="key",
        )

    assert captured[0].source == ErrorSource.LLM
    assert captured[0].type == ErrorType.CONFIG_ERROR
    assert captured[0].code == "not-a-provider-400"
    assert captured[0].error_owner.value == "user"


def test_service_factory_tags_success_with_authoritative_ownership():
    service = SimpleNamespace()
    with patch(
        "api.services.pipecat.service_factory.OpenAILLMService",
        return_value=service,
    ):
        result = create_llm_service_from_provider(
            provider="openai",
            model="gpt-4.1-mini",
            api_key="key",
        )

    metadata = failure_metadata_for_processor(result)
    assert metadata.source == ErrorSource.LLM
    assert metadata.provider == "openai"
    assert metadata.error_owner.value == "user"


@pytest.mark.parametrize(
    "provider,model",
    [
        ("openai", "gpt-4.1-mini"),
        ("atlascloud", "gpt-4.1-mini"),
        ("groq", "llama-3.3-70b-versatile"),
        ("hopper", "gpt-4.1-mini"),
        ("openrouter", "openai/gpt-4.1-mini"),
        ("google", "gemini-2.5-flash"),
        ("google_vertex", "gemini-2.5-flash"),
        ("azure", "gpt-4o"),
        ("dograh", "gpt-4.1-mini"),
        ("anthropic", "claude-haiku-5-5"),
        ("aws_bedrock", "anthropic.claude-3-5-sonnet-20241022-v2:0"),
        ("speaches", "llama3.2"),
        ("huggingface", "meta-llama/Llama-3.1-8B-Instruct"),
        ("minimax", "MiniMax-M2.7"),
        ("sarvam", "sarvam-105b"),
    ],
)
def test_every_factory_provider_uses_pipecat_parallel_tool_dispatch(
    monkeypatch, provider, model
):
    import api.services.pipecat.service_factory as factory

    class ServiceStub:
        Settings = factory.MiniMaxLLMService.Settings

        def __init__(self, **kwargs):
            assert "run_in_parallel" not in kwargs
            self._settings = kwargs.get("settings")

        def get_llm_adapter(self):
            return SimpleNamespace()

    for name in (
        "OpenAILLMService",
        "GroqLLMService",
        "OpenRouterLLMService",
        "DograhGoogleLLMService",
        "DograhGoogleVertexLLMService",
        "AzureLLMService",
        "DograhLLMService",
        "DograhAnthropicLLMService",
        "AWSBedrockLLMService",
        "SpeachesLLMService",
        "HuggingFaceLLMService",
        "MiniMaxLLMService",
        "SarvamLLMService",
    ):
        monkeypatch.setattr(factory, name, ServiceStub)

    create_llm_service_from_provider(
        provider,
        model,
        "offline-key",
        endpoint="https://example.com",
        base_url="https://example.com/v1",
        location="us-central1",
        credentials="{}",
    )


def test_managed_service_constructor_failure_is_attributed_to_dograh(monkeypatch):
    captured = []
    monkeypatch.setattr(
        "api.services.pipecat.service_factory.log_failure",
        lambda failure: captured.append(failure),
    )
    with (
        patch(
            "api.services.pipecat.service_factory.DograhLLMService",
            side_effect=ValueError("bad managed response"),
        ),
        pytest.raises(ValueError),
    ):
        create_llm_service_from_provider(
            provider="dograh",
            model="gpt-4.1-mini",
            api_key="managed-key",
        )

    assert captured[0].type == ErrorType.SYSTEM_ERROR
    assert captured[0].error_owner.value == "operator"
