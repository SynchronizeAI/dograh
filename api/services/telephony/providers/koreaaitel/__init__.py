"""한국AI통신 (Korea AI Telecom) telephony provider package.

Missing OSS capability: Dograh has no provider for 한국AI통신's VoiceML webhook
and Stream, which is Twilio-shaped but with other field names, an HMAC-SHA256
signature and a Bearer-key calls API. Inbound: the number's VoiceML webhook
points at ``/inbound/run``, which also accepts our Seoul relay's own signing key.
Outbound: ``POST /calls``, ``/twiml`` and ``routes.py``.
"""

from typing import Any, Dict

from api.services.telephony.registry import (
    ProviderSetupChecklist,
    ProviderSpec,
    ProviderUIField,
    ProviderUIMetadata,
    SetupStep,
    caller_id_only_checklist,
    register,
)

from .config import KoreaAITelConfigurationRequest
from .provider import KoreaAITelProvider
from .transport import create_transport


def _config_loader(value: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "provider": "koreaaitel",
        "account_id": value.get("account_id"),
        "signing_secret": value.get("signing_secret"),
        "api_key": value.get("api_key"),
        "calls_api_url": value.get("calls_api_url"),
        "relay_signing_secret": value.get("relay_signing_secret"),
    }


_UI_METADATA = ProviderUIMetadata(
    display_name="한국AI통신",
    docs_url="https://platform.koreaaitel.com/docs/build/voiceml",
    fields=[
        ProviderUIField(
            name="account_id",
            label="Account ID",
            type="text",
            sensitive=True,
            description="한국AI통신 account ID (starts with AC)",
        ),
        ProviderUIField(
            name="signing_secret",
            label="Webhook Signing Secret",
            type="password",
            sensitive=True,
            description="Dashboard > 개발자 > 웹훅 > Webhook Signing Secret",
        ),
        ProviderUIField(
            name="api_key",
            label="API Key",
            type="password",
            required=False,
            sensitive=True,
        ),
        ProviderUIField(
            name="calls_api_url",
            label="Calls API URL",
            type="text",
            required=False,
            description="Places calls with POST <url>/calls instead of the 한국AI통신 API.",
        ),
        ProviderUIField(
            name="relay_signing_secret",
            label="Seoul relay signing secret",
            type="password",
            required=False,
            sensitive=True,
            description="Signs inbound calls our Seoul LiveKit server relays; "
            "accepted only on the inbound run.",
        ),
    ],
)


def _setup_checklist(credentials, state):
    """The shared caller-ID step, plus the API Key that placing (not receiving) calls needs."""
    steps = caller_id_only_checklist(
        display_name="한국AI통신", has_caller_id=state.active_phone_number_count > 0
    ).steps
    if not credentials.get("api_key"):
        why = "Outbound calls need the API Key (Dashboard > 개발자 > API 키)."
        steps = [SetupStep("api_key", "Add the API Key", why, False, True), *steps]
    return ProviderSetupChecklist.from_steps(steps, docs_url=_UI_METADATA.docs_url)


SPEC = ProviderSpec(
    name="koreaaitel",
    provider_cls=KoreaAITelProvider,
    config_loader=_config_loader,
    transport_factory=create_transport,
    transport_sample_rate=8000,
    config_request_cls=KoreaAITelConfigurationRequest,
    ui_metadata=_UI_METADATA,
    account_id_credential_field="account_id",
    setup_checklist_resolver=_setup_checklist,
)


register(SPEC)
