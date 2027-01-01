"""한국AI통신 inbound provider: detection, parsing, signature, VoiceML, stream start."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from api.services.pipecat.audio_config import AudioConfig
from api.services.telephony.providers.koreaaitel import transport
from api.services.telephony.providers.koreaaitel.provider import (
    KoreaAITelProvider,
    compute_signature,
)
from api.services.telephony.providers.twilio.provider import TwilioProvider

URL = "https://dograh.example/api/v1/telephony/inbound/run"
SECRET = "whsec_test"
WEBHOOK = {
    "CallId": "CA9f8e",
    "AccountId": "AC1a2b",
    "From": "01012345678",
    "To": "07012340001",
    "ForwardedFrom": "0212345678",
    "CallStatus": "ringing",
    "Direction": "inbound",
}
# Computed independently, following the vendor's documented algorithm:
# printf '%s' "$URL" + sorted key/value pairs | openssl dgst -sha256 -hmac "$SECRET" -binary | base64
SIGNATURE = "9iw6q8d6Bq+jdRnF8Dfmy25LDjR0NubO8eYGx8dlROA="
RELAY_SECRET = "relay_test"
KAT_CALL = {
    "callId": "CA9f8e",
    "accountId": "AC1a2b",
    "direction": "inbound",
    "status": "ringing",
    "to": "+827012340001",
    "dateUpdated": "2026-12-09T00:00:01Z",
}


def _provider(**overrides) -> KoreaAITelProvider:
    config = {"account_id": "AC1a2b", "signing_secret": SECRET, **overrides}
    return KoreaAITelProvider(config)


def _call_api(status=200, body=KAT_CALL):
    response = MagicMock(status=status, json=AsyncMock(return_value=body))
    response.__aenter__ = AsyncMock(return_value=response)
    session = MagicMock(get=MagicMock(return_value=response))
    session.__aenter__ = AsyncMock(return_value=session)
    return session, patch(
        "api.services.telephony.providers.koreaaitel.provider.aiohttp.ClientSession",
        return_value=session,
    )


def test_claims_vendor_webhook_and_twilio_does_not():
    headers = {
        "x-signature": SIGNATURE,
        "content-type": "application/x-www-form-urlencoded",
    }
    assert KoreaAITelProvider.can_handle_webhook(WEBHOOK, headers)
    assert not TwilioProvider.can_handle_webhook(WEBHOOK, headers)


def test_does_not_claim_twilio_webhook():
    twilio = {
        "CallSid": "CA1",
        "AccountSid": "AC1",
        "ApiVersion": "2010-04-01",
        "From": "+15551230001",
        "To": "+15551230002",
    }
    assert not KoreaAITelProvider.can_handle_webhook(
        twilio, {"x-twilio-signature": "sig"}
    )
    # Vendor-shaped data without the vendor's signature header is not claimed.
    assert not KoreaAITelProvider.can_handle_webhook(WEBHOOK, {})


def test_parse_inbound_webhook():
    data = KoreaAITelProvider.parse_inbound_webhook(WEBHOOK)
    assert data.provider == "koreaaitel"
    assert data.call_id == "CA9f8e"
    assert data.account_id == "AC1a2b"
    assert data.from_number == "+821012345678"
    assert data.to_number == "+827012340001"
    assert data.direction == "inbound"
    assert data.raw_data["ForwardedFrom"] == "0212345678"


def test_parse_withheld_caller_is_blank_everywhere():
    data = KoreaAITelProvider.parse_inbound_webhook(
        {**WEBHOOK, "CallerIdRestricted": "true"}
    )
    assert data.from_number == ""
    assert data.to_number == "+827012340001"
    assert data.raw_data["From"] == ""
    assert data.raw_data["CallId"] == "CA9f8e"
    assert data.raw_data["ForwardedFrom"] == ""


def test_validate_account_id():
    assert KoreaAITelProvider.validate_account_id({"account_id": "AC1a2b"}, "AC1a2b")
    assert not KoreaAITelProvider.validate_account_id({"account_id": "AC1a2b"}, "AC9")
    assert not KoreaAITelProvider.validate_account_id({"account_id": "AC1a2b"}, "")


@pytest.mark.asyncio
async def test_signature_valid():
    assert await _provider().verify_inbound_signature(
        URL, WEBHOOK, {"X-Signature": SIGNATURE}
    )


@pytest.mark.asyncio
async def test_signature_invalid_or_missing():
    provider = _provider()
    tampered = {**WEBHOOK, "From": "01099999999"}
    assert not await provider.verify_inbound_signature(
        URL, tampered, {"x-signature": SIGNATURE}
    )
    assert not await provider.verify_inbound_signature(
        URL + "?x=1", WEBHOOK, {"x-signature": SIGNATURE}
    )
    assert not await provider.verify_inbound_signature(URL, WEBHOOK, {})


@pytest.mark.asyncio
async def test_inbound_run_accepts_the_seoul_relay_key_only_when_configured():
    relayed = {"X-Signature": compute_signature(RELAY_SECRET, URL, WEBHOOK)}
    configured = _provider(api_key="sk_test", relay_signing_secret=RELAY_SECRET)
    session, api = _call_api()
    with api:
        assert await configured.verify_inbound_signature(URL, WEBHOOK, relayed)
    assert session.get.call_args.args == (
        "https://api.koreaaitel.com/v1/accounts/AC1a2b/calls/CA9f8e",
    )
    assert session.get.call_args.kwargs == {
        "headers": {"Authorization": "Bearer sk_test"}
    }
    # The vendor's own signature still passes beside it.
    session.get.reset_mock()
    with patch(
        "api.services.telephony.providers.koreaaitel.provider.aiohttp.ClientSession"
    ) as client_session:
        assert await configured.verify_inbound_signature(
            URL, WEBHOOK, {"X-Signature": SIGNATURE}
        )
        client_session.assert_not_called()
    assert not await configured.verify_inbound_signature(
        URL, {**WEBHOOK, "From": "01099999999"}, relayed
    )
    assert not await configured.verify_inbound_signature(URL, WEBHOOK, {})

    # No relay key configured, or a blank one: the same signed run is refused.
    for provider in (_provider(), _provider(relay_signing_secret="")):
        assert not await provider.verify_inbound_signature(URL, WEBHOOK, relayed)
    # A third key is refused.
    other = {"X-Signature": compute_signature("other", URL, WEBHOOK)}
    assert not await configured.verify_inbound_signature(URL, WEBHOOK, other)


@pytest.mark.parametrize(
    "status, call, expected",
    [
        (404, KAT_CALL, False),  # call not found
        (200, {**KAT_CALL, "accountId": "AC-other"}, False),
        (200, {**KAT_CALL, "to": "01099999999"}, False),
        (200, {**KAT_CALL, "direction": "outbound"}, False),
        (
            200,
            {**KAT_CALL, "status": "completed", "dateUpdated": "2026-12-09T00:00:00Z"},
            False,
        ),
        (500, KAT_CALL, False),  # API error
        (200, KAT_CALL, True),
    ],
)
@pytest.mark.asyncio
async def test_relay_signature_requires_a_live_inbound_call(status, call, expected):
    provider = _provider(api_key="sk_test", relay_signing_secret=RELAY_SECRET)
    signed = {"X-Signature": compute_signature(RELAY_SECRET, URL, WEBHOOK)}
    session, api = _call_api(status, call)
    with api:
        assert (
            await provider.verify_inbound_signature(URL, WEBHOOK, signed)
        ) is expected
    session.get.assert_called_once()


@pytest.mark.asyncio
async def test_relay_signature_fails_closed_without_api_key():
    provider = _provider(relay_signing_secret=RELAY_SECRET)
    signed = {"X-Signature": compute_signature(RELAY_SECRET, URL, WEBHOOK)}
    with patch(
        "api.services.telephony.providers.koreaaitel.provider.aiohttp.ClientSession"
    ) as client_session:
        assert not await provider.verify_inbound_signature(URL, WEBHOOK, signed)
        client_session.assert_not_called()


@pytest.mark.asyncio
async def test_relay_key_is_refused_off_the_inbound_run():
    provider = _provider(relay_signing_secret=RELAY_SECRET)
    for path in ("/twiml", "/koreaaitel/status-callback/42", "/inbound/run/x"):
        url = f"https://dograh.example/api/v1/telephony{path}"
        relayed = {"X-Signature": compute_signature(RELAY_SECRET, url, WEBHOOK)}
        assert not await provider.verify_inbound_signature(url, WEBHOOK, relayed)
        assert not await provider.verify_vendor_signature(url, WEBHOOK, relayed)


@pytest.mark.asyncio
async def test_vendor_signature_check_never_takes_the_relay_key():
    provider = _provider(relay_signing_secret=RELAY_SECRET)
    relayed = {"X-Signature": compute_signature(RELAY_SECRET, URL, WEBHOOK)}
    assert not await provider.verify_vendor_signature(URL, WEBHOOK, relayed)
    assert await provider.verify_vendor_signature(
        URL, WEBHOOK, {"x-signature": SIGNATURE}
    )


@pytest.mark.asyncio
async def test_inbound_voiceml_reports_the_stream_end_to_its_run():
    ws_url = "wss://dograh.example/api/v1/telephony/ws/7/11/123/tok"
    response = await _provider().start_inbound_stream(
        websocket_url=ws_url,
        workflow_run_id=123,
        normalized_data=None,
        backend_endpoint="https://dograh.example",
    )
    body = response.body.decode()
    assert response.media_type == "application/xml"
    assert f'<Stream url="{ws_url}"/>' in body
    action = "https://dograh.example/api/v1/telephony/koreaaitel/stream-ended/123"
    assert f'<Connect action="{action}">' in body


class _FakeWebSocket:
    def __init__(self, messages):
        self._messages = [json.dumps(m) for m in messages]
        self.closed = None

    async def receive_text(self):
        return self._messages.pop(0)

    async def close(self, code, reason):
        self.closed = (code, reason)


_CONNECTED = {"event": "connected", "protocol": "Call", "version": "1.0.0"}


@pytest.mark.asyncio
async def test_websocket_start_reads_stream_and_call_ids():
    ws = _FakeWebSocket(
        [
            _CONNECTED,
            {
                "event": "start",
                "sequenceNumber": "1",
                "start": {"streamId": "MZ1", "callId": "CA9f8e", "accountId": "AC1a2b"},
            },
        ]
    )
    with patch(
        "api.services.pipecat.run_pipeline.run_pipeline_telephony",
        new_callable=AsyncMock,
    ) as run:
        await _provider().handle_websocket(ws, 7, 11, 123)

    assert ws.closed is None
    kwargs = run.await_args.kwargs
    assert kwargs["provider_name"] == "koreaaitel"
    assert kwargs["call_id"] == "CA9f8e"
    assert kwargs["transport_kwargs"] == {"stream_id": "MZ1"}


@pytest.mark.asyncio
async def test_websocket_twilio_start_is_rejected():
    ws = _FakeWebSocket(
        [
            _CONNECTED,
            {"event": "start", "start": {"streamSid": "MZ1", "callSid": "CA1"}},
        ]
    )
    with patch(
        "api.services.pipecat.run_pipeline.run_pipeline_telephony",
        new_callable=AsyncMock,
    ) as run:
        await _provider().handle_websocket(ws, 7, 11, 123)

    assert ws.closed == (4400, "Missing stream identifiers")
    run.assert_not_awaited()


class _Socket:
    def __init__(self, texts):
        self._texts = list(texts)
        self.client_state = "CONNECTED"

    async def receive(self):
        return {"type": "websocket.receive", "text": self._texts.pop(0)}


@pytest.mark.asyncio
async def test_vendor_stop_ends_input_like_a_disconnect():
    from api.services.telephony.providers.koreaaitel.transport import (
        _VendorStopEndsInput,
    )

    media = json.dumps({"event": "media", "media": {"payload": "AAAA"}})
    stop = json.dumps({"event": "stop", "stop": {"callId": "CA9f8e"}})
    mark = json.dumps({"event": "mark", "mark": {"name": "m1"}})
    ws = _VendorStopEndsInput(_Socket([media, mark, stop]))

    assert (await ws.receive())["text"] == media
    assert (await ws.receive())["text"] == mark  # logged by name, passed on
    assert (await ws.receive())["type"] == "websocket.disconnect"
    assert ws.client_state == "CONNECTED"  # everything else is the real socket


@pytest.mark.asyncio
async def test_vendor_stop_ends_pipecats_receive_loop():
    from pipecat.transports.websocket.fastapi import _WebSocketMessageIterator

    from api.services.telephony.providers.koreaaitel.transport import (
        _VendorStopEndsInput,
    )

    media = json.dumps({"event": "media", "media": {"payload": "AAAA"}})
    stop = json.dumps({"event": "stop", "stop": {"callId": "CA9f8e"}})
    never_read = json.dumps({"event": "media", "media": {"payload": "BBBB"}})
    socket = _Socket([media, stop, never_read])

    received = [
        m async for m in _WebSocketMessageIterator(_VendorStopEndsInput(socket))
    ]
    assert received == [media] and socket._texts == [never_read]


@pytest.mark.parametrize(
    "calls_api_url, presses", [(None, False), ("https://app.example/kr-ai", True)]
)
async def test_keys_are_offered_only_on_the_stream_known_to_press_them(
    calls_api_url, presses
):
    config = {"provider": "koreaaitel", "calls_api_url": calls_api_url}
    with patch.object(
        transport,
        "load_credentials_for_transport",
        AsyncMock(return_value=config),
        create=True,
    ):
        built = await transport.create_transport(
            MagicMock(),
            1,
            AudioConfig(transport_in_sample_rate=8000, transport_out_sample_rate=8000),
            1,
            stream_id="MZ1",
        )
    assert built.output().sends_dtmf is presses
