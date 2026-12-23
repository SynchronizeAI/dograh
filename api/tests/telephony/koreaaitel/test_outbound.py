"""한국AI통신 outbound: the calls API request, VoiceML, status mapping, signed webhooks."""

import hashlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import BackgroundTasks, HTTPException

from api.enums import TelephonyCallStatus as Status
from api.enums import WorkflowRunState
from api.services.telephony.providers.koreaaitel import SPEC, _config_loader
from api.services.telephony.providers.koreaaitel import routes as status_routes
from api.services.telephony.providers.koreaaitel.provider import (
    KoreaAITelProvider,
    _national,
    compute_signature,
)
from api.services.telephony.providers.twilio import routes as twiml_routes
from api.services.telephony.status_processor import (
    StatusCallbackRequest,
    _process_status_update,
)

PKG = "api.services.telephony.providers.koreaaitel.provider"
PROCESSOR = "api.services.telephony.status_processor"
SECRET = "whsec_test"
NUMBERS = ["+827012340001", "+827012340002"]
BASE = "https://dograh.example/api/v1/telephony"
URL = f"{BASE}/twiml?workflow_id=7&workflow_run_id=42&organization_id=11"
STATUS_URL = f"{BASE}/koreaaitel/status-callback/42"


def _provider(**overrides) -> KoreaAITelProvider:
    config = {
        "account_id": "AC1a2b",
        "signing_secret": SECRET,
        "api_key": "sk_test",
        "from_numbers": NUMBERS,
        "default_from_number": NUMBERS[0],
        **overrides,
    }
    return KoreaAITelProvider(config)


@pytest.mark.parametrize(
    "base, posted",
    [
        (None, "https://api.koreaaitel.com/v1/accounts/AC1a2b/calls"),
        ("", "https://api.koreaaitel.com/v1/accounts/AC1a2b/calls"),
        ("https://app.example/kr-ai/", "https://app.example/kr-ai/calls"),
    ],
)
async def test_initiate_call_posts_to_the_configured_calls_api(base, posted):
    session, api = _api(201, {"callId": "CA9f8e", "status": "queued"})
    stored = {
        "account_id": "AC1a2b",
        "signing_secret": SECRET,
        "api_key": "sk_test",
        "calls_api_url": base,
    }
    provider = KoreaAITelProvider(
        {**_config_loader(stored), "from_numbers": NUMBERS}
    )
    with api:
        await _call(provider, from_number=NUMBERS[0])
    assert session.post.call_args.args[0] == posted


def _api(status: int, body: dict):
    """Mock aiohttp, so the vendor's calls API answers ``status``/``body``; no network."""
    response = MagicMock(status=status, json=AsyncMock(return_value=body))
    response.__aenter__ = AsyncMock(return_value=response)
    session = MagicMock(post=MagicMock(return_value=response))
    session.__aenter__ = AsyncMock(return_value=session)
    return session, patch(f"{PKG}.aiohttp.ClientSession", return_value=session)


def _endpoints():
    ends = ("https://dograh.example", "wss://dograh.example")
    return patch(f"{PKG}.get_backend_endpoints", AsyncMock(return_value=ends))


async def _call(provider, webhook_url=URL, **kwargs):
    kwargs = {"to_number": "+821012345678", "workflow_run_id": 42, **kwargs}
    with _endpoints():
        return await provider.initiate_call(webhook_url=webhook_url, **kwargs)


async def test_initiate_call_posts_the_documented_request():
    session, api = _api(201, {"callId": "CA9f8e", "status": "queued"})
    with api:
        result = await _call(_provider(), from_number=NUMBERS[1])  # not the default

    url = "https://api.koreaaitel.com/v1/accounts/AC1a2b/calls"
    assert session.post.call_args.args == (url,)
    assert session.post.call_args.kwargs == {
        "headers": {
            "Authorization": "Bearer sk_test",
            "Idempotency-Key": f'"{hashlib.sha256(URL.encode()).hexdigest()}"',
        },
        "json": {
            "To": "01012345678",
            "From": "07012340002",
            "Url": URL,
            "Method": "POST",
            "StatusCallback": STATUS_URL,
            "StatusCallbackEvent": "initiated ringing answered completed",
            "Record": False,
        },
    }
    assert session.post.call_args.kwargs["json"]["Record"] is False
    assert (result.call_id, result.status) == ("CA9f8e", "queued")
    assert result.caller_number == NUMBERS[1]  # Dograh's own E.164 form
    assert result.provider_metadata == {"call_id": "CA9f8e"}


async def test_idempotency_key_is_one_per_run_and_deployment():
    # The vendor scopes keys to the account; two deployments may both have run 42.
    keys = []
    for url in (URL, URL, URL.replace("dograh.example", "candidate.example")):
        session, api = _api(201, {"callId": "CA1"})
        with api:
            await _call(_provider(), webhook_url=url)
        keys.append(session.post.call_args.kwargs["headers"]["Idempotency-Key"])
    assert keys[0] == keys[1] != keys[2]


@pytest.mark.parametrize(
    "overrides, call_kwargs, message",
    [
        ({"default_from_number": None}, {}, "no default caller ID"),
        ({}, {"from_number": "+827099999999"}, "not an active number"),
        ({"api_key": None}, {}, "not properly configured"),
        ({}, {"workflow_run_id": None}, "no run id"),
    ],
)
async def test_refused_before_any_request(overrides, call_kwargs, message):
    session, api = _api(201, {"callId": "CA1"})
    with api, pytest.raises(ValueError, match=message):
        await _call(_provider(**overrides), **call_kwargs)
    session.post.assert_not_called()


async def test_no_extra_argument_reaches_the_request_body():
    session, api = _api(201, {"callId": "CA9f8e"})
    with api:
        await _call(_provider(), workflow_id=7, organization_id=11, campaign_id=3)
    body = session.post.call_args.kwargs["json"]
    assert set(body) == {
        "To",
        "From",
        "Url",
        "Method",
        "StatusCallback",
        "StatusCallbackEvent",
        "Record",
    }


async def test_vendor_refusal_keeps_its_status_and_code():
    _, api = _api(403, {"error": "From not registered", "code": "from_not_owned"})
    with api, pytest.raises(HTTPException) as excinfo:
        await _call(_provider())
    assert excinfo.value.status_code == 403 and "from_not_owned" in excinfo.value.detail


@pytest.mark.parametrize(
    "code",
    [
        "plan_no_outbound",
        "safety_number_outbound_unsupported",
        "toll_free_outbound_unsupported",
        "recipient_blocked",
        "quota_exceeded",
    ],
)
async def test_vendor_422_refusals_raise_with_their_code(code):
    session, api = _api(422, {"error": "refused", "code": code})
    with api, pytest.raises(HTTPException) as excinfo:
        await _call(_provider())
    assert excinfo.value.status_code == 422
    assert json.loads(excinfo.value.detail)["code"] == code
    session.post.assert_called_once()


@pytest.mark.parametrize(
    "raw, wire",
    [
        ("+821012345678", "01012345678"),
        ("010-1234-5678", "01012345678"),
        ("+8215881234", "15881234"),  # representative numbers have no leading 0
        ("+14155550100", "+14155550100"),  # the vendor answers UNSUPPORTED_COUNTRY
    ],
)
def test_numbers_are_sent_as_dialled(raw, wire):
    assert _national(raw) == wire


STATUS_TABLE = [
    ("initiated", Status.INITIATED),
    ("queued", Status.INITIATED),
    ("ringing", Status.RINGING),
    ("in-progress", Status.IN_PROGRESS),
    ("answered", Status.ANSWERED),
    ("completed", Status.COMPLETED),
    ("no-answer", Status.NO_ANSWER),
    ("busy", Status.BUSY),
    ("failed", Status.FAILED),
    ("canceled", Status.CANCELED),
    ("rejected", Status.BUSY),
    ("expired", Status.FAILED),
]


@pytest.mark.parametrize("raw, expected", STATUS_TABLE)
def test_status_callback_maps_to_the_normalized_statuses(raw, expected):
    data = {"CallId": "CA9f8e", "CallStatus": raw, "Duration": "12"}
    pii = {"From": "07012340001", "To": "01012345678", "SipResponseCode": "486"}
    parsed = _provider().parse_status_callback({**data, **pii})
    assert parsed["status"] == expected
    assert (parsed["call_id"], parsed["duration"]) == ("CA9f8e", "12")
    assert parsed["extra"] == {**data, "SipResponseCode": "486"}


CLOSES_THE_RUN = {
    "initiated": False,
    "queued": False,
    "ringing": False,
    "in-progress": False,
    "answered": False,
    "completed": True,
    "no-answer": True,
    "busy": True,
    "failed": True,
    "canceled": True,
    "rejected": True,
    "expired": True,
}


@pytest.mark.parametrize("raw", [raw for raw, _ in STATUS_TABLE])
async def test_a_vendor_status_closes_the_run_only_once_the_call_has_ended(
    raw, no_disposition_mapping
):
    run = SimpleNamespace(
        id=42,
        campaign_id=None,
        queued_run_id=None,
        state=WorkflowRunState.INITIALIZED.value,
        is_completed=False,
        logs={"telephony_status_callbacks": []},
        gathered_context=None,
        workflow=SimpleNamespace(organization_id=11),
    )
    data = {"CallId": "CA9f8e", "CallStatus": raw, "Duration": "12"}
    update = StatusCallbackRequest(**_provider().parse_status_callback(data))

    with (
        patch(f"{PROCESSOR}.db_client") as db,
        patch(f"{PROCESSOR}.campaign_call_dispatcher") as dispatcher,
        patch(f"{PROCESSOR}.enqueue_job", AsyncMock()),
    ):
        db.get_workflow_run_by_id = AsyncMock(return_value=run)
        db.update_workflow_run = AsyncMock()
        dispatcher.release_call_slot = AsyncMock(return_value=True)
        await _process_status_update(42, update)

    updates = [call.kwargs for call in db.update_workflow_run.await_args_list]
    closing = [u for u in updates if u.get("is_completed") is True]
    if CLOSES_THE_RUN[raw]:
        assert [u["state"] for u in closing] == [WorkflowRunState.COMPLETED.value]
        dispatcher.release_call_slot.assert_awaited_once_with(42)
    else:
        assert len(updates) == 1 and not closing
        dispatcher.release_call_slot.assert_not_awaited()


def test_an_unknown_status_is_passed_through_raw():
    parsed = _provider().parse_status_callback(
        {"CallId": "CA9f8e", "CallStatus": "awaiting_caller"}
    )
    assert parsed["status"] == "awaiting_caller"


def _request(url, params, signature):
    headers = {"x-signature": signature} if signature else {}
    return SimpleNamespace(
        url=url, headers=headers, form=AsyncMock(return_value=params)
    )


def _routes(module, monkeypatch, provider, mode="koreaaitel", process=None):
    run = SimpleNamespace(
        id=42, mode=mode, workflow=SimpleNamespace(organization_id=11)
    )
    monkeypatch.setattr(
        module.db_client, "get_workflow_run_by_id", AsyncMock(return_value=run)
    )
    monkeypatch.setattr(
        module, "get_telephony_provider_for_run", AsyncMock(return_value=provider)
    )
    if process:
        monkeypatch.setattr(module, "_process_status_update", process)


async def test_outbound_voiceml_fetch_is_signature_verified(monkeypatch):
    _routes(twiml_routes, monkeypatch, _provider())
    params = {"CallId": "CA9f8e", "AccountId": "AC1a2b", "Direction": "outbound"}
    signed = compute_signature(SECRET, URL, params)

    with _endpoints():
        ok = await twiml_routes.handle_twiml_webhook(
            7, 42, 11, _request(URL, params, signed)
        )
    ws_url = "wss://dograh.example/api/v1/telephony/ws/7/11/42"  # the inbound VoiceML
    assert f'<Stream url="{ws_url}"/>' in ok.body.decode()
    assert f'<Connect action="{BASE}/koreaaitel/stream-ended/42">' in ok.body.decode()

    for url, sent, signature in [
        (URL, {**params, "CallId": "CA-other"}, signed),  # tampered
        (URL.replace("42", "43"), params, signed),  # another run's URL
        (URL, params, None),  # unsigned
    ]:
        with pytest.raises(HTTPException) as excinfo:
            await twiml_routes.handle_twiml_webhook(
                7, 42, 11, _request(url, sent, signature)
            )
        assert excinfo.value.status_code == 401


async def test_status_callback_is_signature_verified_then_processed(monkeypatch):
    process = AsyncMock()
    _routes(status_routes, monkeypatch, _provider(), process=process)
    params = {"CallId": "CA9f8e", "CallStatus": "completed", "Duration": "12"}
    signed = compute_signature(SECRET, STATUS_URL, params)
    handle = status_routes.handle_koreaaitel_status_callback

    result = await handle(42, _request(STATUS_URL, params, signed))
    update = process.await_args.args[1]
    assert result == {"status": "success"} and update.status == Status.COMPLETED
    assert (update.call_id, update.duration) == ("CA9f8e", "12")

    process.reset_mock()
    for sent, signature in [
        ({**params, "CallStatus": "failed"}, signed),
        (params, None),
    ]:
        with pytest.raises(HTTPException) as excinfo:
            await handle(42, _request(STATUS_URL, sent, signature))
        assert excinfo.value.status_code == 401
    process.assert_not_awaited()


async def test_a_relay_signed_callback_is_refused_where_a_vendor_signed_one_passes(
    monkeypatch,
):
    relay = "relay_test"
    provider = _provider(relay_signing_secret=relay)
    process, update = AsyncMock(), AsyncMock()
    _routes(status_routes, monkeypatch, provider, process=process)
    monkeypatch.setattr(status_routes.db_client, "update_workflow_run", update)

    # Status callback.
    params = {"CallId": "CA9f8e", "CallStatus": "completed", "Duration": "12"}
    handle = status_routes.handle_koreaaitel_status_callback
    with pytest.raises(HTTPException) as excinfo:
        await handle(
            42,
            _request(STATUS_URL, params, compute_signature(relay, STATUS_URL, params)),
        )
    assert excinfo.value.status_code == 401
    process.assert_not_awaited()
    vendor = compute_signature(SECRET, STATUS_URL, params)
    assert await handle(42, _request(STATUS_URL, params, vendor)) == {
        "status": "success"
    }

    # Stream-ended callback: only the vendor-signed reason is kept.
    url = f"{BASE}/koreaaitel/stream-ended/42"
    ended = {"CallId": "CA9f8e", "StreamEvent": "stopped", "StreamCloseCode": "1000"}
    for key, kept in ((relay, False), (SECRET, True)):
        update.reset_mock()
        background = BackgroundTasks()
        await status_routes.handle_koreaaitel_stream_ended(
            42, _request(url, ended, compute_signature(key, url, ended)), background
        )
        await background()
        assert update.await_count == int(kept)

    # The outbound VoiceML fetch (the shared /twiml route) refuses the relay key too.
    _routes(twiml_routes, monkeypatch, provider)
    sent = {"CallId": "CA9f8e", "AccountId": "AC1a2b", "Direction": "outbound"}
    with _endpoints(), pytest.raises(HTTPException) as excinfo:
        await twiml_routes.handle_twiml_webhook(
            7, 42, 11, _request(URL, sent, compute_signature(relay, URL, sent))
        )
    assert excinfo.value.status_code == 401


async def test_status_callback_ignores_another_providers_run(monkeypatch):
    process = AsyncMock()
    ari_like = SimpleNamespace(verify_inbound_signature=AsyncMock(return_value=True))
    _routes(status_routes, monkeypatch, ari_like, mode="ari", process=process)

    handle = status_routes.handle_koreaaitel_status_callback
    assert (await handle(42, _request(STATUS_URL, {}, None)))["status"] == "ignored"
    process.assert_not_awaited()


async def test_stream_end_hangs_up_and_keeps_only_a_signed_reason(monkeypatch):
    update = AsyncMock()
    _routes(status_routes, monkeypatch, _provider())
    monkeypatch.setattr(status_routes.db_client, "update_workflow_run", update)
    url = f"{BASE}/koreaaitel/stream-ended/42"
    params = {
        "CallId": "CA9f8e",
        "Direction": "outbound",
        "StreamEvent": "failed",
        "StreamCloseCode": "",
        "StreamCloseReason": "",
    }
    signed = compute_signature(SECRET, url, params)
    handle = status_routes.handle_koreaaitel_stream_ended

    async def answer(sent, signature):
        background = BackgroundTasks()
        response = await handle(42, _request(url, sent, signature), background)
        assert (
            b"<Hangup/>" in response.body and response.media_type == "application/xml"
        )
        await background()  # runs after the reply

    await answer(params, signed)
    kept = update.await_args.kwargs["logs"]["koreaaitel_stream_end"]
    assert (kept["StreamEvent"], kept["StreamCloseCode"]) == ("failed", "")

    update.reset_mock()
    for sent, signature in [
        ({**params, "StreamEvent": "stopped"}, signed),
        (params, None),
    ]:
        await answer(sent, signature)
    update.assert_not_awaited()

    # A failing lookup still answers with the hang-up.
    monkeypatch.setattr(
        status_routes.db_client,
        "get_workflow_run_by_id",
        AsyncMock(side_effect=RuntimeError("db down")),
    )
    await answer(params, signed)
    update.assert_not_awaited()


@pytest.mark.parametrize(
    ("event", "code", "status"),
    [
        ("stopped", "1000", 200),
        ("stopped", "", 200),
        ("stopped", "1006", 503),
        ("stopped", "1012", 503),
        ("failed", "", 503),
    ],
)
async def test_a_broken_stream_sends_the_vendor_to_the_lines_fallback(
    event, code, status
):
    url = f"{BASE}/koreaaitel/stream-ended/42"
    sent = {"CallId": "CA9f8e", "StreamEvent": event, "StreamCloseCode": code}
    response = await status_routes.handle_koreaaitel_stream_ended(
        42, _request(url, sent, None), BackgroundTasks()
    )
    assert response.status_code == status


def test_relay_signing_secret_is_optional_and_reaches_the_provider():
    field = next(f for f in SPEC.ui_metadata.fields if f.name == "relay_signing_secret")
    assert (field.type, field.sensitive, field.required) == ("password", True, False)
    assert field.label == "Seoul relay signing secret"
    saved = SPEC.config_request_cls(account_id="AC1", signing_secret="s")
    assert saved.relay_signing_secret is None
    loaded = _config_loader({"relay_signing_secret": "k"})
    assert SPEC.provider_cls(loaded).relay_signing_secret == "k"


def test_api_key_is_optional_to_save_but_needed_to_dial():
    field = next(f for f in SPEC.ui_metadata.fields if f.name == "api_key")
    assert field.sensitive and not field.required
    assert SPEC.supports_outbound
    assert _config_loader({"api_key": "sk_test"})["api_key"] == "sk_test"

    def ready(numbers, **credentials):  # an inbound-only config has no key
        state = SimpleNamespace(active_phone_number_count=numbers)
        return SPEC.setup_checklist_resolver(credentials, state)

    keyless = ready(1)
    assert (
        not keyless.ready_for_outbound and "API Key" in keyless.outbound_blocked_reason
    )
    assert not ready(0, api_key="sk_test").ready_for_outbound  # still needs a number
    assert ready(1, api_key="sk_test").ready_for_outbound
