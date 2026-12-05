"""Drive N simulated Twilio calls into a local Dograh, with no carrier and no providers.

Dograh ships the per-process saturation gauge (GET /api/v1/health/active-calls,
api/services/observability/loop_lag.py) but no load driver; this is that driver.
Only for a local stack seeded by `setup`: it never needs a real number or a real key.

  setup  run in the api image: seeds an org whose model configuration points at `mock`
  mock   OpenAI-style LLM, Deepgram-protocol STT, ElevenLabs-protocol TTS (+ backups)
  drive  signed Twilio webhooks then Media Streams; prints audio pacing and turn latency
"""

import argparse, asyncio, audioop, base64, collections, hashlib, hmac, json, re, statistics, time, uuid, wave
from concurrent.futures import ProcessPoolExecutor

ACCOUNT, TOKEN = "AC" + "0" * 32, "load-test-token"
TO, FROM = "+12025550100", "+12025550101"  # fictional 555-01xx numbers
SPEECH = "/opt/venv/lib/python3.13/site-packages/pipecat/services/aws/nova_sonic/ready.wav"
REPLY = "Thanks for calling, I can help with that. Could you tell me the address of the property please?"


async def setup(a):
    from api.db import db_client

    user, _ = await db_client.get_or_create_user_by_provider_id("load-test-user")
    org, _ = await db_client.get_or_create_organization_by_provider_id("load-test-org", user.id)
    await db_client.add_user_to_organization(user.id, org.id)
    await db_client.update_user_selected_organization(user.id, org.id)

    async def conn(provider, path):
        row = await db_client.create_provider_connection(
            org.id, name=f"mock-{provider}-{path}", provider=provider,
            credentials={"api_key": "mock"}, connection_settings={"base_url": f"{a.mock}/{path}"})
        return str(row.uuid)

    def svc(c, **settings):
        return {"settings": settings, "provider_connection_uuid": c}

    stt = dict(model="nova-3-general", language="en")
    tts = dict(model="eleven_flash_v2_5", voice="mock")
    cfg = {"version": 3, "mode": "pipeline", "realtime": None, "embeddings": None, "llm_fallback": None,
           "llm": svc(await conn("openai", "llm/v1"), model="gpt-4.1-mini", temperature=0.2),
           "stt": svc(await conn("deepgram", "primary"), **stt),
           "tts": svc(await conn("elevenlabs", "primary"), **tts)}
    if a.fallbacks:  # same shape as the live workflows' stt_fallback / tts_fallback
        for kind, settings in (("stt", stt), ("tts", tts)):
            provider = "deepgram" if kind == "stt" else "elevenlabs"
            target = svc(await conn(provider, "backup"), **settings)
            cfg[f"{kind}_fallback"] = {"version": 1, "rules": [{"condition": {"type": "error"}, "target": target}]}
    row = await db_client.create_named_model_configuration(org.id, name=f"load-{uuid.uuid4().hex[:6]}", configuration=cfg)
    await db_client.set_default_named_model_configuration(org.id, row.uuid)

    definition = {"nodes": [{"id": "s", "type": "startCall", "position": {"x": 0, "y": 0}, "data": {
        "name": "Start", "greeting": "Hi, thanks for calling, how can I help?", "prompt": REPLY}}], "edges": []}
    if a.workflow:  # a real definition, minus everything that reaches outside this stack
        definition = json.load(open(a.workflow)).get("workflow_definition") or definition
        definition["nodes"] = [n for n in definition["nodes"] if n["type"] != "webhook"]
        for n in definition["nodes"]:
            n["data"].update({k: None for k in ("pre_call_fetch_url", "pre_call_fetch_credential_uuid") if k in n["data"]})
            n["data"].update({"tool_uuids": []} if "tool_uuids" in n["data"] else {})
        keep = {n["id"] for n in definition["nodes"]}
        definition["edges"] = [e for e in definition["edges"] if {e["source"], e["target"]} <= keep]
    wf = await db_client.create_workflow("load-test", definition, user.id, org.id)
    tc = await db_client.create_telephony_configuration(
        org.id, "load-test", "twilio", {"account_sid": ACCOUNT, "auth_token": TOKEN, "from_numbers": [TO]})
    await db_client.create_phone_number(org.id, tc.id, TO, country_code="US", inbound_workflow_id=wf.id)
    await db_client.upsert_configuration(org.id, "CONCURRENT_CALL_LIMIT", {"value": a.limit})
    print(json.dumps({"organization_id": org.id, "workflow_id": wf.id}))


def mock(a):
    import numpy as np
    from aiohttp import WSMsgType, web

    live = collections.Counter()

    async def llm(req):
        body = await req.json()
        usage = {"prompt_tokens": 3000, "completion_tokens": 30, "total_tokens": 3030}
        if not body.get("stream"):
            msg = {"role": "assistant", "content": "{}"}
            return web.json_response({"id": "m", "object": "chat.completion", "created": 0, "model": body["model"],
                                      "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}], "usage": usage})
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(req)
        await asyncio.sleep(a.llm_ttft)
        chunks = [{"content": w + " "} for w in REPLY.split()] + [{}]
        for i, delta in enumerate(chunks):
            last = i == len(chunks) - 1
            chunk = {"id": "m", "object": "chat.completion.chunk", "created": 0, "model": body["model"],
                     "choices": [{"index": 0, "delta": delta, "finish_reason": "stop" if last else None}]}
            await resp.write(f"data: {json.dumps(chunk | ({'usage': usage} if last else {}))}\n\n".encode())
            await asyncio.sleep(0.01)
        await resp.write(b"data: [DONE]\n\n")
        return resp

    def result(text, final):
        return json.dumps({"type": "Results", "channel_index": [0, 1], "duration": 1.0, "start": 0.0,
                           "is_final": final, "speech_final": final,
                           "channel": {"alternatives": [{"transcript": text, "confidence": 0.99, "words": []}]},
                           "metadata": {"request_id": "m", "model_info": {"name": "m", "version": "1", "arch": "m"}, "model_uuid": "m"}})

    async def stt(req):  # final transcript 300 ms after the caller stops, partials every 0.5 s
        ws = web.WebSocketResponse()
        await ws.prepare(req)
        kind, rate = "stt " + req.match_info["who"], int(req.query.get("sample_rate", 16000))
        live[kind] += 1
        speech = silence = partial = 0.0
        try:
            async for msg in ws:
                if msg.type != WSMsgType.BINARY:
                    continue
                dur = len(msg.data) / 2 / rate
                if np.abs(np.frombuffer(msg.data, "<i2")).max(initial=0) > 300:
                    speech, silence, partial = speech + dur, 0.0, partial + dur
                    if partial >= 0.5:
                        partial = 0.0
                        await ws.send_str(result("I need a roof", False))
                elif speech:
                    silence += dur
                    if silence >= 0.3:
                        speech = silence = partial = 0.0
                        await ws.send_str(result("I need a roof repair quote please", True))
        finally:
            live[kind] -= 1
        return ws

    async def tts(req):  # ~60 ms of audio per character, sent at ~10x real time
        ws = web.WebSocketResponse()
        await ws.prepare(req)
        kind, rate = "tts " + req.match_info["who"], int(req.query.get("output_format", "pcm_16000").split("_")[1])
        live[kind] += 1
        try:
            async for msg in ws:
                m = json.loads(msg.data) if msg.type == WSMsgType.TEXT else {}
                ctx, text = m.get("context_id"), (m.get("text") or "").strip()
                if text:
                    n = int(rate * 0.06 * len(text))
                    audio = (np.sin(np.arange(n) * 2 * np.pi * 220 / rate) * 3000).astype("<i2").tobytes()
                    step = rate // 10 * 2
                    for i in range(0, len(audio), step):
                        await ws.send_str(json.dumps({"audio": base64.b64encode(audio[i:i + step]).decode(), "contextId": ctx}))
                        await asyncio.sleep(0.01)
                if m.get("close_context"):
                    await ws.send_str(json.dumps({"isFinal": True, "contextId": ctx}))
        finally:
            live[kind] -= 1
        return ws

    app = web.Application()
    app.router.add_post("/llm/v1/chat/completions", llm)
    app.router.add_get("/{who}/v1/listen", stt)
    app.router.add_get("/{who}/v1/text-to-speech/{voice}/multi-stream-input", tts)
    app.router.add_get("/stats", lambda _: web.json_response(dict(live)))
    web.run_app(app, port=a.port, access_log=None)


def caller_audio():
    """1.5 s of speech then 4.5 s of silence, as 20 ms mu-law frames at 8 kHz."""
    with wave.open(SPEECH) as w:
        pcm, _ = audioop.ratecv(w.readframes(w.getnframes()), 2, 1, w.getframerate(), 8000, None)
    speech = audioop.lin2ulaw((pcm * 3)[: 8000 * 3], 2)[:12000]
    cycle = speech + b"\xff" * 36000
    return [base64.b64encode(cycle[i:i + 160]).decode() for i in range(0, len(cycle), 160)]


async def one_call(a, http, frames, out):
    sid, stream = "CA" + uuid.uuid4().hex, "MZ" + uuid.uuid4().hex
    form = {"AccountSid": ACCOUNT, "ApiVersion": "2010-04-01", "CallSid": sid, "CallStatus": "ringing",
            "Direction": "inbound", "From": FROM, "To": TO, "FromCountry": "US", "ToCountry": "US"}
    url = a.api + "/api/v1/telephony/inbound/run"
    sig = base64.b64encode(hmac.new(TOKEN.encode(), (url + "".join(k + form[k] for k in sorted(form))).encode(), hashlib.sha1).digest())
    async with http.post(url, data=form, headers={"X-Twilio-Signature": sig.decode()}) as r:
        found = re.search(r'<Stream url="([^"]+)"', await r.text())
    if not found:
        out["refused"] += 1
        return
    arrivals, speech_ends = [], []
    async with http.ws_connect(found.group(1).replace("&amp;", "&")) as ws:
        await ws.send_str(json.dumps({"event": "connected", "protocol": "Call", "version": "1.0.0"}))
        await ws.send_str(json.dumps({"event": "start", "streamSid": stream, "start": {
            "accountSid": ACCOUNT, "streamSid": stream, "callSid": sid, "tracks": ["inbound"], "customParameters": {},
            "mediaFormat": {"encoding": "audio/x-mulaw", "sampleRate": 8000, "channels": 1}}}))

        async def receive():
            async for msg in ws:
                event = json.loads(msg.data)
                if event.get("event") == "media":
                    arrivals.append((time.monotonic(), len(base64.b64decode(event["media"]["payload"])) / 8000))

        receiver = asyncio.create_task(receive())
        start = time.monotonic()
        for i in range(int(a.hold / 0.02)):
            await asyncio.sleep(max(0.0, start + i * 0.02 - time.monotonic()))
            await ws.send_str(json.dumps({"event": "media", "streamSid": stream, "media": {"payload": frames[i % len(frames)]}}))
            if i % len(frames) == 75:
                speech_ends.append(time.monotonic())
        await ws.send_str(json.dumps({"event": "stop", "streamSid": stream}))
        receiver.cancel()
    out["completed"] += 1
    bursts, current = [], []
    for t, d in arrivals:  # a burst is bot audio with no gap over 0.5 s
        if current and t - current[-1][0] > 0.5:
            bursts.append(current)
            current = []
        current.append((t, d))
    bursts.append(current)
    for b in (b for b in bursts if sum(d for _, d in b) >= 1.0):
        out["stretch"].append((b[-1][0] - b[0][0] + b[-1][1]) / sum(d for _, d in b))
    for end in speech_ends:
        first = next((t for t, _ in arrivals if end < t < end + 4.4), None)
        out["latency"].append(first - end if first else None)


async def drive_part(a, n, offset):
    import aiohttp

    out = {"refused": 0, "completed": 0, "stretch": [], "latency": []}
    out = collections.defaultdict(list, out)
    frames = caller_audio()
    async with aiohttp.ClientSession() as http:
        async def delayed(i):
            await asyncio.sleep((offset + i * a.procs) / a.rate)
            try:
                await one_call(a, http, frames, out)
            except Exception as e:  # a dropped call is a result, not a crash
                out["errors"].append(type(e).__name__)
        await asyncio.gather(*(delayed(i) for i in range(n)))
    return dict(out)


def pct(values, p):
    values = sorted(v for v in values if v is not None)
    return round(values[min(len(values) - 1, int(p / 100 * len(values)))], 3) if values else None


def drive(a):
    parts = [a.calls // a.procs + (i < a.calls % a.procs) for i in range(a.procs)]
    with ProcessPoolExecutor(a.procs) as pool:
        results = [f.result() for f in [pool.submit(asyncio.run, drive_part(a, n, i)) for i, n in enumerate(parts)]]
    merged = {k: sum((r.get(k, 0) if isinstance(r.get(k, 0), int) else r.get(k, []) for r in results), 0 if k in ("refused", "completed") else [])
              for k in ("refused", "completed", "stretch", "latency", "errors")}
    lat = merged["latency"]
    print(json.dumps({"calls": a.calls, "completed": merged["completed"], "refused": merged["refused"],
                      "errors": collections.Counter(merged["errors"]), "turns": len(lat),
                      "turns_unanswered": sum(v is None for v in lat),
                      "latency_s": {"p50": pct(lat, 50), "p95": pct(lat, 95)},
                      "stretch": {"p50": pct(merged["stretch"], 50), "p95": pct(merged["stretch"], 95),
                                  "max": pct(merged["stretch"], 100)}}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["setup", "mock", "drive"])
    p.add_argument("--mock", default="http://mock:9100")
    p.add_argument("--port", type=int, default=9100)
    p.add_argument("--api", default="http://api:8000")
    p.add_argument("--workflow", help="a Dograh workflow export to load instead of the one-node default")
    p.add_argument("--fallbacks", action="store_true", help="add STT/TTS backups like the live workflows")
    p.add_argument("--limit", type=int, default=1000, help="org CONCURRENT_CALL_LIMIT")
    p.add_argument("--llm-ttft", type=float, default=0.4)
    p.add_argument("--calls", type=int, default=10)
    p.add_argument("--rate", type=float, default=2.0, help="new calls per second")
    p.add_argument("--hold", type=float, default=90.0, help="seconds each call lasts")
    p.add_argument("--procs", type=int, default=4)
    args = p.parse_args()
    {"setup": lambda: asyncio.run(setup(args)), "mock": lambda: mock(args), "drive": lambda: drive(args)}[args.cmd]()
