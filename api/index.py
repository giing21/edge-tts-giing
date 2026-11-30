import asyncio
import base64
import io
import os
import re
import time
import wave
from collections import defaultdict
from urllib.parse import parse_qs
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel

ALLOWED_ORIGINS = [
    "https://giing.mobie.in",
    "http://giing.mobie.in",
    "https://www.giing.mobie.in",
    "http://www.giing.mobie.in",
    "https://edge-tts-giing.vercel.app",
]

APP_TOKEN = os.environ.get("GIING_APP_TOKEN", "giing-v3-hd-9x4k")
VOICE_RE = re.compile(r"^[a-zA-Z0-9_-]{2,40}$")
RATE_LIMIT = 40
RATE_WINDOW = 60.0
BURST_LIMIT = 8
BURST_WINDOW = 5.0
_hits = defaultdict(list)

class PathFixMiddleware:
    def __init__(self, asgi_app):
        self.asgi_app = asgi_app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope.get("path", "").startswith("/api/index"):
            qs = parse_qs(scope.get("query_string", b"").decode("utf-8", "ignore"))
            p = qs.get("p", [""])[0].lstrip("/")
            scope = dict(scope)
            scope["path"] = "/" + p
        await self.asgi_app(scope, receive, send)

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-Giing-Key"],
    max_age=86400,
)
app.add_middleware(PathFixMiddleware)

class EdgeReq(BaseModel):
    text: str
    voice: str = "id-ID-ArdiNeural"
    rate: str = "+0%"
    pitch: str = "+0Hz"

class GeminiReq(BaseModel):
    text: str
    voice: str = "Kore"
    style: str = "natural human speaker"
    lang: str = "Indonesia"

def guard(request: Request):
    origin = (request.headers.get("origin") or "").rstrip("/")
    referer = (request.headers.get("referer") or "").strip()
    token = (request.headers.get("x-giing-key") or "").strip()
    origin_ok = origin in ALLOWED_ORIGINS
    ref_ok = any(referer.startswith(o) for o in ALLOWED_ORIGINS)
    if not (origin_ok or ref_ok) or token != APP_TOKEN:
        raise HTTPException(status_code=403, detail="Akses ditolak")
    ip = (request.headers.get("x-forwarded-for") or "local").split(",")[0].strip()
    now = time.monotonic()
    recent = [t for t in _hits[ip] if now - t < RATE_WINDOW]
    burst = [t for t in recent if now - t < BURST_WINDOW]
    if len(burst) >= BURST_LIMIT:
        raise HTTPException(status_code=429, detail="Terlalu cepat, jeda beberapa detik")
    if len(recent) >= RATE_LIMIT:
        raise HTTPException(status_code=429, detail="Batas permintaan tercapai, tunggu 1 menit")
    recent.append(now)
    _hits[ip] = recent
    if len(_hits) > 400:
        _hits.clear()

def clamp_unit(val: str, unit: str, lo: int, hi: int) -> str:
    try:
        num = int(float(val.replace(unit, "").replace("+", "").strip()))
    except Exception:
        num = 0
    num = max(lo, min(hi, num))
    return f"+{num}{unit}" if num >= 0 else f"{num}{unit}"

async def _stream_edge(txt: str, voice: str, rate: str, pitch: str) -> bytes:
    import edge_tts
    comm = edge_tts.Communicate(txt, voice, rate=rate, pitch=pitch)
    buf = bytearray()
    async for msg in comm.stream():
        if msg["type"] == "audio":
            buf.extend(msg["data"])
    return bytes(buf)

@app.get("/")
@app.get("/health")
async def health():
    edge_ok = True
    err = None
    try:
        import edge_tts  # noqa: F401
    except Exception as e:
        edge_ok = False
        err = str(e)
    return {
        "status": "ok",
        "edge": edge_ok,
        "secure": True,
        "hardened": True,
        "error": err,
        "gemini_ready": bool(os.environ.get("GEMINI_API_KEY")),
    }

@app.post("/tts")
async def edge_synth(req: EdgeReq, request: Request):
    guard(request)
    txt = req.text.strip()
    if not txt:
        raise HTTPException(status_code=400, detail="Teks kosong")
    if not VOICE_RE.match(req.voice):
        raise HTTPException(status_code=400, detail="Voice tidak valid")
    r = clamp_unit(req.rate, "%", -45, 80)
    p = clamp_unit(req.pitch, "Hz", -40, 40)
    try:
        audio = await asyncio.wait_for(_stream_edge(txt[:1800], req.voice, r, p), timeout=25.0)
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Server Microsoft lambat merespons")
    if not audio:
        raise HTTPException(status_code=502, detail="Audio kosong")
    return Response(content=audio, media_type="audio/mpeg")

@app.post("/gemini")
async def gemini_synth(req: GeminiReq, request: Request):
    guard(request)
    import httpx
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise HTTPException(status_code=400, detail="GEMINI_API_KEY belum diset")
    if not VOICE_RE.match(req.voice or "Kore"):
        raise HTTPException(status_code=400, detail="Voice tidak valid")
    prompt = f"Speak in {req.lang} with a {req.style} tone. Natural human cadence: {req.text[:1500]}"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-tts:generateContent?key={key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": req.voice or "Kore"}}
            },
        },
    }
    try:
        async with httpx.AsyncClient(timeout=45) as client:
            res = await client.post(url, json=payload)
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Server Gemini lambat merespons")
    if res.status_code != 200:
        raise HTTPException(status_code=res.status_code, detail="Gagal Gemini TTS")
    b64 = None
    try:
        data = res.json()
        for cand in data.get("candidates") or []:
            for part in (cand.get("content") or {}).get("parts") or []:
                inl = part.get("inlineData") or {}
                if inl.get("data"):
                    b64 = inl["data"]
                    break
            if b64:
                break
    except Exception:
        b64 = None
    if not b64:
        raise HTTPException(status_code=502, detail="Audio Gemini kosong atau terblokir filter keamanan")
    pcm = base64.b64decode(b64)
    wav_io = io.BytesIO()
    with wave.open(wav_io, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(pcm)
    return Response(content=wav_io.getvalue(), media_type="audio/wav")
