import base64
import io
import os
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

RATE_LIMIT = 35
RATE_WINDOW = 60.0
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
    allow_headers=["Content-Type"],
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
    if origin and origin not in ALLOWED_ORIGINS:
        raise HTTPException(status_code=403, detail="Origin tidak diizinkan")
    ip = (request.headers.get("x-forwarded-for") or "local").split(",")[0].strip()
    now = time.monotonic()
    recent = [t for t in _hits[ip] if now - t < RATE_WINDOW]
    if len(recent) >= RATE_LIMIT:
        raise HTTPException(status_code=429, detail="Terlalu banyak permintaan, tunggu 1 menit")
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
        "error": err,
        "gemini_ready": bool(os.environ.get("GEMINI_API_KEY")),
    }

@app.post("/tts")
async def edge_synth(req: EdgeReq, request: Request):
    guard(request)
    import edge_tts
    txt = req.text.strip()
    if not txt:
        raise HTTPException(status_code=400, detail="Teks kosong")
    r = clamp_unit(req.rate, "%", -45, 80)
    p = clamp_unit(req.pitch, "Hz", -40, 40)
    comm = edge_tts.Communicate(txt[:1800], req.voice, rate=r, pitch=p)
    buf = bytearray()
    async for msg in comm.stream():
        if msg["type"] == "audio":
            buf.extend(msg["data"])
    if not buf:
        raise HTTPException(status_code=502, detail="Audio kosong")
    return Response(content=bytes(buf), media_type="audio/mpeg")

@app.post("/gemini")
async def gemini_synth(req: GeminiReq, request: Request):
    guard(request)
    import httpx
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise HTTPException(status_code=400, detail="GEMINI_API_KEY belum diset")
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
    async with httpx.AsyncClient(timeout=45) as client:
        res = await client.post(url, json=payload)
    if res.status_code != 200:
        raise HTTPException(status_code=res.status_code, detail="Gagal Gemini TTS")
    b64 = res.json()["candidates"][0]["content"]["parts"][0]["inlineData"]["data"]
    pcm = base64.b64decode(b64)
    wav_io = io.BytesIO()
    with wave.open(wav_io, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(pcm)
    return Response(content=wav_io.getvalue(), media_type="audio/wav")
