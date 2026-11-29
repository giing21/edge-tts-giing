from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel
import edge_tts

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

class TTSReq(BaseModel):
    text: str
    voice: str = "id-ID-ArdiNeural"
    rate: str = "+0%"
    pitch: str = "+0Hz"

@app.get("/")
@app.get("/health")
async def health():
    return {"status": "ok", "engine": "edge-tts"}

@app.post("/tts")
async def synth(req: TTSReq):
    r = req.rate.strip()
    if not r.startswith(("+", "-")):
        r = f"+{r}"
    p = req.pitch.strip()
    if not p.startswith(("+", "-")):
        p = f"+{p}"
    comm = edge_tts.Communicate(req.text, req.voice, rate=r, pitch=p)
    buf = bytearray()
    async for msg in comm.stream():
        if msg["type"] == "audio":
            buf.extend(msg["data"])
    return Response(content=bytes(buf), media_type="audio/mpeg")
  
