"""Local web app: serves the website and the translation API on 127.0.0.1."""
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .languages import CODES, LANGUAGES
from .translator import Translator

STATIC = Path(__file__).resolve().parent.parent / "static"
MAX_CHARS, MAX_LINES = 1000, 20

translator = Translator(demo=os.environ.get("NMT_DEMO") == "1")


@asynccontextmanager
async def lifespan(_app):
    # Load in the background so the page opens immediately and shows a "loading" status.
    threading.Thread(target=translator.load, daemon=True).start()
    yield


app = FastAPI(title="Indic NMT (Exp 10)", lifespan=lifespan)


class TranslateRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_CHARS)
    lang: str
    direction: Literal["en-xx", "xx-en"]


@app.get("/api/health")
def health():
    return {
        "status": translator.status,
        "message": translator.message,
        "model": translator.model_id,
        "device": translator.device_name,
        "demo": translator.demo,
    }


@app.get("/api/languages")
def languages():
    return [{"code": k, "name": v[1], "script": v[2]} for k, v in LANGUAGES.items()]


@app.post("/api/translate")
def translate(req: TranslateRequest):
    if translator.status != "ready":
        raise HTTPException(503, "The model is still loading. Wait for the green 'Model ready' badge.")
    if req.lang not in CODES:
        raise HTTPException(400, f"Unknown language '{req.lang}'.")
    lines = req.text.replace("\r\n", "\n").split("\n")
    nonempty = [i for i, t in enumerate(lines) if t.strip()]
    if not nonempty:
        raise HTTPException(400, "Nothing to translate.")
    if len(nonempty) > MAX_LINES:
        raise HTTPException(400, f"Please keep it to {MAX_LINES} lines or fewer.")
    t0 = time.perf_counter()
    try:
        done = translator.translate([lines[i].strip() for i in nonempty], req.lang, req.direction)
    except Exception as e:
        raise HTTPException(500, f"Translation failed: {type(e).__name__}: {e}")
    for i, t in zip(nonempty, done):
        lines[i] = t
    return {"translation": "\n".join(lines), "seconds": time.perf_counter() - t0, "device": translator.device_name}


# The website itself (must be mounted last so /api/* wins).
app.mount("/", StaticFiles(directory=STATIC, html=True), name="site")
