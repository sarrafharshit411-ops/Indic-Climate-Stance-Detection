"""Local React dashboard for the Indic dataset and its trained checkpoints."""
import csv
from functools import lru_cache
from typing import Literal
from pathlib import Path
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from backend.indic_release import CLASSIC, choose, results
from backend.indic import ARCHIVE, read_split
from backend.stance_adjustment import language_of
from backend.submission import LABEL_FORMATS, MAX_BYTES, export, input_rows

WEB = Path(__file__).with_name("indic_web")
app = FastAPI(title="JALVANI AI · जलवाणी")
app.mount("/assets", StaticFiles(directory=WEB / "assets"), name="indic-assets")

@app.get("/")
def index():
    return FileResponse(WEB/"indic.html")

app.get("/api/results")(results)

@lru_cache(maxsize=3)
def cached_split(split, modified):
    return read_split(split)

@app.get("/api/dataset")
def dataset_rows(split: Literal["Train","Validation","Internal test"] = "Train",
                 language: Literal["All","Hindi","Bengali"] = "All",
                 stance: Literal["All","Against","Favour","None"] = "All"):
    frame = cached_split(split, ARCHIVE.stat().st_mtime_ns)
    if language != "All":
        frame = frame[frame.language.eq(language)]
    if stance != "All":
        frame = frame[frame.label.eq(stance)]
    return {"total":len(frame),"rows":frame[["language","label","source","text"]].head(30).to_dict("records")}


class Input(BaseModel):
    text: str = Field(min_length=1,max_length=50000)
    model: str = CLASSIC

@app.get("/health")
def health():
    return {"status":"ok","dataset":"Indic verified"}

@app.post("/api/predict")
def predict(data: Input):
    if not data.text.strip():
        raise HTTPException(422,"Enter a nonempty comment.")
    try:
        label = choose(data.model)([data.text])[0]
    except ValueError as error:
        raise HTTPException(422,str(error)) from error
    return {"label":LABEL_FORMATS["Indic archive"][label],"script":language_of(data.text)}

async def receive_csv(request):
    payload = bytearray()
    async for chunk in request.stream():
        if len(payload)+len(chunk)>MAX_BYTES:
            raise HTTPException(413,"CSV exceeds 8 MiB.")
        payload.extend(chunk)
    return bytes(payload)

@app.post("/api/evaluation/check")
async def check_csv(request: Request):
    payload = await receive_csv(request)
    try:
        rows = input_rows(payload)
    except (ValueError,csv.Error) as error:
        raise HTTPException(422,str(error)) from error
    return {"rows":len(rows),"preview":[{"Id":key,"text":text} for key,text in rows[:8]]}

@app.post("/api/evaluation/export")
async def export_csv(request: Request, group: str = Query(pattern=r"^[A-Za-z0-9_-]{1,64}$"),
                     style: str = "Submission", model: str = CLASSIC):
    if style not in ("Submission","Indic archive"):
        raise HTTPException(422,"Choose a supported label format.")
    payload = await receive_csv(request)
    try:
        result = await run_in_threadpool(export,payload,choose(model),style)
    except (ValueError,csv.Error) as error:
        raise HTTPException(422,str(error)) from error
    return Response(result,media_type="text/csv",headers={"Content-Disposition":f'attachment; filename="output_{group}.csv"'})

