"""Read-only CPU deployment with a browser interface and CSV export."""
import csv
from pathlib import Path
import joblib
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from backend.submission import MAX_BYTES, export

app = FastAPI(title="GWSD AI")
model = joblib.load(Path(__file__).resolve().parents[1] / "models/production/portable.joblib")
internal = {"agrees":"AGREE","disagrees":"DISAGREE","neutral":"NEUTRAL"}


class Input(BaseModel):
    text: str = Field(min_length=1, max_length=50000)


@app.get("/health")
def health():
    return {"status":"ok","model_loaded":True}


@app.post("/predict")
def predict(data: Input):
    if not data.text.strip():
        raise HTTPException(422,"Enter text.")
    return {"label":str(model.predict([data.text])[0]).upper()}


@app.post("/predict/batch")
def batch(items: list[Input]):
    if not 1 <= len(items) <= 256 or any(not item.text.strip() for item in items):
        raise HTTPException(422,"Provide 1 to 256 nonempty texts.")
    return [dict(label=str(v).upper()) for v in model.predict([item.text for item in items])]


@app.post("/predict/csv")
async def predict_csv(request: Request):
    buf=bytearray()
    async for chunk in request.stream():
        if len(buf)+len(chunk)>MAX_BYTES:
            raise HTTPException(413,"CSV exceeds 8 MiB.")
        buf.extend(chunk)
    from starlette.concurrency import run_in_threadpool
    try:
        data=await run_in_threadpool(export,bytes(buf),lambda texts, progress=None: [internal[label] for label in model.predict(texts)])
    except (ValueError,csv.Error) as exc:
        raise HTTPException(422,str(exc)) from exc
    return Response(data,media_type="text/csv")


WEB = Path(__file__).with_name("web")
if WEB.is_dir():
    app.mount("/assets", StaticFiles(directory=WEB / "assets"), name="assets")


@app.get("/", response_class=FileResponse)
def index():
    page = WEB / "index.html"
    return FileResponse(page if page.is_file() else Path(__file__).with_name("index.html"))
