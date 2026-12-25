from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .schemas import AssessRequest, AssessResponse, ChatRequest, ChatResponse
from .dataset import corpus_summary, load_corpus
from .retrieval import corpus
from .assistant import answer
from .agent import run_agent
from .gemini import service_status

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Nala AI",
    description="Phase 10: local-first bilingual welfare scheme assistant and eligibility assessment",
    version="1.0.0",
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "nala-ai",
        "phase": 4,
        "version": "0.4.0",
        "dataset_ready": True,
        "scheme_count": corpus_summary()["schemes"],
        "retrieval_ready": bool(corpus()[0]),
        **service_status(),
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    return ChatResponse(**answer(request.question, request.language, request.use_online))


@app.get("/api/dataset")
def dataset_info():
    return corpus_summary()


@app.get("/api/schemes")
def list_schemes():
    schemes, _, _ = load_corpus()
    return schemes


@app.get("/api/schemes/{scheme_id}")
def scheme_details(scheme_id: str):
    schemes, sources, evidence = load_corpus()
    scheme = next((s for s in schemes if s["scheme_id"] == scheme_id), None)
    if scheme is None:
        raise HTTPException(status_code=404, detail="Scheme not found")
    return {"scheme": scheme,
            "sources": [s for s in sources if s["scheme_id"] == scheme_id],
            "evidence": [e for e in evidence if e["scheme_id"] == scheme_id]}


@app.post("/api/assess", response_model=AssessResponse)
def assess(request: AssessRequest):
    return AssessResponse(**run_agent(request.question, request.language, request.use_online, request.profile))
