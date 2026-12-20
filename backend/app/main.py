"""FastAPI backend for the AI Spam Message Classifier."""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .classifier import SpamClassifier

FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"

app = FastAPI(
    title="AI Spam Message Classifier",
    description="Paste any SMS, email or chat message and find out if it is "
    "spam or legitimate, with the words that gave it away.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

classifier = SpamClassifier()


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=3, max_length=5000,
                      description="Message text to classify")


class BatchRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=20)


@app.get("/api/health")
def health():
    return {"status": "ok", "model": "tfidf-naive-bayes"}


@app.get("/api/stats")
def stats():
    return classifier.stats()


@app.post("/api/classify")
def classify(req: ClassifyRequest):
    return {"text": req.text, **classifier.predict(req.text)}


@app.post("/api/classify-batch")
def classify_batch(req: BatchRequest):
    results = []
    for text in req.texts:
        if len(text.strip()) < 3:
            raise HTTPException(status_code=400,
                                detail="Every message must be at least 3 characters.")
        results.append({"text": text, **classifier.predict(text)})
    spam_count = sum(1 for r in results if r["label"] == "spam")
    return {"results": results, "total": len(results), "spam_count": spam_count}


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

    @app.get("/")
    def index():
        return FileResponse(FRONTEND_DIR / "index.html")
