import math
import re
from collections import Counter

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

app = FastAPI(title="Rag-Fastapi")

CHUNK_WORDS = 120
chunks: list[dict] = []  # {"source": str, "text": str, "tf": Counter}


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def split(text: str) -> list[str]:
    words = text.split()
    return [" ".join(words[i:i + CHUNK_WORDS]) for i in range(0, len(words), CHUNK_WORDS)]


def search(query: str, k: int) -> list[dict]:
    q = tokenize(query)
    n = len(chunks)
    if not q or not n:
        return []
    df = Counter()
    for c in chunks:
        df.update(set(c["tf"]))
    avg = sum(sum(c["tf"].values()) for c in chunks) / n
    scored = []
    for c in chunks:
        dl = sum(c["tf"].values())
        s = 0.0
        for t in set(q):
            f = c["tf"].get(t, 0)
            if not f:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            s += idf * f * 2.5 / (f + 1.5 * (0.25 + 0.75 * dl / avg))
        if s > 0:
            scored.append((s, c))
    scored.sort(key=lambda x: -x[0])
    return [{"score": round(s, 4), "source": c["source"], "text": c["text"]} for s, c in scored[:k]]


class Doc(BaseModel):
    source: str = "text"
    text: str


class Query(BaseModel):
    question: str
    top_k: int = 3


def add(source: str, text: str) -> int:
    parts = split(text)
    for p in parts:
        chunks.append({"source": source, "text": p, "tf": Counter(tokenize(p))})
    return len(parts)


@app.get("/")
def root():
    return {"service": "Rag-Fastapi", "documents_chunks": len(chunks), "docs": "/docs"}


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/documents")
def add_document(doc: Doc):
    return {"chunks_added": add(doc.source, doc.text)}


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    try:
        text = (await file.read()).decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(400, "Only UTF-8 text files are supported")
    return {"chunks_added": add(file.filename or "upload", text)}


@app.post("/query")
def query(q: Query):
    results = search(q.question, q.top_k)
    return {"question": q.question, "results": results}
