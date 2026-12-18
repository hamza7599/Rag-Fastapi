
## Run
`pip install -r requirements.txt && uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}`

Endpoints: `POST /documents`, `POST /upload`, `POST /query`, `GET /health`, docs at `/docs`.
Retrieval is in-memory BM25; documents reset on restart.
