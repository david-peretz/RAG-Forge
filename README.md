# RAG-Forge

FastAPI + LangChain + Chroma starter for Retrieval-Augmented Generation (RAG) with:
- OpenAI embeddings
- source citations in answers
- basic evaluation script

## Stack
- Python 3.11+
- FastAPI
- LangChain
- Chroma Vector DB
- OpenAI models

## Quick start
1. Clone and enter project:
   ```bash
   git clone https://github.com/david-peretz/RAG-Forge.git
   cd RAG-Forge
   ```
2. Create virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Configure environment:
   ```bash
   copy .env.example .env
   ```
   Fill `OPENAI_API_KEY` in `.env`.
4. Run API:
   ```bash
   uvicorn app.main:app --reload
   ```

## API
- `GET /health`
- `POST /ingest/path`
  - Body:
    ```json
    { "path": "data" }
    ```
  - Indexes `.pdf` and `.txt` files from a file or directory path.
- `POST /query`
  - Body:
    ```json
    { "question": "What is the refund policy?", "k": 4 }
    ```
  - Returns answer with citations.

## Example flow
1. Put source files in `data/` (PDF or TXT).
2. Ingest:
   ```bash
   curl -X POST http://127.0.0.1:8000/ingest/path ^
     -H "Content-Type: application/json" ^
     -d "{\"path\":\"data\"}"
   ```
3. Ask:
   ```bash
   curl -X POST http://127.0.0.1:8000/query ^
     -H "Content-Type: application/json" ^
     -d "{\"question\":\"Summarize the policy\"}"
   ```

## Evaluation
Run simple citation hit-rate evaluation:
```bash
python scripts/eval.py --dataset eval/qa.sample.jsonl --k 4
```

Dataset format (`jsonl`, one row per question):
```json
{"question":"What is the refund policy?","expected_sources":["policy.pdf"]}
```

## Notes
- Chroma data is persisted under `chroma_db/`.
- For production use, add authentication, background jobs for ingestion, and stronger eval metrics.
