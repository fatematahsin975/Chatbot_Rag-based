## RAG Medical Policy Chatbot

FastAPI-only RAG chatbot that answers questions from local medical policy documents.

### Setup

1. Create a virtual environment and install dependencies.
2. Set `OPENAI_API_KEY` in your environment or `.env`.
3. Run the API and use Swagger at `/docs`.

### Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:OPENAI_API_KEY='YOUR_KEY'
uvicorn app.main:app --reload
```

### Notes

- Documents live in `data/`. Add or update files and call `/ingest` to rebuild the index.
- The API returns source citations for each answer.