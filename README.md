# IntelliDocs AI — Document Intelligence Workspace

A Streamlit-based Retrieval-Augmented Generation (RAG) application for searching PDF, Word (`.docx`) and PowerPoint (`.pptx`) files with Google Gemini. It extracts document text, creates semantic embeddings, retrieves relevant passages with FAISS, and generates answers with source references.

## Features

- Multi-file PDF, DOCX and PPTX uploads.
- Page/slide-aware text extraction, including Word and PowerPoint tables.
- Overlapping text chunking and semantic retrieval.
- Gemini embeddings (`gemini-embedding-001`) with FAISS cosine-similarity search.
- Grounded question answering, document summaries and practice questions.
- Retrieved source passages and relevance scores.
- Modern responsive Streamlit workspace UI.
- API key configuration through local `.env` or the password field in the sidebar.

## Requirements

- Python 3.10+ (64-bit recommended).
- Google Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).
- Internet access for Gemini API calls.

## Windows setup (PowerShell)

```powershell
# Open this project folder
cd IntelliDocs_AI_Professional

# Create and activate a virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# Create your private environment file
Copy-Item .env.example .env
notepad .env

# Run the app
streamlit run app.py
```

Replace `YOUR_GEMINI_API_KEY_HERE` in `.env` with your own key. Alternatively, paste the key into the password field in the app sidebar.

## macOS / Linux setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
# Edit .env and add your own Gemini API key
streamlit run app.py
```

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | — | Private Google Gemini API key |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Text generation model |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` | Semantic embedding model |

Model availability and quota depend on your Google AI Studio project. If generation fails with a model-not-found or permission error, check the model's availability for your key in AI Studio and update `GEMINI_MODEL` to a model enabled for your project. The model ID is configurable in the sidebar and `.env`.

## Project structure

```text
IntelliDocs_AI_Professional/
├── app.py
├── src/
│   ├── __init__.py
│   ├── document_loader.py
│   └── rag_engine.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
└── PROJECT_OVERVIEW.md
```

## Important limitations

- This version extracts embedded text; it does not run OCR on scanned/image-only PDFs.
- Embeddings are currently requested one chunk at a time, so very large documents may take time and use API quota.
- Extracted document text and prompts are sent to Google's Gemini API. Do not upload confidential material unless authorized.
- AI-generated answers can be wrong. Verify important claims against the displayed source passages.
- API usage may be subject to quotas and charges.

## Security

- The `.env` file is excluded by `.gitignore`. Never commit it.
- The example file contains only a placeholder; never put a real key in `.env.example`.
- If a key has been shared, uploaded, or committed, revoke it in Google AI Studio and create a replacement.
