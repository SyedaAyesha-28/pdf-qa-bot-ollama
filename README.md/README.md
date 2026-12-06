# Local PDF Question Answering Bot with Ollama

A Gradio application that answers questions from uploaded PDFs using retrieval-augmented generation (RAG). It uses LangChain to load and split PDFs, Ollama to create embeddings and generate answers locally, and Chroma as an in-memory vector store. Answers include source PDF names and page numbers.

## Features

- Upload one or more text-based PDF files.
- Split document text into overlapping sections and index embeddings in batches of 32.
- Retrieve the four most relevant sections for a question.
- Generate an answer using the local Ollama model and cite source pages.
- Show embedding progress while indexing.

## Requirements

- Python 3.11
- [Ollama for Windows](https://ollama.com/download/windows) (or install Ollama for your operating system)
- Enough disk space and memory for local models

## Install and run on Windows

Open PowerShell in the project folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Download the default answer and embedding models:

```powershell
ollama pull llama3.2
ollama pull nomic-embed-text
```

Ollama Desktop usually starts its local server automatically. Otherwise, run `ollama serve` in a separate terminal. Then start the interface:

```powershell
python app.py
```

Open http://127.0.0.1:7860, upload PDFs, choose **Load and index PDFs**, then enter a question. The index stays in memory while the app is running, so re-index documents after restarting.

## Choose different Ollama models

The defaults are `llama3.2` for answer generation and `nomic-embed-text` for embeddings. If you use different models, first confirm their names with `ollama list`, then set them in PowerShell:

```powershell
$env:OLLAMA_MODEL = "your-chat-model"
$env:OLLAMA_EMBEDDING_MODEL = "your-embedding-model"
python app.py
```

The app expects Ollama at `http://localhost:11434`; set `OLLAMA_BASE_URL` to change it.

## Share a temporary live demo

The app uses Ollama on your own computer. Keep Ollama running, then create a public Gradio tunnel link from PowerShell:

```powershell
$env:GRADIO_SHARE = "true"
python app.py
```

Copy the `https://....gradio.live` link printed in the terminal. Your PC must stay awake and online, and the app must remain running. The link is public, can use your PC's resources, and expires after 72 hours. Upload only documents you are allowed to share. For a permanent hosted link, both the Gradio app and an Ollama model need to run on a hosting service; that may require paid compute.

## Project files

- `app.py` — Gradio interface, PDF RAG pipeline, and batched Ollama embeddings.
- `requirements.txt` — pinned Python dependencies used for the lab.
- `.gitignore` — excludes virtual environments, local secrets, PDFs, and generated indexes.

This is a learning demo. Check answers against the cited source pages.
