# LocalDoc AI — Chat with Your PDFs 📄🤖

**A private, local Retrieval-Augmented Generation (RAG) chatbot** built with Python, Streamlit, Ollama, Llama 3.2, Nomic Embed Text and FAISS. Ask questions about one or more PDFs without sending documents to a paid cloud AI API.

> **Status:** Portfolio prototype. Code and mocked unit tests are included; local Ollama inference has not been verified on your machine.

## Features

- Upload multiple text-based PDF files
- Extract page-specific text and create overlapping chunks
- Generate embeddings locally with Ollama's `nomic-embed-text`
- Search relevant chunks using FAISS cosine similarity
- Generate context-grounded answers with local Llama 3.2
- Show numbered document source excerpts and maintain in-session chat history
- Switch between Llama 3.2 3B and 1B models

## Architecture

```text
PDF upload → PyPDF extraction → overlapping chunks
          → Ollama embeddings → FAISS index
Question   → query embedding → top-k document chunks
          → local Llama 3.2 → answer + source excerpts
```

## Technology stack

| Category | Technology |
| --- | --- |
| Language | Python |
| UI | Streamlit |
| Local LLM | Ollama + Llama 3.2 |
| Embeddings | Nomic Embed Text |
| Vector similarity search | FAISS |
| PDF extraction | PyPDF |
| Testing | unittest + mocks |

## Getting started

Use **Python 3.11 or 3.12** and install [Ollama](https://ollama.com/download).

**1. Download the models:**

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

For lower-memory computers, optionally use `ollama pull llama3.2:1b` and select that model in the application.

**2. Clone the repository and install dependencies:**

```bash
git clone https://github.com/Lohith483735/ai-document-chatbot.git
cd ai-document-chatbot
python -m venv .venv
```

Activate the virtual environment:

- Windows PowerShell: `\.venv\Scripts\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

```bash
python -m pip install -r requirements.txt
```

**3. Start Ollama**, if it is not already running:

```bash
ollama serve
```

**4. Start the Streamlit application** in another terminal:

```bash
python -m streamlit run app.py --server.address 127.0.0.1
```

Open http://127.0.0.1:8501, upload PDFs, select **Index documents**, and ask questions.

## Run unit tests

```bash
python -m unittest discover -s tests -v
```

Tests mock local model calls. They are separate from end-to-end inference with Ollama.

## Project structure

```text
ai-document-chatbot/
├── app.py
├── rag.py
├── requirements.txt
├── tests/
│   └── test_rag.py
├── .gitignore
└── README.md
```

## Limitations and privacy

- Text-based PDFs only; scanned PDFs require OCR.
- Complex formatting and tables may extract imperfectly.
- Verify answers against source excerpts; model responses can still be incorrect.
- Conversation history is displayed, but each question is searched independently.
- Files and embeddings remain in local app session memory. No cloud AI API is used, but initial dependency/model downloads require internet access.
- Built as a **local single-user prototype**, not a public deployment or security-hardened service.
- Add screenshots and benchmark results after testing on your computer.

## Author

Created by [Lohith](https://github.com/Lohith483735), an aspiring Software Engineer interested in Python, Java, AI/ML and Generative AI.
