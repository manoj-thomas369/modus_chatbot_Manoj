# Resume RAG Chatbot (Groq + Tailwind UI)

A conversational app that answers questions **only** from your uploaded resume using a light-weight RAG pipeline:
- Extract & clean text from your PDF resume
- Split into logical sections (Projects, Experience, Skills, Education)
- Create dense embeddings (Sentence-Transformers)
- Retrieve relevant chunks for each question
- Generate answers with **Groq LLM** (Llama 3)
- Chat UI built with **Tailwind** (no build step, CDN)

## 1) Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` (copy from `.env.example`) and set your `GROQ_API_KEY`.

## 2) Run

```bash
python app.py
```
Open http://127.0.0.1:5000

## 3) How it works (Step by Step)

1. **Upload**: You upload a resume (PDF). The server extracts text via PyMuPDF.
2. **Clean**: We normalize whitespace, remove page numbers, and fix hyphenated line breaks.
3. **Sectionize & Chunk**: Split by common resume headers; large sections are subdivided into ~180-word chunks.
4. **Embed**: Convert chunks to vectors (`all-MiniLM-L6-v2`), normalized for cosine similarity.
5. **Retrieve**: For each user question, we find the top-4 most similar chunks using a simple dot product (no FAISS dependency required).
6. **Generate**: We pass the retrieved context + chat history to **Groq** (`llama3-8b-8192`) with a system prompt that *restricts answers to your resume only*.
7. **Chat**: A Tailwind UI shows a ChatGPT-like conversation, with memory maintained per browser session.

## 4) Important Files

- `app.py` — Flask backend, RAG pipeline, Groq calls, endpoints
- `templates/index.html` — Tailwind chat UI
- `static/style.css` — Optional extra CSS (Tailwind is CDN-loaded)
- `requirements.txt` — Python dependencies
- `.env.example` — Environment variables template

## 5) Notes & Tips

- If your resume doesn't use standard headings, the app falls back to paragraph chunks.
- For production, add authentication, persistent storage, and a proper WSGI server.
- To support DOCX, add `python-docx` and adapt the extractor.

## 6) Example Questions

- "Summarize my experience."
- "Explain my projects."
- "What are my top skills?"
- "Which tools and frameworks do I know?"
- "Do I have leadership or internship experience?"
