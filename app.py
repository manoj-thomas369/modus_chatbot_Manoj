import os
import re
import json
import uuid
from dotenv import load_dotenv
from typing import List, Dict, Any

from flask import Flask, request, render_template, jsonify, session
from werkzeug.utils import secure_filename

from sentence_transformers import SentenceTransformer
import numpy as np

import fitz  # PyMuPDF
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# -----------------------------
# App setup
# -----------------------------
app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-secret-key")
app.config["UPLOAD_FOLDER"] = os.environ.get("UPLOAD_FOLDER", "resume_store")
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# -----------------------------
# LLM (Groq) setup
# -----------------------------
from groq import Groq
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
if not GROQ_API_KEY:
    print("WARNING: GROQ_API_KEY is not set. Set it in your environment or .env file.")
client = Groq(api_key=GROQ_API_KEY)
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama3-8b-8192")

# -----------------------------
# Embedding model
# -----------------------------
EMBED_MODEL_NAME = os.environ.get("EMBED_MODEL", "all-MiniLM-L6-v2")
embedder = SentenceTransformer(EMBED_MODEL_NAME)

# -----------------------------
# In-memory store per session
# -----------------------------
# We'll keep a tiny in-memory store keyed by a user session id.
# Each session holds: {"chunks": List[str], "embeddings": np.ndarray, "history": List[Dict]}
STORE: Dict[str, Dict[str, Any]] = {}

# -----------------------------
# Helpers: text extraction & cleaning
# -----------------------------
def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract text from a PDF using PyMuPDF."""
    doc = fitz.open(pdf_path)
    texts = []
    for page in doc:
        texts.append(page.get_text("text"))
    return "\n".join(texts)

def clean_text(text: str) -> str:
    """Clean resume text: normalize whitespace, handle hyphenated breaks, remove empty lines, etc."""
    # Normalize newlines
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Join hyphenated line breaks: "machine-\nlearning" -> "machinelearning"
    text = re.sub(r"-\n", "", text)

    # Replace multiple spaces/tabs with single space
    text = re.sub(r"[ \t]+", " ", text)

    # Remove lines that are just page numbers (e.g., "1", "2 / 4", etc.)
    text = "\n".join(
        line for line in text.split("\n")
        if not re.match(r"^\s*(\d+\s*(/|\|)\s*\d+|\d+)\s*$", line.strip())
    )

    # Collapse >2 newlines into 2
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Trim spaces around lines
    text = "\n".join(l.strip() for l in text.split("\n"))

    return text.strip()

SECTION_HEADERS = [
    "SUMMARY", "PROFILE", "OBJECTIVE",
    "EXPERIENCE", "WORK EXPERIENCE", "PROFESSIONAL EXPERIENCE",
    "INTERNSHIP", "INTERNSHIPS",
    "PROJECTS", "ACADEMIC PROJECTS",
    "EDUCATION",
    "SKILLS", "TECHNICAL SKILLS", "SOFT SKILLS",
    "CERTIFICATIONS", "ACHIEVEMENTS", "AWARDS",
    "PUBLICATIONS",
    "VOLUNTEER", "VOLUNTEERING"
]

def split_into_sections(text: str) -> List[str]:
    """
    Split resume into logical sections based on common headings.
    Falls back to simple paragraph chunks if no headings found.
    """
    # Build a robust header regex (case-insensitive, start-of-line)
    header_pat = r"(?im)^(?:\s*(?:" + "|".join(re.escape(h) for h in SECTION_HEADERS) + r")\s*:?\s*)$"

    # Find all header positions
    matches = list(re.finditer(header_pat, text))
    if not matches:
        # Fallback: split by double newlines into paragraph-ish chunks
        paras = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 30]
        return paras

    # Include header and content until next header
    sections = []
    positions = [m.start() for m in matches] + [len(text)]
    headers = [m.group(0).strip() for m in matches]
    for i in range(len(matches)):
        start = positions[i]
        end = positions[i+1]
        chunk = text[start:end].strip()
        # Ensure section has some body text
        if len(chunk) > len(headers[i]) + 10:
            sections.append(chunk)
    return sections

def chunk_if_needed(sections: List[str], target_words: int = 200) -> List[str]:
    """
    Further split very large sections into smaller chunks by word count.
    """
    chunks: List[str] = []
    for sec in sections:
        words = sec.split()
        if len(words) <= target_words * 2:
            chunks.append(sec)
        else:
            for i in range(0, len(words), target_words):
                sub = " ".join(words[i:i+target_words]).strip()
                if len(sub) > 30:
                    chunks.append(sub)
    return chunks

# -----------------------------
# Embedding + retrieval
# -----------------------------
def embed_texts(texts: List[str]) -> np.ndarray:
    # Normalize embeddings to use cosine similarity via dot product
    vectors = embedder.encode(texts, normalize_embeddings=True)
    return np.asarray(vectors, dtype="float32")

def retrieve(session_id: str, query: str, k: int = 4) -> List[str]:
    store = STORE.get(session_id)
    if not store or "embeddings" not in store:
        return []

    query_vec = embedder.encode([query], normalize_embeddings=True)[0].astype("float32")
    docs = store["chunks"]
    embs = store["embeddings"]  # shape (N, D)

    # Cosine similarity via dot product (since normalized)
    sims = np.dot(embs, query_vec)
    top_idx = np.argsort(-sims)[:k].tolist()
    return [docs[i] for i in top_idx]

# -----------------------------
# LLM call
# -----------------------------
SYSTEM_PROMPT = (
    "You are a resume QA assistant. ONLY use the provided resume context to answer. "
    "If the answer isn't in the context, say you couldn't find it in the resume. "
    "Be concise and structured."
)

def call_groq(messages: List[Dict[str, str]]) -> str:
    resp = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        temperature=float(os.environ.get("LLM_TEMPERATURE", "0")),
        max_tokens=int(os.environ.get("LLM_MAX_TOKENS", "512"))
    )
    return resp.choices[0].message.content

# -----------------------------
# Session helpers
# -----------------------------
def get_session_id() -> str:
    if "sid" not in session:
        session["sid"] = str(uuid.uuid4())
    return session["sid"]

# -----------------------------
# Routes
# -----------------------------
@app.route("/", methods=["GET"])
def index():
    _ = get_session_id()  # ensure session created
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload_resume():
    sid = get_session_id()

    f = request.files.get("resume")
    if not f:
        return jsonify({"ok": False, "error": "No file uploaded."}), 400

    filename = secure_filename(f.filename)
    if not filename.lower().endswith(".pdf"):
        return jsonify({"ok": False, "error": "Please upload a PDF file."}), 400

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], f"{sid}_{filename}")
    f.save(filepath)

    raw_text = extract_text_from_pdf(filepath)
    cleaned = clean_text(raw_text)

    sections = split_into_sections(cleaned)
    chunks = chunk_if_needed(sections, target_words=180)

    embeddings = embed_texts(chunks)

    # Save to store
    STORE[sid] = {
        "chunks": chunks,
        "embeddings": embeddings,
        "history": []  # list of {"role": "user"/"assistant", "content": str}
    }

    return jsonify({"ok": True, "message": "Resume processed successfully.", "chunks": len(chunks)})

@app.route("/chat", methods=["POST"])
def chat():
    sid = get_session_id()
    data = request.get_json(force=True)
    user_msg = (data or {}).get("message", "").strip()
    if not user_msg:
        return jsonify({"ok": False, "error": "Empty message."}), 400

    store = STORE.get(sid)
    if not store:
        return jsonify({"ok": False, "error": "Please upload your resume first."}), 400

    # Retrieve relevant chunks
    retrieved = retrieve(sid, user_msg, k=4)
    context = "\n\n---\n\n".join(retrieved) if retrieved else ""

    # Build conversation for LLM
    history = store["history"]
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history[-8:])  # keep last 8 turns for brevity
    messages.append({"role": "user", "content": f"Resume context:\n{context}\n\nQuestion: {user_msg}"})

    # Call Groq
    try:
        answer = call_groq(messages)
    except Exception as e:
        return jsonify({"ok": False, "error": f"LLM error: {e}"}), 500

    # Update history
    history.append({"role": "user", "content": user_msg})
    history.append({"role": "assistant", "content": answer})
    store["history"] = history

    return jsonify({"ok": True, "answer": answer})

@app.route("/reset", methods=["POST"])
def reset():
    sid = get_session_id()
    if sid in STORE:
        del STORE[sid]
    return jsonify({"ok": True, "message": "Session cleared. Upload a new resume to start again."})

if __name__ == "__main__":
    app.run(debug=True)
