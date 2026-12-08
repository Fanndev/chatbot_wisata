"""
FanChatBot - Backend FastAPI untuk RAG Chatbot Pariwisata Indonesia
Jalankan: uvicorn main:app --reload --host 0.0.0.0 --port 8000
"""
import os
import uuid
from typing import Optional
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv

from rag_engine import build_rag_engine, RAGEngine

load_dotenv()

# ─────────────────────────────────────────────────────────────────────────────
#  Config
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
KB_PATH = BASE_DIR / "data" / "knowledge_base.json"
STATIC_DIR = BASE_DIR / "static"

# LLM provider: "openai", "gemini", atau "fallback" (offline, tidak butuh API key)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "fallback")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")

# ─────────────────────────────────────────────────────────────────────────────
#  App Initialization
# ─────────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="FanChatBot - Pariwisata Indonesia",
    description="RAG-powered chatbot untuk informasi wisata Indonesia",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# ─────────────────────────────────────────────────────────────────────────────
#  RAG Engine & Session Management
# ─────────────────────────────────────────────────────────────────────────────
print(f"[Config] LLM Provider: {LLM_PROVIDER}")
print(f"[Config] Knowledge Base: {KB_PATH}")

rag_engine: RAGEngine = build_rag_engine(
    kb_path=str(KB_PATH),
    llm_provider=LLM_PROVIDER,
    api_key=LLM_API_KEY or None,
    model=LLM_MODEL or None,
)

# Multi-session support (simple in-memory, production: gunakan Redis)
sessions: dict[str, RAGEngine] = {}


def get_or_create_session(session_id: str) -> RAGEngine:
    """Get atau buat session RAG engine baru."""
    if session_id not in sessions:
        sessions[session_id] = build_rag_engine(
            kb_path=str(KB_PATH),
            llm_provider=LLM_PROVIDER,
            api_key=LLM_API_KEY or None,
            model=LLM_MODEL or None,
        )
    return sessions[session_id]


# ─────────────────────────────────────────────────────────────────────────────
#  Pydantic Models
# ─────────────────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None

class ChatResponse(BaseModel):
    answer: str
    session_id: str
    references: list[dict]
    llm_provider: str

class ResetRequest(BaseModel):
    session_id: str

class SearchRequest(BaseModel):
    query: str
    top_k: int = 5


# ─────────────────────────────────────────────────────────────────────────────
#  Routes
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    """Serve main chat UI."""
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return HTMLResponse("<h1>FanChatBot - API running. Frontend not found.</h1>")


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "ok",
        "llm_provider": LLM_PROVIDER,
        "knowledge_base_docs": len(rag_engine.vector_store.documents),
        "vocab_size": len(rag_engine.vector_store.vocab),
    }


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """
    Endpoint utama RAG chatbot.
    
    - Retrieve dokumen relevan dari knowledge base
    - Augment context
    - Generate jawaban via LLM
    """
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Pesan tidak boleh kosong.")
    
    # Buat atau ambil session
    session_id = req.session_id or str(uuid.uuid4())
    engine = get_or_create_session(session_id)
    
    # RAG pipeline
    answer, retrieved_docs = engine.chat(req.message)
    
    # Format references (hanya kirim metadata ringkas)
    references = [
        {
            "id": doc.get("id"),
            "title": doc.get("title"),
            "category": doc.get("category"),
            "tags": doc.get("tags", []),
        }
        for doc in retrieved_docs
    ]
    
    return ChatResponse(
        answer=answer,
        session_id=session_id,
        references=references,
        llm_provider=LLM_PROVIDER,
    )


@app.post("/api/reset")
async def reset_session(req: ResetRequest):
    """Reset conversation history untuk session tertentu."""
    if req.session_id in sessions:
        sessions[req.session_id].reset_conversation()
    return {"status": "ok", "message": f"Session {req.session_id} direset."}


@app.post("/api/search")
async def search_knowledge(req: SearchRequest):
    """
    Endpoint untuk mencari dokumen relevan di knowledge base
    (berguna untuk debugging dan eksplorasi).
    """
    results = rag_engine.vector_store.search(req.query, top_k=req.top_k)
    return {
        "query": req.query,
        "results": [
            {
                "title": doc["title"],
                "category": doc["category"],
                "score": round(score, 4),
                "preview": doc["content"][:200] + "...",
                "tags": doc.get("tags", []),
            }
            for doc, score in results
        ],
    }


@app.get("/api/knowledge")
async def list_knowledge():
    """List semua dokumen di knowledge base."""
    return {
        "total": len(rag_engine.vector_store.documents),
        "documents": [
            {
                "id": doc.get("id"),
                "title": doc.get("title"),
                "category": doc.get("category"),
                "tags": doc.get("tags", []),
            }
            for doc in rag_engine.vector_store.documents
        ],
    }
