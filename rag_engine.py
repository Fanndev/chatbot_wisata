"""
RAG Engine untuk FanChatBot Pariwisata
Menggunakan TF-IDF untuk embedding sederhana + cosine similarity sebagai vector store lokal.
Mendukung integrasi dengan OpenAI / Gemini API untuk LLM.
"""
import json
import os
import re
import math
from typing import List, Dict, Tuple, Optional
from collections import Counter


# ─────────────────────────────────────────────────────────────────────────────
#  Utility: Simple Tokenizer (ID/EN bilingual)
# ─────────────────────────────────────────────────────────────────────────────
STOPWORDS_ID = {
    "di", "ke", "dari", "yang", "dan", "atau", "dengan", "ini", "itu",
    "adalah", "untuk", "ada", "pada", "akan", "dalam", "juga", "sudah",
    "bisa", "tidak", "saya", "kami", "kamu", "anda", "mereka", "nya",
    "para", "oleh", "sebagai", "karena", "jika", "maka", "sudah",
    "telah", "ya", "si", "pun", "hal", "cara", "agar", "seperti",
    "lebih", "sangat", "sangat", "serta", "namun", "bahwa",
}

STOPWORDS_EN = {
    "the", "is", "in", "and", "to", "a", "of", "for", "on", "with",
    "at", "by", "an", "be", "this", "that", "are", "or", "from",
    "as", "it", "was", "not", "have", "has", "will", "can", "do",
}

STOPWORDS = STOPWORDS_ID | STOPWORDS_EN


def tokenize(text: str) -> List[str]:
    """Tokenize dan filter stopwords."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    tokens = text.split()
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


# ─────────────────────────────────────────────────────────────────────────────
#  TF-IDF Vector Store (in-memory)
# ─────────────────────────────────────────────────────────────────────────────
class TFIDFVectorStore:
    """
    Vector store sederhana menggunakan TF-IDF + cosine similarity.
    Tidak memerlukan dependensi ML eksternal.
    """

    def __init__(self):
        self.documents: List[Dict] = []
        self.vocab: List[str] = []
        self.idf: Dict[str, float] = {}
        self.tfidf_matrix: List[List[float]] = []

    def _compute_tf(self, tokens: List[str]) -> Dict[str, float]:
        counts = Counter(tokens)
        total = len(tokens)
        return {term: cnt / total for term, cnt in counts.items()}

    def _compute_idf(self, all_token_lists: List[List[str]]) -> Dict[str, float]:
        n = len(all_token_lists)
        df: Dict[str, int] = {}
        for tokens in all_token_lists:
            for term in set(tokens):
                df[term] = df.get(term, 0) + 1
        return {term: math.log((n + 1) / (cnt + 1)) + 1 for term, cnt in df.items()}

    def _vectorize(self, tokens: List[str], vocab: List[str], idf: Dict[str, float]) -> List[float]:
        tf = self._compute_tf(tokens)
        return [tf.get(term, 0) * idf.get(term, 0) for term in vocab]

    def _cosine_similarity(self, v1: List[float], v2: List[float]) -> float:
        dot = sum(a * b for a, b in zip(v1, v2))
        norm1 = math.sqrt(sum(a ** 2 for a in v1))
        norm2 = math.sqrt(sum(b ** 2 for b in v2))
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return dot / (norm1 * norm2)

    def build_index(self, documents: List[Dict]):
        """Build TF-IDF index dari daftar dokumen."""
        self.documents = documents
        # Gabungkan semua field teks untuk indexing
        combined_texts = []
        for doc in documents:
            combined = f"{doc.get('title', '')} {doc.get('content', '')} {' '.join(doc.get('tags', []))}"
            combined_texts.append(combined)

        all_token_lists = [tokenize(text) for text in combined_texts]
        self.idf = self._compute_idf(all_token_lists)
        self.vocab = sorted(self.idf.keys())
        self.tfidf_matrix = [
            self._vectorize(tokens, self.vocab, self.idf)
            for tokens in all_token_lists
        ]
        print(f"[VectorStore] Index built: {len(documents)} docs, vocab={len(self.vocab)}")

    def search(self, query: str, top_k: int = 3, min_score: float = 0.01) -> List[Tuple[Dict, float]]:
        """Cari dokumen yang relevan berdasarkan query."""
        query_tokens = tokenize(query)
        query_vec = self._vectorize(query_tokens, self.vocab, self.idf)

        scores = [
            (self.documents[i], self._cosine_similarity(query_vec, doc_vec))
            for i, doc_vec in enumerate(self.tfidf_matrix)
        ]
        scores.sort(key=lambda x: x[1], reverse=True)
        return [(doc, score) for doc, score in scores[:top_k] if score >= min_score]


# ─────────────────────────────────────────────────────────────────────────────
#  Knowledge Base Loader
# ─────────────────────────────────────────────────────────────────────────────
def load_knowledge_base(path: str) -> List[Dict]:
    """Muat knowledge base dari file JSON."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"[KnowledgeBase] Loaded {len(data)} documents from {path}")
    return data


# ─────────────────────────────────────────────────────────────────────────────
#  RAG Core
# ─────────────────────────────────────────────────────────────────────────────
class RAGEngine:
    """
    RAG (Retrieval-Augmented Generation) Engine untuk chatbot pariwisata.
    
    Alur:
    1. Retrieve: cari dokumen relevan dari knowledge base via TF-IDF
    2. Augment: susun context dari dokumen tersebut
    3. Generate: kirim ke LLM dengan context (OpenAI/Gemini/Fallback)
    """

    SYSTEM_PROMPT = """Kamu adalah FanBot, asisten perjalanan wisata Indonesia yang ramah dan berpengetahuan luas.

Tugasmu adalah membantu wisatawan merencanakan perjalanan ke destinasi-destinasi indah di Indonesia.
Kamu memberikan informasi tentang destinasi wisata, akomodasi, paket perjalanan, kuliner lokal,
tips perjalanan, transportasi, dan event budaya.

Panduan menjawab:
- Gunakan bahasa Indonesia yang ramah dan mudah dipahami
- Berikan informasi yang spesifik, berguna, dan akurat berdasarkan konteks yang diberikan
- Jika ada pertanyaan di luar topik pariwisata Indonesia, arahkan kembali dengan sopan
- Sertakan tips praktis yang berguna bagi wisatawan
- Gunakan emoji yang relevan untuk membuat percakapan lebih menarik 🏖️ 🌺 🗺️

Konteks informasi pariwisata Indonesia tersedia untuk membantumu menjawab."""

    def __init__(self, vector_store: TFIDFVectorStore, llm_provider: str = "openai",
                 api_key: Optional[str] = None, model: Optional[str] = None):
        self.vector_store = vector_store
        self.llm_provider = llm_provider.lower()
        self.api_key = api_key
        self.model = model
        self.conversation_history: List[Dict] = []

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict]:
        """Step 1: Retrieve dokumen relevan."""
        results = self.vector_store.search(query, top_k=top_k)
        return [doc for doc, score in results]

    def build_context(self, documents: List[Dict]) -> str:
        """Step 2: Augment - bangun context string dari dokumen."""
        if not documents:
            return "Tidak ada informasi spesifik yang ditemukan dalam knowledge base."
        
        context_parts = []
        for i, doc in enumerate(documents, 1):
            context_parts.append(
                f"[{i}] {doc['title']}\n{doc['content']}"
            )
        return "\n\n".join(context_parts)

    def generate(self, query: str, context: str) -> str:
        """Step 3: Generate jawaban dengan LLM."""
        if self.llm_provider == "openai" and self.api_key:
            return self._generate_openai(query, context)
        elif self.llm_provider == "gemini" and self.api_key:
            return self._generate_gemini(query, context)
        else:
            return self._generate_fallback(query, context)

    def _generate_openai(self, query: str, context: str) -> str:
        """Generate menggunakan OpenAI API."""
        try:
            import urllib.request
            import json

            messages = [{"role": "system", "content": self.SYSTEM_PROMPT}]
            
            # Tambahkan history conversation (max 6 pesan terakhir)
            for msg in self.conversation_history[-6:]:
                messages.append(msg)
            
            # Tambahkan context ke user message
            user_msg = f"Konteks Informasi:\n{context}\n\nPertanyaan: {query}"
            messages.append({"role": "user", "content": user_msg})

            payload = json.dumps({
                "model": self.model or "gpt-3.5-turbo",
                "messages": messages,
                "temperature": 0.7,
                "max_tokens": 800,
            }).encode("utf-8")

            req = urllib.request.Request(
                "https://api.openai.com/v1/chat/completions",
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                result = json.loads(resp.read().decode("utf-8"))
                return result["choices"][0]["message"]["content"]
        except Exception as e:
            return self._generate_fallback(query, context, error=str(e))

    def _generate_gemini(self, query: str, context: str) -> str:
        """Generate menggunakan Google Gemini API."""
        try:
            import urllib.request
            import json

            # Build conversation for Gemini
            contents = []
            
            # Add history
            for msg in self.conversation_history[-6:]:
                role = "user" if msg["role"] == "user" else "model"
                contents.append({"role": role, "parts": [{"text": msg["content"]}]})
            
            # Add current query with context
            user_text = f"{self.SYSTEM_PROMPT}\n\nKonteks Informasi:\n{context}\n\nPertanyaan: {query}"
            contents.append({"role": "user", "parts": [{"text": user_text}]})

            model_name = self.model or "gemini-3.5-flash-lite"
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={self.api_key}"
            
            payload = json.dumps({"contents": contents}).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                result = json.loads(resp.read().decode("utf-8"))
                return result["candidates"][0]["content"]["parts"][0]["text"]
        except Exception as e:
            return self._generate_fallback(query, context, error=str(e))

    def _generate_fallback(self, query: str, context: str, error: str = "") -> str:
        """
        Fallback rule-based responder jika tidak ada API key.
        Menghasilkan respons berdasarkan context yang di-retrieve.
        """
        query_lower = query.lower()
        
        if not context or "Tidak ada informasi" in context:
            return (
                "Maaf, saya belum memiliki informasi spesifik untuk pertanyaan tersebut. "
                "Saya bisa membantu Anda tentang destinasi wisata Indonesia seperti Bali, Yogyakarta, "
                "Raja Ampat, Lombok, dan Labuan Bajo. Apa yang ingin Anda ketahui? 🗺️"
            )
        
        # Ambil judul dokumen yang ditemukan
        doc_titles = []
        for line in context.split("\n"):
            if line.startswith("[") and "]" in line:
                title = line.split("] ", 1)[-1] if "] " in line else line
                doc_titles.append(title)
        
        intro = "Berdasarkan informasi yang saya miliki:\n\n"
        
        # Ambil summary dari context (3 kalimat pertama dari tiap dokumen)
        summary_parts = []
        for section in context.split("\n\n"):
            lines = [l for l in section.strip().split("\n") if l and not l.startswith("[")]
            if lines:
                # Ambil 2 kalimat pertama
                text = " ".join(lines)
                sentences = re.split(r'(?<=[.!?])\s+', text)[:2]
                summary_parts.append(" ".join(sentences))

        answer = intro + "\n\n".join(f"• {p}" for p in summary_parts[:3])
        
        if error:
            answer += f"\n\n_(Catatan: LLM tidak tersedia - {error[:50]}. Menggunakan mode offline.)_"
        
        answer += "\n\nAda pertanyaan lain tentang wisata Indonesia? 🌺"
        return answer

    def chat(self, user_message: str) -> Tuple[str, List[Dict]]:
        """
        Proses satu giliran percakapan.
        Returns: (jawaban_bot, dokumen_referensi)
        """
        # 1. Retrieve
        retrieved_docs = self.retrieve(user_message, top_k=3)
        
        # 2. Augment
        context = self.build_context(retrieved_docs)
        
        # 3. Generate
        answer = self.generate(user_message, context)
        
        # 4. Update conversation history
        self.conversation_history.append({"role": "user", "content": user_message})
        self.conversation_history.append({"role": "assistant", "content": answer})
        
        # Batasi history 20 pesan
        if len(self.conversation_history) > 20:
            self.conversation_history = self.conversation_history[-20:]
        
        return answer, retrieved_docs

    def reset_conversation(self):
        """Reset conversation history."""
        self.conversation_history = []


# ─────────────────────────────────────────────────────────────────────────────
#  Factory: Build RAG Engine dari config
# ─────────────────────────────────────────────────────────────────────────────
def build_rag_engine(
    kb_path: str,
    llm_provider: str = "fallback",
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> RAGEngine:
    """Factory function untuk membuat RAG engine siap pakai."""
    # Load & index knowledge base
    documents = load_knowledge_base(kb_path)
    vector_store = TFIDFVectorStore()
    vector_store.build_index(documents)
    
    # Buat RAG engine
    engine = RAGEngine(
        vector_store=vector_store,
        llm_provider=llm_provider,
        api_key=api_key,
        model=model,
    )
    return engine


if __name__ == "__main__":
    # Quick test
    import os
    base_dir = os.path.dirname(os.path.abspath(__file__))
    kb_path = os.path.join(base_dir, "data", "knowledge_base.json")
    
    engine = build_rag_engine(kb_path)
    
    test_queries = [
        "Apa saja tempat wisata terbaik di Bali?",
        "Berapa harga hotel di Yogyakarta?",
        "Bagaimana cara ke Raja Ampat?",
        "Tips liburan hemat di Indonesia?",
    ]
    
    print("\n" + "="*60)
    print("RAG ENGINE TEST")
    print("="*60)
    for q in test_queries:
        print(f"\n❓ {q}")
        answer, docs = engine.chat(q)
        print(f"🤖 {answer[:200]}...")
        print(f"📚 Referensi: {[d['title'] for d in docs]}")
        print("-"*60)
