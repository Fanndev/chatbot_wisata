# FanChatBot 🗺️ — RAG LLM Chatbot Pariwisata Indonesia

**FanChatBot (FanBot)** adalah aplikasi chatbot berbasis **Retrieval-Augmented Generation (RAG)** dengan tema bisnis pariwisata Indonesia. Aplikasi ini menggabungkan pencarian dokumen lokal (*TF-IDF + Cosine Similarity*) dengan LLM (**Google Gemini** atau **OpenAI**), serta dilengkapi mode **fallback offline** jika tidak menggunakan API key.

## ✨ Fitur Utama

- **RAG Pipeline** ([rag_engine.py](rag_engine.py)):
  - **Retrieve**: Pencarian dokumen relevan dari knowledge base menggunakan TF-IDF dan cosine similarity (mendukung tokenizer ID/EN).
  - **Augment**: Menyusun konteks dari top-$k$ dokumen paling relevan.
  - **Generate**: Menghasilkan jawaban menggunakan Google Gemini, OpenAI, atau mode *fallback* offline.
- **Knowledge Base Pariwisata** ([data/knowledge_base.json](data/knowledge_base.json)): Berisi 19 dokumen mencakup destinasi populer (Bali, Yogyakarta, Raja Ampat, Lombok, Labuan Bajo), akomodasi, paket wisata, kuliner, event budaya, transportasi, dan tips perjalanan.
- **Backend FastAPI** ([main.py](main.py)): Mendukung multi-sesi percakapan in-memory dan REST API untuk chat, pencarian knowledge base, dan reset sesi.
- **Antarmuka Web Interaktif** ([static/index.html](static/index.html)): UI chat responsif lengkap dengan *quick-reply chips*, indikator mode/KB, serta tag dokumen referensi pada setiap jawaban.

## 📁 Struktur Proyek

```text
FanChatBot/
├── data/
│   └── knowledge_base.json   # Knowledge base pariwisata Indonesia
├── static/
│   └── index.html            # Frontend chat UI
├── main.py                   # Backend FastAPI & routing API
├── rag_engine.py             # TF-IDF Vector Store & RAG Engine
├── requirements.txt          # Dependensi Python
├── .env.example              # Template konfigurasi environment
├── .gitignore                # File yang diabaikan Git (termasuk .env)
└── run.bat                   # Skrip cepat menjalankan server di Windows
```

## 🚀 Cara Menjalankan

### 1. Clone & Masuk ke Direktori
```bash
git clone <url-repositori-anda>
cd FanChatBot
```

### 2. Install Dependensi
```bash
pip install -r requirements.txt
```

### 3. Konfigurasi Environment (`.env`)
Salin `.env.example` menjadi `.env`:
```bash
cp .env.example .env
```
Edit `.env` sesuai provider yang diinginkan:
- **Google Gemini**:
  ```env
  LLM_PROVIDER=gemini
  LLM_API_KEY=your_gemini_api_key
  LLM_MODEL=gemini-3.5-flash-lite
  ```
- **OpenAI**:
  ```env
  LLM_PROVIDER=openai
  LLM_API_KEY=your_openai_api_key
  LLM_MODEL=gpt-3.5-turbo
  ```
- **Offline (Tanpa API Key)**:
  ```env
  LLM_PROVIDER=fallback
  ```

### 4. Jalankan Server
```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```
Atau di Windows cukup jalankan `run.bat`.

Buka browser dan akses: **http://localhost:8000**

## 🔌 Endpoint API

| Method | Endpoint | Deskripsi |
| :--- | :--- | :--- |
| `GET` | `/` | Antarmuka web chat |
| `GET` | `/health` | Cek status server, provider LLM, jumlah dokumen KB, dan ukuran vocab |
| `POST` | `/api/chat` | Mengirim pesan chat dan menerima jawaban beserta referensi dokumen |
| `POST` | `/api/reset` | Mereset riwayat percakapan berdasarkan `session_id` |
| `POST` | `/api/search` | Mencari dokumen relevan di knowledge base beserta skor similarity |
| `GET` | `/api/knowledge` | Menampilkan daftar seluruh dokumen di knowledge base |
