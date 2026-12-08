@echo off
echo ============================================
echo   FanChatBot - Pariwisata Indonesia RAG Bot
echo ============================================

:: Install dependencies
pip install -r requirements.txt

:: Copy .env if not exists
if not exist .env (
    copy .env.example .env
    echo [INFO] .env dibuat dari .env.example - Edit untuk tambahkan API key
)

:: Run server
echo.
echo [INFO] Starting FanChatBot di http://localhost:8000
echo [INFO] Tekan Ctrl+C untuk berhenti
echo.
uvicorn main:app --reload --host 0.0.0.0 --port 8000
