
# QTick MCP Service (Full, Consolidated)

## Windows 10 Quickstart
```bat
cd C:\projects\qtick_mcp_full
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open Swagger at http://127.0.0.1:8000/docs and try:
- POST /tools/appointment/book
- POST /tools/appointment/list
- POST /tools/invoice/create
- POST /tools/leads/create
- POST /tools/campaign/sendWhatsApp
- POST /tools/analytics/report

## Test locally with Ollama (Llama3)
New terminal:
```bat
cd C:\projects\qtick_mcp_full
venv\Scripts\activate
set OLLAMA_URL=http://localhost:11434
set OLLAMA_MODEL=llama3
python test_agent_gemini.py
```

## Start script (macOS / Linux)

Use the included script to pull/start Ollama (optional), wait for it, activate the venv, and run the FastAPI app:

```bash
./scripts/start_with_ollama.sh
```

Optional environment variables:
- OLLAMA_URL - Ollama base URL (default: http://localhost:11434)
- OLLAMA_MODEL - model name to pull/use (default: llama3)
- OLLAMA_PULL=true - run `ollama pull $OLLAMA_MODEL` before starting
- OLLAMA_AUTO_START=true/false - auto-start `ollama serve` if not reachable
- VENV_PATH - path to venv to activate (default: ./jsr_env)


If imports act weird after overwriting files, clear caches:
```bat
rmdir /S /Q app\__pycache__
rmdir /S /Q app\tools\__pycache__
rmdir /S /Q app\schemas\__pycache__
rmdir /S /Q langchain_tools\__pycache__
```
