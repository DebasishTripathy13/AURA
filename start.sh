#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

RED='\033[0;31m'; GREEN='\033[0;32m'; CYAN='\033[0;36m'; NC='\033[0m'

echo -e "${CYAN}✦  Starting Aura Desktop Companion...${NC}"

# ── Checks ────────────────────────────────────────────────────────────────────
if [ ! -f .env ]; then
  echo -e "${RED}Error: .env file not found. Copy .env.example → .env and set GEMINI_API_KEY${NC}"
  exit 1
fi

source .env 2>/dev/null || true
if [ -z "${GEMINI_API_KEY:-}" ]; then
  echo -e "${RED}Error: GEMINI_API_KEY not set in .env${NC}"
  exit 1
fi

# ── Backend ───────────────────────────────────────────────────────────────────
echo -e "${GREEN}▸ Starting Python backend...${NC}"

if [ ! -d backend/venv ]; then
  echo "  Creating virtualenv..."
  python3 -m venv backend/venv
fi

source backend/venv/bin/activate
pip install -q -r backend/requirements.txt

cd backend
uvicorn main:app --host 127.0.0.1 --port 8765 &
BACKEND_PID=$!
cd ..

# Wait for backend
for i in $(seq 1 30); do
  if curl -s http://127.0.0.1:8765/health > /dev/null 2>&1; then
    echo -e "${GREEN}  Backend ready!${NC}"
    break
  fi
  sleep 0.5
done

# ── Frontend ──────────────────────────────────────────────────────────────────
echo -e "${GREEN}▸ Starting Electron frontend...${NC}"

cd frontend
if [ ! -d node_modules ]; then
  echo "  Installing npm dependencies..."
  npm install
fi

npx electron . &
FRONTEND_PID=$!
cd ..

echo -e "${CYAN}✦  Aura is running!  (Backend PID: $BACKEND_PID, Frontend PID: $FRONTEND_PID)${NC}"
echo -e "${CYAN}   Press Ctrl+C to stop.${NC}"

# ── Cleanup on exit ──────────────────────────────────────────────────────────
cleanup() {
  echo -e "\n${CYAN}Shutting down Aura...${NC}"
  kill $FRONTEND_PID 2>/dev/null || true
  kill $BACKEND_PID 2>/dev/null || true
  wait
}
trap cleanup EXIT INT TERM

wait
