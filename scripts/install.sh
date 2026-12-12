#!/usr/bin/env bash
set -euo pipefail

BLUE='\033[1;34m'
GREEN='\033[1;32m'
YELLOW='\033[1;33m'
RED='\033[1;31m'
NC='\033[0m'

echo -e "${BLUE}==> Installing GeoFinder (macOS / Linux)...${NC}"

if ! command -v python3 >/dev/null 2>&1; then
  echo -e "${RED}Error: python3 (3.10+) is required.${NC}" >&2
  exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-.venv}"

echo -e "${BLUE}==> Creating virtual environment at ${VENV_DIR}...${NC}"
"${PYTHON_BIN}" -m venv "${VENV_DIR}"

# shellcheck disable=SC1090
source "${VENV_DIR}/bin/activate"

echo -e "${BLUE}==> Installing GeoFinder + OpenCV + Gemini & Cloud Vision SDKs...${NC}"
pip install --upgrade pip
pip install -e ".[all]"

if [ ! -f ".env" ] && [ -f ".env.example" ]; then
  cp .env.example .env
  echo -e "${YELLOW}==> Created .env from .env.example (add your GEMINI_API_KEY / GOOGLE_CLOUD_VISION_API_KEY).${NC}"
fi

echo -e "${GREEN}==> Installation complete! Running preflight diagnostics...${NC}"
geofinder doctor --skip-camera-probe --no-banner || true

echo ""
echo -e "${GREEN}Next steps:${NC}"
echo "  1. Activate venv:  source ${VENV_DIR}/bin/activate"
echo "  2. Try live demo:  geofinder demo"
echo "  3. Add keys in .env and run:  geofinder --5h"
