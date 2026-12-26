#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ ! -f "data/flowevo/flowevo.db" ]]; then
  echo "[FlowEvo] Seeding demo database..."
  conda run -n agent312 python scripts/seed_demo_data.py
fi

echo "[FlowEvo] Launching Streamlit console..."
exec conda run --no-capture-output -n agent312 streamlit run src/flowevo_dashboard.py
