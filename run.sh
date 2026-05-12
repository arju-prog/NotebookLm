#!/usr/bin/env bash
#
# run.sh — start the NotebookLM RAG app.
#
# Checks prerequisites (env file, required keys, dependencies), then launches
# Next.js. By default runs the dev server; pass `prod` to build + start instead.
#
#   ./run.sh         # dev server (hot reload) on http://localhost:3000
#   ./run.sh prod    # production build, then `next start`
#
set -euo pipefail

cd "$(dirname "$0")"

MODE="${1:-dev}"

# ─── 1. Environment file ─────────────────────────────────────────────────────
if [[ ! -f .env.local ]]; then
  if [[ -f .env.example ]]; then
    echo "✗ .env.local not found. Copy the template and fill in your keys:"
    echo "    cp .env.example .env.local"
  else
    echo "✗ .env.local not found."
  fi
  exit 1
fi

# ─── 2. Required keys present (and not left as placeholders) ─────────────────
# shellcheck disable=SC1091
set -a; source .env.local; set +a

missing=()
for var in GROQ_API_KEY GOOGLE_API_KEY QDRANT_URL QDRANT_API_KEY; do
  val="${!var:-}"
  if [[ -z "$val" || "$val" == your-* ]]; then
    missing+=("$var")
  fi
done

if (( ${#missing[@]} > 0 )); then
  echo "✗ These keys are missing or still placeholders in .env.local:"
  printf '    - %s\n' "${missing[@]}"
  echo "  Groq:   https://console.groq.com/keys"
  echo "  Google: https://aistudio.google.com/apikey  (embeddings only)"
  echo "  Qdrant: https://cloud.qdrant.io"
  exit 1
fi

# ─── 3. Dependencies installed ───────────────────────────────────────────────
if [[ ! -d node_modules ]]; then
  echo "→ Installing dependencies (node_modules not found)…"
  npm install
fi

# ─── 4. Launch ───────────────────────────────────────────────────────────────
echo "✓ Prerequisites OK. Starting in '$MODE' mode → http://localhost:3000"
case "$MODE" in
  dev)
    exec npm run dev
    ;;
  prod)
    npm run build
    exec npm start
    ;;
  *)
    echo "✗ Unknown mode '$MODE'. Use: ./run.sh [dev|prod]"
    exit 1
    ;;
esac
