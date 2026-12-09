#!/usr/bin/env bash
# One-shot environment + data setup for every team member.
# Usage (from the repository root): bash scripts/setup.sh
set -euo pipefail

COMPETITION="hackathon-ia-pucp-2026"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# 1. Python environment (Python 3.12 matches Kaggle/Colab runtimes).
if command -v uv >/dev/null 2>&1; then
  [ -d .venv ] || uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python -r requirements.txt
else
  [ -d .venv ] || python3 -m venv .venv
  .venv/bin/pip install -r requirements.txt
fi

# 2. Kaggle credentials: each member uses their OWN token, never commit it.
if [ -z "${KAGGLE_API_TOKEN:-}" ] && [ -z "${KAGGLE_KEY:-}" ] \
   && [ ! -f "$HOME/.kaggle/kaggle.json" ] && [ ! -f "$HOME/.kaggle/access_token" ]; then
  cat >&2 <<'EOF'
Missing Kaggle credentials.
  1. Join the competition and accept its rules on kaggle.com (Rules tab).
  2. Go to https://www.kaggle.com/settings -> API -> "Create New Token".
  3. Either save the downloaded kaggle.json to ~/.kaggle/kaggle.json (chmod 600),
     or export KAGGLE_API_TOKEN=<token> in your shell.
Then run this script again.
EOF
  exit 1
fi
[ -f "$HOME/.kaggle/kaggle.json" ] && chmod 600 "$HOME/.kaggle/kaggle.json"

# 3. Download and unpack the official data into data/.
if [ -f data/train.npz ] && [ -f data/test.npz ] && [ -f data/static.npz ]; then
  echo "Data already present in data/, skipping download."
else
  .venv/bin/kaggle competitions download -c "$COMPETITION" -p data/
  .venv/bin/python -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall('data')" "data/$COMPETITION.zip"
  rm -f "data/$COMPETITION.zip"
fi

ls -lh data/
echo "Setup complete. Activate with: source .venv/bin/activate"
