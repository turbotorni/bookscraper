#!/usr/bin/env bash
# One-time setup: Python 3.12 venv with the pinned packages, spaCy model, course data.
set -euo pipefail
cd "$(dirname "$0")"
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }

uv python install 3.12
[ -x .venv/bin/python ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m spacy download en_core_web_sm
.venv/bin/python -m ipykernel install --user --name p4svm --display-name "P4 SVM (.venv)"
# JupyterLab: no "news" pop-up during presentations
mkdir -p .venv/share/jupyter/lab/settings
echo '{"@jupyterlab/apputils-extension:notification": {"fetchNews": "false", "checkForUpdates": false}}' \
  > .venv/share/jupyter/lab/settings/overrides.json

# course exercise data (only needed for the course notebooks)
DATA=../../01_course/data
if [ -d "$DATA" ] && [ ! -d "$DATA/extracted" ]; then
  mkdir -p "$DATA/extracted"
  for z in "$DATA"/*.zip; do unzip -q -o "$z" -d "$DATA/extracted/$(basename "$z" .zip)"; done
fi
echo "Setup done. Next: ./start.sh"
