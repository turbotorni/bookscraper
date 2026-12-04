#!/usr/bin/env bash
# Open the P4 notebook in JupyterLab (in the browser).
#   ./notebook.sh
# Then: Run -> Run All Cells. Ctrl+C in this terminal to stop Jupyter.
set -euo pipefail
cd "$(dirname "$0")"
[ -x .venv/bin/jupyter ] || { echo "Jupyter not installed. Run ./setup.sh first." >&2; exit 1; }
exec .venv/bin/jupyter lab --port 8888 notebooks/P4_svm.ipynb
