"""Build the Google Drive / Colab version of the P4 notebook.

    python scripts/make_drive_bundle.py [out_dir]

Writes two files to upload to the same Drive folder:
    P4_svm_colab.ipynb   the executed notebook; opens in Colab with every output visible
    P4_svm_files.zip     code, cached results and the contract files it needs to run again
The notebook is executed against the unpacked zip, so a missing file shows up here and not in Colab.
"""
from __future__ import annotations

import copy
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_notebook import CELLS, code, md  # noqa: E402

ZIP = "P4_svm_files.zip"
TEXT = {".json", ".log", ".md", ".csv", ".txt"}

SETUP_MD = f"""## 0. Setup
**Just reading?** Every output below is saved, so nothing has to be run.

**Running it again in Colab:** put `{ZIP}` in your Drive. If it is in a folder somebody shared with you, first use
*Organise → Add shortcut* so that it appears under *My Drive*. Set `ZIP_PATH` if the zip is not found, then
*Runtime → Run all* (about a minute; the cached results are loaded, not recomputed)."""

SETUP = f"""import os, sys, zipfile
from pathlib import Path

ZIP_PATH = ""            # e.g. "/content/drive/MyDrive/02807/{ZIP}"; empty = search
if "google.colab" in sys.modules:
    WORK = Path("/content/p4")
    if not WORK.exists():
        found = [Path(ZIP_PATH)] if ZIP_PATH else [Path("/content/{ZIP}")]
        if not found[0].exists():
            from google.colab import drive
            drive.mount("/content/drive")
            if not ZIP_PATH:
                found = [Path(d) / "{ZIP}" for d, _, files in os.walk("/content/drive/MyDrive", followlinks=True) if "{ZIP}" in files]
        if not found or not found[0].exists():
            raise FileNotFoundError("{ZIP} not found: add a shortcut to My Drive, or set ZIP_PATH above")
        zipfile.ZipFile(found[0]).extractall(WORK)
else:                    # on a computer: the zip lies next to this notebook
    WORK = Path("p4_unpacked")
    if not WORK.exists():
        zipfile.ZipFile(ZIP_PATH or "{ZIP}").extractall(WORK)
os.environ["P4_FULL_DIR"] = str((WORK / "03_data/full").resolve())
os.environ["P4_RESULTS_DIR"] = str((WORK / "05_work/p4_svm/results").resolve())
P4_DIR = (WORK / "05_work/p4_svm").resolve()
print("ready")"""


def build_cells():
    cells = copy.deepcopy(CELLS)
    intro = cells[0]["source"].split("\n")
    cells[0]["source"] = "\n".join(
        l for l in intro if 'MODE = "sample"' not in l).replace(
        "All of P4's code lives in the `p4svm` package; this notebook calls it and shows the results.",
        f"P4's code is the `p4svm` package inside `{ZIP}`; this notebook calls it and shows the results.")
    old = 'P4_DIR = Path.cwd() if (Path.cwd() / "p4svm").exists() else Path.cwd().parent\n'
    src = cells[1]["source"]
    if old not in src or '| "full_downloads" | "sample"' not in src:
        raise SystemExit("make_notebook.py changed: update build_cells()")
    cells[1]["source"] = src.replace(old, "").replace(' | "sample"', "")
    return [cells[0], md(SETUP_MD), code(SETUP)] + cells[1:]


def write_zip(path: Path):
    """Project paths on this computer are cut out of the text files."""
    skip = {"__pycache__", ".DS_Store", ".ipynb_checkpoints"}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for base in (ROOT / "p4svm", ROOT / "results" / "full", ROOT / "results" / "full_downloads", PROJECT / "03_data" / "full"):
            for f in sorted(base.rglob("*")):
                if not f.is_file() or skip & set(f.parts):
                    continue
                name = str(f.relative_to(PROJECT))
                if f.suffix in TEXT and str(PROJECT).encode() in (raw := f.read_bytes()):
                    z.writestr(name, raw.replace(str(PROJECT).encode(), PROJECT.name.encode()))
                else:
                    z.write(f, name)


def main():
    from nbclient import NotebookClient
    out = Path(sys.argv[1] if len(sys.argv) > 1 else PROJECT / "06_drive")
    out.mkdir(parents=True, exist_ok=True)
    write_zip(out / ZIP)
    nb = nbf.v4.new_notebook()
    nb.cells = build_cells()
    for i, c in enumerate(nb.cells):
        c["id"] = f"p4-{i:02d}"
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    with tempfile.TemporaryDirectory() as t:
        shutil.copy(out / ZIP, t)
        NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": t}}).execute()
    nbf.write(nb, out / "P4_svm_colab.ipynb")
    for f in sorted(out.iterdir()):
        print(f"{f.name}: {f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
