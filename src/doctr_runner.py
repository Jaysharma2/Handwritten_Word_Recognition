"""Thin, fail-loud wrapper around the docTR fork's ``train_pytorch.py --test-only`` evaluation path.

The fork itself is not in this repository (see ``docs/DOCTR_FORK.md``). Its observable contract, inferred from the
original ``src/test.py`` / ``src/get_results.py`` and the committed ``results/*.csv`` files, is:

* ``--val_path <dir>`` must contain ``images/`` and ``labels.json`` (``{"<file name>": "<label>"}``);
* after the run it writes ``results/<vocab>_results.csv`` relative to its working directory, one row per image,
  with columns ``pred,actual`` (committed CSVs) and - ideally - a file-name column (see :data:`FILENAME_COLUMNS`).
"""

from __future__ import annotations

import csv
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import config

FILENAME_COLUMNS = ("file", "filename", "file_name", "image", "img_name", "name")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


class PipelineError(RuntimeError):
    """Raised with a human-readable message when an input, the docTR run or its output is not usable."""


def build_command(
    *,
    data_dir: Path,
    language: str,
    model: Path,
    doctr_script: Path = config.DOCTR_TRAIN_SCRIPT,
    train_path: Path | None = None,
    device: str = config.DEVICE,
    python: str = sys.executable,
) -> list[str]:
    """Command line used by the original scripts (``--test-only``, batch size 1, one epoch)."""
    cmd = [
        python,
        str(doctr_script),
        config.ARCH,
        "--train_path",
        str(train_path or config.train_path(language)),  # was always config.LANGUAGE (Tamil) in the original
        "--val_path",
        str(data_dir),
        "--epochs",
        "1",
        "-b",
        "1",
        "--test-only",
        "--vocab",
        language,
        "--resume",
        str(model),
    ]
    if device != "":
        cmd += ["--device", str(device)]
    return cmd


def check_inputs(*, data_dir: Path, model: Path, doctr_script: Path) -> None:
    problems = []
    if not (data_dir / "images").is_dir():
        problems.append(f"image folder not found: {data_dir / 'images'} (expected <data>/images/*.jpg)")
    if not model.is_file():
        problems.append(f"model checkpoint not found: {model}")
    if not doctr_script.is_file():
        problems.append(
            f"docTR training script not found: {doctr_script}. The modified docTR fork is not part of this "
            "repository; clone it to ./doctr or set HWR_DOCTR_SCRIPT / --doctr-script (see docs/DOCTR_FORK.md)."
        )
    if problems:
        raise PipelineError("\n".join(problems))


def run_doctr(cmd: Sequence[str], *, results_csv: Path, cwd: Path) -> None:
    """Run docTR and make sure it produced a *fresh* results CSV (a stale file from an earlier run is an error)."""
    previous_mtime = results_csv.stat().st_mtime_ns if results_csv.exists() else None
    print("Running:", " ".join(cmd), flush=True)
    try:
        subprocess.run(list(cmd), cwd=cwd, check=True)
    except FileNotFoundError as exc:
        raise PipelineError(f"could not start {cmd[0]!r}: {exc}") from exc
    except subprocess.CalledProcessError as exc:
        raise PipelineError(f"docTR exited with status {exc.returncode}; no predictions were read") from exc
    if not results_csv.is_file():
        raise PipelineError(f"docTR finished but did not write {results_csv} (check --results-csv / the fork)")
    if previous_mtime is not None and results_csv.stat().st_mtime_ns == previous_mtime:
        raise PipelineError(f"{results_csv} was not rewritten by this run; refusing to use stale predictions")


def list_images(img_dir: Path) -> list[str]:
    """Image file names in ``img_dir`` in a deterministic (sorted) order; other files are ignored."""
    return sorted(p.name for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def read_predictions(results_csv: Path, files: Sequence[str]) -> dict[str, str]:
    """Map every image file name to its prediction.

    * If the CSV has a file-name column (any of :data:`FILENAME_COLUMNS`), rows are joined **by name** and the set
      of names must equal ``files``.
    * Otherwise (format of the committed CSVs: ``pred,actual`` only) rows are matched to ``files`` - the order in
      which ``labels.json`` was written - after checking that the row count matches. This relies on the fork
      iterating ``labels.json`` sequentially (no shuffling); a filename column removes that assumption.

    Empty cells become ``""`` (never NaN).
    """
    if not results_csv.is_file():
        raise PipelineError(f"results CSV not found: {results_csv}")
    with open(results_csv, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        rows = list(reader)
    if "pred" not in columns:
        raise PipelineError(f"{results_csv} has no 'pred' column (columns: {columns})")
    name_col = next((c for c in FILENAME_COLUMNS if c in columns), None)

    if name_col is not None:
        predictions: dict[str, str] = {}
        for row in rows:
            name = Path(row[name_col] or "").name
            if name in predictions:
                raise PipelineError(f"{results_csv}: duplicate file name {name!r}")
            predictions[name] = row["pred"] or ""
        missing = sorted(set(files) - set(predictions))
        extra = sorted(set(predictions) - set(files))
        if missing or extra:
            raise PipelineError(
                f"{results_csv} does not match the image folder: missing {missing[:5]} ({len(missing)}), "
                f"unexpected {extra[:5]} ({len(extra)})"
            )
        return {f: predictions[f] for f in files}

    if len(rows) != len(files):
        raise PipelineError(
            f"{results_csv} has {len(rows)} rows but {len(files)} images were submitted; cannot map predictions "
            "to files safely (add a file-name column to the fork's CSV output, see docs/DOCTR_FORK.md)"
        )
    print(
        f"WARNING: {results_csv.name} has no file-name column; mapping {len(rows)} rows to images by the order of "
        "labels.json (requires the fork to iterate the dataset sequentially).",
        file=sys.stderr,
    )
    return {f: (row["pred"] or "") for f, row in zip(files, rows, strict=True)}
