"""Inspect the classifier layer of a docTR CRNN checkpoint **without unpickling it** (no torch needed).

A PyTorch ``.pt`` file is a zip archive: ``<name>/data.pkl`` describes the state dict and ``<name>/data/<id>``
holds the raw little-endian tensor storages. The pickle is only *disassembled* with :mod:`pickletools` (never
executed) to find which storage holds ``linear.weight`` / ``linear.bias``; those bytes are then read with NumPy.

Used to investigate why the checkpoints have 216 / 145 / 174 output classes while ``dataset/*/vocab.txt`` has
107 / 71 / 86 characters (see docs/DOCTR_FORK.md): rows of the output layer that never received a CTC target keep
a small weight norm, so they separate cleanly from the trained rows.

    python src/inspect_checkpoint.py models/*.pt
"""

from __future__ import annotations

import io
import pickletools
import re
import sys
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _storage_ids(zf: zipfile.ZipFile) -> tuple[str, dict[str, str]]:
    pkl = next(n for n in zf.namelist() if n.endswith("data.pkl"))
    out = io.StringIO()
    pickletools.dis(zf.read(pkl), out=out)
    strings = re.findall(r"UNICODE\s+'([^']*)'", out.getvalue())
    ids = {}
    for i, s in enumerate(strings):
        if "." in s and not s.isdigit() and s not in ids:
            # the persistent id that follows a key is ('storage', <type>, '<storage id>', '<device>', numel)
            j = next((k for k in range(i + 1, len(strings)) if strings[k].isdigit()), None)
            if j is not None:
                ids[s] = strings[j]
    return pkl.rsplit("/", 1)[0], ids


def read_float_tensor(path: str | Path, key: str) -> np.ndarray:
    """Flat float32 values of tensor ``key`` (e.g. ``"linear.bias"``) read from the raw storage."""
    with zipfile.ZipFile(path) as zf:
        prefix, ids = _storage_ids(zf)
        if key not in ids:
            raise KeyError(f"{key} not found in {path}")
        return np.frombuffer(zf.read(f"{prefix}/data/{ids[key]}"), dtype="<f4").copy()


@dataclass
class ClassifierReport:
    path: str
    n_classes: int
    trained_like: list[int]  # rows (excluding the last = CTC blank) with a large weight norm
    untrained_like: list[int]  # rows whose norm stayed small: never a CTC target
    gap: tuple[float, float]  # largest gap in sorted row norms: (max of small rows, min of large rows)

    @property
    def untrained_are_odd(self) -> bool:
        return self.untrained_like == list(range(1, self.n_classes - 1, 2))


def classifier_report(path: str | Path) -> ClassifierReport:
    bias = read_float_tensor(path, "linear.bias")
    n_classes = bias.size
    weight = read_float_tensor(path, "linear.weight").reshape(n_classes, -1)
    norms = np.linalg.norm(weight[:-1], axis=1)  # the last class is docTR's CTC blank
    ordered = np.sort(norms)
    k = int(np.argmax(np.diff(ordered)))
    threshold = (ordered[k] + ordered[k + 1]) / 2
    return ClassifierReport(
        path=str(path),
        n_classes=n_classes,
        trained_like=np.flatnonzero(norms >= threshold).tolist(),
        untrained_like=np.flatnonzero(norms < threshold).tolist(),
        gap=(float(ordered[k]), float(ordered[k + 1])),
    )


def main(argv: Sequence[str] | None = None) -> int:
    paths = list(argv if argv is not None else sys.argv[1:])
    if not paths:
        print("usage: python src/inspect_checkpoint.py models/*.pt", file=sys.stderr)
        return 2
    print("| checkpoint | classes C | trained-like rows | untrained-like rows | norm gap | untrained rows = all odd |")
    print("|---|---|---|---|---|---|")
    for path in paths:
        r = classifier_report(path)
        print(
            f"| {Path(path).name} | {r.n_classes} | {len(r.trained_like)} | {len(r.untrained_like)} "
            f"| {r.gap[0]:.2f} -> {r.gap[1]:.2f} | {r.untrained_are_odd} (first: {r.untrained_like[:4]}) |"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
