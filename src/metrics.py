"""Character / word error rates for Indic handwriting recognition, with an explicit unit.

Why this module exists
----------------------
The original evaluation (``notebooks/04_Evaluation_Results.ipynb``) used ``fastwer.score(..., char_level=True)``.
That C++ extension measures edit distance over the **UTF-8 bytes** of each string. Every Devanagari, Tamil and
Telugu code point is 3 UTF-8 bytes, and a substitution between two letters of the same block usually changes only
the last byte, so byte-level CER strongly under-counts substitutions. The Telugu value printed in that notebook
(CER 9.4353) is reproduced exactly by :func:`legacy_fastwer_cer` on ``results/telugu_val_results.csv``.

Units supported here
--------------------
``codepoint``  Unicode code points (what ``len(str)`` counts). Default and recommended for reporting.
``grapheme``   Extended grapheme clusters (``regex`` ``\\X``). Closer to "one visual akshara" but the segmentation of
               Indic conjuncts depends on the Unicode version bundled with ``regex``; always report the unit.
``byte``       UTF-8 bytes. LEGACY ONLY: what ``fastwer`` reported. Kept so old numbers can be reproduced and labelled.

All rates are corpus-level percentages: ``100 * sum(edit distances) / sum(reference lengths)``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

UNITS = ("codepoint", "grapheme", "byte")
NORMALIZATIONS = ("none", "NFC", "NFD", "NFKC", "NFKD")


def edit_distance(a: Sequence, b: Sequence) -> int:
    """Levenshtein distance with unit costs between two sequences (strings, bytes or lists)."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, item_a in enumerate(a, 1):
        current = [i]
        for j, item_b in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (item_a != item_b)))
        previous = current
    return previous[-1]


def clean_text(value: object) -> str:
    """Return ``value`` as a string, mapping ``None`` and float NaN (empty pandas cells) to ``""``."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value)


def normalize_text(text: str, normalization: str | None = None) -> str:
    """Apply a Unicode normalisation form (``None``/``"none"`` leaves the text untouched)."""
    if normalization in (None, "none"):
        return text
    if normalization not in NORMALIZATIONS:
        raise ValueError(f"unknown normalization {normalization!r}; expected one of {NORMALIZATIONS}")
    return unicodedata.normalize(normalization, text)


def graphemes(text: str) -> list[str]:
    """Split ``text`` into extended grapheme clusters (requires the third-party ``regex`` package)."""
    try:
        import regex
    except ImportError as exc:  # pragma: no cover - exercised only without the optional dependency
        raise ImportError("grapheme-level metrics need the 'regex' package: pip install regex") from exc
    return regex.findall(r"\X", text)


def tokenize(text: str, unit: str = "codepoint") -> Sequence:
    """Split ``text`` into the units over which the character edit distance is computed."""
    if unit == "codepoint":
        return text
    if unit == "byte":
        return text.encode("utf-8")
    if unit == "grapheme":
        return graphemes(text)
    raise ValueError(f"unknown unit {unit!r}; expected one of {UNITS}")


def _pairs(preds: Iterable[object], refs: Iterable[object], normalization: str | None) -> list[tuple[str, str]]:
    preds, refs = list(preds), list(refs)
    if len(preds) != len(refs):
        raise ValueError(f"got {len(preds)} predictions but {len(refs)} references")
    return [
        (normalize_text(clean_text(p), normalization), normalize_text(clean_text(r), normalization))
        for p, r in zip(preds, refs, strict=True)
    ]


def char_edits(
    preds: Iterable[object], refs: Iterable[object], unit: str = "codepoint", normalization: str | None = None
) -> tuple[int, int]:
    """Return ``(total edit distance, total reference length)`` in the given unit."""
    edits = length = 0
    for pred, ref in _pairs(preds, refs, normalization):
        ref_units = tokenize(ref, unit)
        edits += edit_distance(tokenize(pred, unit), ref_units)
        length += len(ref_units)
    return edits, length


def _rate(edits: int, length: int) -> float:
    if length == 0:
        if edits == 0:
            return 0.0
        raise ValueError("all references are empty: the error rate is undefined")
    return 100.0 * edits / length


def cer(
    preds: Iterable[object], refs: Iterable[object], unit: str = "codepoint", normalization: str | None = None
) -> float:
    """Corpus-level character error rate in percent (can exceed 100 when there are many insertions)."""
    return _rate(*char_edits(preds, refs, unit, normalization))


def wer(preds: Iterable[object], refs: Iterable[object], normalization: str | None = None) -> float:
    """Corpus-level word error rate in percent over whitespace-separated words."""
    edits = length = 0
    for pred, ref in _pairs(preds, refs, normalization):
        ref_words = ref.split()
        edits += edit_distance(pred.split(), ref_words)
        length += len(ref_words)
    return _rate(edits, length)


def exact_match(preds: Iterable[object], refs: Iterable[object], normalization: str | None = None) -> float:
    """Percentage of samples whose prediction equals the reference exactly (= WRR for one-word samples)."""
    pairs = _pairs(preds, refs, normalization)
    if not pairs:
        raise ValueError("no samples")
    return 100.0 * sum(p == r for p, r in pairs) / len(pairs)


def legacy_fastwer_cer(preds: Iterable[object], refs: Iterable[object]) -> float:
    """LEGACY: CER over UTF-8 bytes, i.e. what ``fastwer.score(preds, refs, char_level=True)`` reported.

    Pure-Python re-implementation (``fastwer`` needs a C++ compiler to install). Verified only against the saved
    notebook output for Telugu (CER 9.4353); do not use for new results.
    """
    return cer(preds, refs, unit="byte")


@dataclass(frozen=True)
class Report:
    """Metrics for one set of predictions. All rates are percentages."""

    name: str
    normalization: str
    n_samples: int
    empty_predictions: int
    exact_match_wrr: float
    wer: float
    cer_codepoint: float
    crr_codepoint: float
    cer_grapheme: float | None
    crr_grapheme: float | None
    legacy_cer_utf8_bytes: float
    legacy_crr_utf8_bytes: float


def evaluate(
    preds: Iterable[object],
    refs: Iterable[object],
    name: str = "",
    normalization: str | None = None,
    with_graphemes: bool = True,
) -> Report:
    """Compute every metric used in this repository for one prediction/reference list."""
    preds = [clean_text(p) for p in preds]
    refs = [clean_text(r) for r in refs]
    cp = cer(preds, refs, "codepoint", normalization)
    gr = cer(preds, refs, "grapheme", normalization) if with_graphemes else None
    legacy = legacy_fastwer_cer(preds, refs)  # never normalised: reproduces the historical number
    return Report(
        name=name,
        normalization=normalization or "none",
        n_samples=len(preds),
        empty_predictions=sum(not p for p in preds),
        exact_match_wrr=exact_match(preds, refs, normalization),
        wer=wer(preds, refs, normalization),
        cer_codepoint=cp,
        crr_codepoint=100.0 - cp,
        cer_grapheme=gr,
        crr_grapheme=None if gr is None else 100.0 - gr,
        legacy_cer_utf8_bytes=legacy,
        legacy_crr_utf8_bytes=100.0 - legacy,
    )


def read_results_csv(path: str | Path, pred_col: str = "pred", ref_col: str = "actual") -> tuple[list[str], list[str]]:
    """Read a ``pred,actual`` CSV written by the docTR fork. Empty cells become ``""`` (never NaN)."""
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = {pred_col, ref_col} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing column(s) {sorted(missing)}; found {reader.fieldnames}")
        rows = list(reader)
    return [row[pred_col] or "" for row in rows], [row[ref_col] or "" for row in rows]


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def format_markdown(reports: Sequence[Report]) -> str:
    header = (
        "| Results file | Norm. | n | Exact-match WRR % | CRR % (code points) | CER % (code points) "
        "| CRR % (graphemes) | Legacy CRR % (UTF-8 bytes, fastwer) | Legacy CER % (UTF-8 bytes) |"
    )
    lines = [header, "|" + "---|" * 9]
    for r in reports:
        lines.append(
            f"| {r.name} | {r.normalization} | {r.n_samples} | {r.exact_match_wrr:.2f} | {r.crr_codepoint:.2f} "
            f"| {r.cer_codepoint:.2f} | {_fmt(r.crr_grapheme)} | {r.legacy_crr_utf8_bytes:.2f} "
            f"| {r.legacy_cer_utf8_bytes:.4f} |"
        )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute code-point / grapheme CER, WER and exact-match WRR (plus the legacy UTF-8 byte CER) "
        "for pred,actual CSV files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("csv", nargs="+", help="results CSV file(s) with 'pred' and 'actual' columns")
    parser.add_argument("--normalize", default="none", choices=NORMALIZATIONS, help="Unicode normalisation")
    parser.add_argument("--no-graphemes", action="store_true", help="skip grapheme-cluster CER")
    parser.add_argument("--format", default="markdown", choices=("markdown", "json"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    reports = []
    for path in args.csv:
        preds, refs = read_results_csv(path)
        reports.append(evaluate(preds, refs, Path(path).name, args.normalize, not args.no_graphemes))
    if args.format == "json":
        print(json.dumps([asdict(r) for r in reports], indent=2, ensure_ascii=False))
    else:
        print(format_markdown(reports))
    return 0


if __name__ == "__main__":
    sys.exit(main())
