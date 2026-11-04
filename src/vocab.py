"""Build ``vocab.txt`` / ``unique_words.txt`` from word labels (script version of ``02_vocab_creation.ipynb``).

Differences from the notebook (all deliberate, see docs/UNICODE.md):

* labels are Unicode-normalised first (``--normalize NFC`` by default; ``none`` reproduces the notebook);
* characters are written **sorted by code point** - the notebook wrote ``" ".join(set)``, whose order changes with
  ``PYTHONHASHSEED`` and therefore changes class indices between runs;
* unique words are tracked with a dict (O(1) membership) instead of a list (O(n) per lookup, O(n^2) overall);
* no loop over the undefined ``sets`` variable (``NameError`` in a fresh kernel; with ``sets`` defined it just
  repeated the same pass three times);
* labels containing characters outside the script block are **reported**: ``--mode strict`` (default) skips them,
  ``--mode legacy-prefix`` keeps the in-block prefix exactly like the notebook's ``re.match``
  (``"शुभ-सूचना"`` -> ``"शुभ"``). ``--extra-chars -`` adds the hyphen to the allowed set.

Output format is unchanged: ``vocab.txt`` holds the characters separated by single spaces. The space is a
*separator*, not a vocabulary entry: the string to give docTR is :func:`doctr_vocab_string` (no spaces). See
docs/DOCTR_FORK.md for why this matters for the committed checkpoints.

Example::

    python src/vocab.py --labels train.txt val.txt --script devanagari --out dataset/devanagari_nfc
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from text_norm import (
    NORMALIZATION_FORMS,
    SCRIPT_RANGES,
    describe,
    foreign_chars,
    normalize_label,
    script_pattern,
)

MODES = ("strict", "legacy-prefix")


@dataclass
class VocabResult:
    characters: list[str]  # sorted by code point
    words: list[str]  # unique kept words in first-seen order
    normalized: int = 0  # labels changed by Unicode normalisation
    too_long: list[str] = field(default_factory=list)  # longer than max_len code points (skipped)
    truncated: list[tuple[str, str]] = field(default_factory=list)  # legacy-prefix: (label, kept prefix)
    rejected: list[str] = field(default_factory=list)  # strict: labels with characters outside the allowed set
    no_match: int = 0  # labels without any allowed character (skipped)


def build_vocab(
    labels: Iterable[str],
    script: str,
    *,
    max_len: int = 32,
    normalization: str | None = "NFC",
    extra_chars: str = "",
    mode: str = "strict",
) -> VocabResult:
    """Collect unique words and their character inventory from ``labels``.

    ``max_len`` mirrors the notebook's ``len(word) > 32`` filter: a CRNN with 32 output frames cannot emit longer
    CTC targets.
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
    pattern = script_pattern(script, extra_chars)
    words: dict[str, None] = {}  # insertion-ordered set
    characters: set[str] = set()
    result = VocabResult(characters=[], words=[])
    for raw in labels:
        label = normalize_label(raw, normalization)
        result.normalized += label != raw
        if mode == "strict":
            if pattern.fullmatch(label) is None:
                if pattern.search(label) is None:
                    result.no_match += 1
                else:
                    result.rejected.append(label)
                continue
            word = label
        else:
            match = pattern.match(label)
            if match is None:
                result.no_match += 1
                continue
            word = match.group()
            if word != label:
                result.truncated.append((label, word))
        if len(word) > max_len:
            result.too_long.append(word)
            continue
        if word not in words:
            words[word] = None
            characters.update(word)
    result.words = list(words)
    result.characters = sorted(characters)
    return result


def doctr_vocab_string(characters: Iterable[str]) -> str:
    """The vocab string to pass to docTR: characters concatenated, **no separators** (one class per character)."""
    return "".join(characters)


def read_vocab_file(path: str | Path) -> list[str]:
    """Characters of a space-separated ``vocab.txt`` (the format used in ``dataset/*/vocab.txt``)."""
    text = Path(path).read_text(encoding="utf-8").rstrip("\n")
    return [c for c in text.split(" ") if c]


def read_labels(path: str | Path) -> list[str]:
    """Labels from a docTR ``labels.json`` (values) or an IHTR split file (``<image path> <label>`` per line)."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        return [str(v) for v in json.loads(path.read_text(encoding="utf-8")).values()]
    labels = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\r\n")
            if line:
                parts = line.split(" ", 1)
                labels.append(parts[1] if len(parts) == 2 else "")
    return labels


def write_vocab(result: VocabResult, dest_dir: str | Path) -> tuple[Path, Path]:
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    vocab_path, words_path = dest / "vocab.txt", dest / "unique_words.txt"
    vocab_path.write_text(" ".join(result.characters), encoding="utf-8")
    words_path.write_text("".join(f"{w}\n" for w in result.words), encoding="utf-8")
    return vocab_path, words_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a deterministic vocab.txt and unique_words.txt from IHTR labels.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--labels", nargs="+", required=True, help="split .txt files and/or labels.json files")
    parser.add_argument("--script", required=True, choices=tuple(SCRIPT_RANGES))
    parser.add_argument("--out", required=True, help="destination folder")
    parser.add_argument("--normalize", default="NFC", choices=NORMALIZATION_FORMS, help="Unicode normalisation")
    parser.add_argument("--mode", default="strict", choices=MODES, help="how to treat out-of-script characters")
    parser.add_argument("--extra-chars", default="", help="characters allowed besides the script block, e.g. '-'")
    parser.add_argument("--max-len", type=int, default=32, help="skip words longer than this (code points)")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    labels = [label for path in args.labels for label in read_labels(path)]
    result = build_vocab(
        labels,
        args.script,
        max_len=args.max_len,
        normalization=args.normalize,
        extra_chars=args.extra_chars,
        mode=args.mode,
    )
    vocab_path, words_path = write_vocab(result, args.out)
    print(f"labels read: {len(labels)}; changed by {args.normalize} normalisation: {result.normalized}")
    print(f"unique words: {len(result.words)} -> {words_path}")
    print(f"characters: {len(result.characters)} -> {vocab_path}")
    print(f"skipped: {len(result.too_long)} longer than {args.max_len}, {result.no_match} without script characters")
    if result.rejected:
        foreign = sorted({c for w in result.rejected for c in foreign_chars(w, args.script, args.extra_chars)})
        names = [describe(c) for c in foreign]
        print(f"rejected (strict): {len(result.rejected)} labels with other characters: {names}")
    if result.truncated:
        print(f"truncated (legacy-prefix): {len(result.truncated)}, e.g. {result.truncated[:3]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
