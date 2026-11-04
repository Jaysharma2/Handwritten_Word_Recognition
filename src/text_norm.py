"""Unicode hygiene for Indic word labels (see docs/UNICODE.md for the background).

* :func:`normalize_label` applies a Unicode normalisation form (NFC by default) - an explicit preprocessing step
  for labels *and* predictions, so that one glyph has one encoding. Without it, e.g. the Devanagari letter FA can
  be written as the precomposed U+095E or as U+092B + NUKTA U+093C; both occur in ``dataset/devanagari``.
* :data:`LEGACY_PATTERNS` are the per-script regexes of ``notebooks/02_vocab_creation.ipynb`` (cell 3). They only
  cover the script's Unicode block, so ``re.match`` silently truncates a label at the first character outside it
  (hyphen, ZWJ/ZWNJ, ASCII digits ...): ``"शुभ-सूचना"`` becomes ``"शुभ"``.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

SCRIPT_RANGES = {
    "devanagari": (0x0900, 0x097F),
    "tamil": (0x0B80, 0x0BFF),
    "telugu": (0x0C00, 0x0C7F),
}
LEGACY_PATTERNS = {name: f"[{chr(lo)}-{chr(hi)}]+" for name, (lo, hi) in SCRIPT_RANGES.items()}
NORMALIZATION_FORMS = ("none", "NFC", "NFD", "NFKC", "NFKD")
ZERO_WIDTH_JOINERS = ("‌", "‍")  # ZWNJ, ZWJ: change conjunct rendering, outside every script block


def normalize_label(text: str, form: str | None = "NFC") -> str:
    """Return ``text`` in Unicode normalisation ``form`` (``None`` or ``"none"``: unchanged)."""
    if form in (None, "none"):
        return text
    if form not in NORMALIZATION_FORMS:
        raise ValueError(f"unknown normalisation form {form!r}; expected one of {NORMALIZATION_FORMS}")
    return unicodedata.normalize(form, text)


def changed_by_normalization(words: Iterable[str], form: str = "NFC") -> list[tuple[str, str]]:
    """``(original, normalised)`` for every word that the normalisation changes."""
    return [(w, n) for w in words if (n := normalize_label(w, form)) != w]


def script_pattern(script: str, extra_chars: str = "") -> re.Pattern[str]:
    """Regex matching runs of characters from the script's Unicode block plus ``extra_chars`` (e.g. ``"-"``)."""
    if script not in SCRIPT_RANGES:
        raise ValueError(f"unknown script {script!r}; expected one of {tuple(SCRIPT_RANGES)}")
    lo, hi = SCRIPT_RANGES[script]
    return re.compile(f"[{chr(lo)}-{chr(hi)}{re.escape(extra_chars)}]+")


def foreign_chars(text: str, script: str, extra_chars: str = "") -> list[str]:
    """Characters of ``text`` that are neither in the script's block nor in ``extra_chars``."""
    lo, hi = SCRIPT_RANGES[script]
    return [c for c in text if not (lo <= ord(c) <= hi) and c not in extra_chars]


def describe(char: str) -> str:
    """``U+0915 DEVANAGARI LETTER KA`` style description of one character."""
    return f"U+{ord(char):04X} {unicodedata.name(char, '<unnamed>')}"
