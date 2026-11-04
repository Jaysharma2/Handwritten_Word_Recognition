import os
import random
import subprocess
import sys
import time
from pathlib import Path

import pytest

import vocab
from text_norm import LEGACY_PATTERNS, changed_by_normalization, foreign_chars, normalize_label, script_pattern

REPO = Path(__file__).resolve().parent.parent
DATASET = REPO / "dataset"
SRC = REPO / "src"

FA_PRECOMPOSED = "फ़"  # DEVANAGARI LETTER FA
FA_DECOMPOSED = "फ़"  # PHA + NUKTA
HYPHEN_WORD = "शुभ-सूचना"  # the val label "shubh-suchana"
HYPHEN_PREFIX = "शुभ"


def _words(lang):
    return (DATASET / lang / "unique_words.txt").read_text(encoding="utf-8").splitlines()


# ---------------------------------------------------------------- Unicode normalisation


def test_nfc_resolves_nukta_ambiguity():
    assert normalize_label(FA_PRECOMPOSED) == FA_DECOMPOSED  # U+0958..U+095F are composition exclusions
    assert normalize_label(FA_DECOMPOSED) == FA_DECOMPOSED
    assert normalize_label("ऩ") == "ऩ"  # ...whereas NNNA (U+0929) *is* composed by NFC
    assert normalize_label(FA_PRECOMPOSED, "none") == FA_PRECOMPOSED
    assert normalize_label("கொ") == "கொ"  # Tamil two-part vowel sign O is composed
    with pytest.raises(ValueError):
        normalize_label("x", "NFX")


@pytest.mark.parametrize(
    ("lang", "n_words", "n_changed", "n_after"),
    [("devanagari", 9810, 241, 9763), ("tamil", 12176, 38, 12170), ("telugu", 12398, 0, 12398)],
)
def test_committed_unique_words_nfc_counts(lang, n_words, n_changed, n_after):
    words = _words(lang)
    assert len(words) == n_words
    assert len(changed_by_normalization(words)) == n_changed
    assert len({normalize_label(w) for w in words}) == n_after  # NFC merges duplicates spelled two ways


def test_nfc_is_idempotent_on_committed_words():
    for lang in ("devanagari", "tamil", "telugu"):
        for w in _words(lang)[:2000]:
            once = normalize_label(w)
            assert normalize_label(once) == once


def test_committed_devanagari_vocab_contains_both_nukta_encodings():
    chars = vocab.read_vocab_file(DATASET / "devanagari" / "vocab.txt")
    assert "़" in chars  # standalone NUKTA
    assert sorted(c for c in chars if 0x958 <= ord(c) <= 0x95F) == [chr(c) for c in range(0x958, 0x960)]


# ---------------------------------------------------------------- regex vs hyphen


def test_legacy_regex_truncates_hyphenated_label():
    import re

    assert re.compile(LEGACY_PATTERNS["devanagari"]).match(HYPHEN_WORD).group() == HYPHEN_PREFIX
    assert foreign_chars(HYPHEN_WORD, "devanagari") == ["-"]
    assert foreign_chars(HYPHEN_WORD, "devanagari", extra_chars="-") == []
    assert script_pattern("devanagari", "-").fullmatch(HYPHEN_WORD)
    with pytest.raises(ValueError):
        script_pattern("bengali")


def test_hyphenated_label_is_in_val_csv_and_predicted():
    rows = (REPO / "results" / "devanagari_val_results.csv").read_text(encoding="utf-8").splitlines()
    assert f"{HYPHEN_WORD},{HYPHEN_WORD}" in rows  # predicted exactly => the training vocab contained '-'


# ---------------------------------------------------------------- vocab building

LABELS = [HYPHEN_WORD, "कर", "कर", FA_PRECOMPOSED + "ा", "abc", "क" * 33]


def test_build_vocab_legacy_prefix_reproduces_notebook_semantics():
    r = vocab.build_vocab(LABELS, "devanagari", normalization="none", mode="legacy-prefix")
    assert r.words == [HYPHEN_PREFIX, "कर", FA_PRECOMPOSED + "ा"]
    assert r.truncated == [(HYPHEN_WORD, HYPHEN_PREFIX)]
    assert r.no_match == 1 and len(r.too_long) == 1
    assert FA_PRECOMPOSED in r.characters


def test_build_vocab_strict_nfc_with_hyphen():
    r = vocab.build_vocab(LABELS, "devanagari")  # defaults: strict + NFC
    assert r.rejected == [HYPHEN_WORD] and r.normalized == 1
    assert FA_PRECOMPOSED not in r.characters and "़" in r.characters
    r = vocab.build_vocab(LABELS, "devanagari", extra_chars="-")
    assert r.words[0] == HYPHEN_WORD and "-" in r.characters and not r.rejected
    with pytest.raises(ValueError):
        vocab.build_vocab(LABELS, "devanagari", mode="fuzzy")


def test_vocab_is_sorted_and_independent_of_input_order():
    labels = _words("telugu")
    a = vocab.build_vocab(labels, "telugu").characters
    random.Random(0).shuffle(labels)
    b = vocab.build_vocab(labels, "telugu").characters
    assert a == b == sorted(a)


def test_vocab_file_identical_across_hash_seeds(tmp_path):
    """Regression: the notebook wrote ' '.join(set(...)), whose order depends on PYTHONHASHSEED."""
    split = tmp_path / "train.txt"
    split.write_text("".join(f"img/{i}.jpg {w}\n" for i, w in enumerate(_words("tamil")[:3000])), encoding="utf-8")
    outputs = []
    for seed in ("1", "2"):
        out = tmp_path / f"out{seed}"
        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONDONTWRITEBYTECODE": "1"}
        cmd = [sys.executable, str(SRC / "vocab.py"), "--labels", str(split), "--script", "tamil", "--out", str(out)]
        subprocess.run(cmd, check=True, env=env, capture_output=True)
        outputs.append((out / "vocab.txt").read_bytes())
    assert outputs[0] == outputs[1]


def test_committed_words_rebuild_same_inventory():
    """Legacy mode on the committed unique words gives back exactly the committed words and character set."""
    for lang in ("devanagari", "tamil", "telugu"):
        words = _words(lang)
        r = vocab.build_vocab(words, lang, normalization="none", mode="legacy-prefix")
        assert r.words == words
        assert set(r.characters) == set(vocab.read_vocab_file(DATASET / lang / "vocab.txt"))


def test_unique_word_tracking_is_linear():
    """Regression for the O(n^2) list membership test (notebook code: 20k words 2.3 s, 50k words 12 s)."""
    alphabet = [chr(c) for c in range(0x0C15, 0x0C39)]
    words = ["".join(alphabet[(i // len(alphabet) ** k) % len(alphabet)] for k in range(4)) for i in range(50_000)]
    start = time.perf_counter()
    r = vocab.build_vocab(words, "telugu", normalization="none")
    assert len(r.words) == 50_000
    assert time.perf_counter() - start < 5.0


def test_read_labels_and_cli(tmp_path, capsys):
    split = tmp_path / "val.txt"
    split.write_text(f"a/1.jpg {HYPHEN_WORD}\na/2.jpg कर\na/3.jpg\n", encoding="utf-8")
    labels_json = tmp_path / "labels.json"
    labels_json.write_text('{"1.jpg": "\\u0915\\u0930"}', encoding="utf-8")
    assert vocab.read_labels(split) == [HYPHEN_WORD, "कर", ""]
    assert vocab.read_labels(labels_json) == ["कर"]
    out = tmp_path / "out"
    assert vocab.main(["--labels", str(split), str(labels_json), "--script", "devanagari", "--out", str(out)]) == 0
    log = capsys.readouterr().out
    assert "rejected (strict): 1 labels" in log and "U+002D HYPHEN-MINUS" in log
    assert (out / "vocab.txt").read_text(encoding="utf-8") == "क र"
    assert (out / "unique_words.txt").read_text(encoding="utf-8") == "कर\n"
    assert vocab.doctr_vocab_string(vocab.read_vocab_file(out / "vocab.txt")) == "कर"
