import json
import math
import unicodedata
from pathlib import Path

import pytest

import metrics
from metrics import cer, edit_distance, evaluate, exact_match, legacy_fastwer_cer, tokenize, wer

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"
TELUGU_WORD = "\u0c15\u0c32\u0c41\u0c17\u0c35\u0c1a\u0c4d\u0c1a\u0c41"  # first row of telugu_val_results.csv


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ("kitten", "sitting", 3),
        ("flaw", "lawn", 2),
        ("", "", 0),
        ("", "abc", 3),
        ("abc", "", 3),
        ("abc", "abc", 0),
        (TELUGU_WORD, TELUGU_WORD, 0),
        ("\u0c2a\u0c4a\u0c02\u0c21\u0c35", "\u0c2a\u0c3e\u0c02\u0c21\u0c35", 1),  # one vowel sign substituted (ొ -> ా)
    ],
)
def test_edit_distance_known_pairs(a, b, expected):
    assert edit_distance(a, b) == expected
    assert edit_distance(b, a) == expected


def test_cer_and_wer_basic():
    assert cer(["sitting"], ["kitten"]) == pytest.approx(100 * 3 / 6)
    assert cer(["abc", "abd"], ["abc", "abc"]) == pytest.approx(100 * 1 / 6)
    assert wer(["the cat sat"], ["the cat sat down"]) == pytest.approx(25.0)
    assert exact_match(["a", "b", "c", "x"], ["a", "b", "c", "d"]) == pytest.approx(75.0)


def test_empty_predictions_and_references():
    # empty prediction = every reference unit deleted
    assert cer([""], ["abc"]) == pytest.approx(100.0)
    assert wer([""], ["word"]) == pytest.approx(100.0)
    # None and NaN (what pandas produces for an empty CSV cell) are treated as empty strings
    assert cer([None, float("nan")], ["ab", "cd"]) == pytest.approx(100.0)
    # all references empty: defined (0) only if there are no edits
    assert cer([""], [""]) == 0.0
    with pytest.raises(ValueError, match="undefined"):
        cer(["x"], [""])
    with pytest.raises(ValueError, match="predictions"):
        cer(["a"], ["a", "b"])


def test_multi_codepoint_graphemes():
    ki = "\u0915\u093f"  # कि  = KA + vowel sign I: 2 code points, 1 grapheme cluster
    kaa = "\u0915\u093e"  # का: vowel sign AA (U+093E) vs I (U+093F) differ only in the last UTF-8 byte
    assert len(tokenize(ki, "codepoint")) == 2
    assert tokenize(ki, "grapheme") == [ki]
    assert len(tokenize(ki, "byte")) == 6  # every code point of these blocks is 3 UTF-8 bytes
    # one wrong vowel sign: 1 of 2 code points, 1 of 1 grapheme, but only 1 of 6 bytes (the legacy discount)
    assert cer([kaa], [ki], unit="codepoint") == pytest.approx(50.0)
    assert cer([kaa], [ki], unit="grapheme") == pytest.approx(100.0)
    assert cer([kaa], [ki], unit="byte") == pytest.approx(100 / 6)
    # a conjunct is several code points whatever the grapheme segmentation of the installed Unicode version
    ksha = "\u0915\u094d\u0937\u093f"  # क्षि
    assert len(ksha) == 4
    assert "".join(tokenize(ksha, "grapheme")) == ksha


def test_nfc_vs_nfd():
    precomposed = "\u095e"  # फ़ DEVANAGARI LETTER FA (a composition exclusion)
    decomposed = "\u092b\u093c"  # फ + NUKTA: same glyph
    assert unicodedata.normalize("NFC", precomposed) == decomposed  # NFC *decomposes* U+0958..U+095F
    assert cer([precomposed], [decomposed]) == pytest.approx(100.0)  # 2 edits / 2 code points
    assert cer([precomposed], [decomposed], normalization="NFC") == 0.0
    assert exact_match([precomposed], [decomposed], normalization="NFD") == 100.0
    tamil_o_composed, tamil_o_parts = "\u0b95\u0bca", "\u0b95\u0bc6\u0bbe"  # கொ written two ways
    assert cer([tamil_o_composed], [tamil_o_parts]) > 0
    assert cer([tamil_o_composed], [tamil_o_parts], normalization="NFC") == 0.0
    with pytest.raises(ValueError):
        cer(["a"], ["a"], normalization="NFX")


def test_unknown_unit_rejected():
    with pytest.raises(ValueError):
        tokenize("abc", "word")


def test_legacy_byte_cer_discounts_substitutions():
    # Telugu KA -> KHA differs only in the last UTF-8 byte
    ka, kha = "\u0c15", "\u0c16"
    assert ka.encode()[:2] == kha.encode()[:2]
    assert legacy_fastwer_cer([kha], [ka]) == pytest.approx(100 / 3)
    assert cer([kha], [ka]) == pytest.approx(100.0)


@pytest.mark.parametrize(
    ("lang", "wrr", "crr_cp", "crr_bytes"),
    [
        ("devanagari", 45.10, 76.72, 86.20),
        ("tamil", 66.90, 90.68, 94.37),
        ("telugu", 42.50, 84.11, 90.56),
    ],
)
def test_committed_results_csvs(lang, wrr, crr_cp, crr_bytes):
    """Pins the numbers quoted in the README to the committed CSVs."""
    preds, refs = metrics.read_results_csv(RESULTS / f"{lang}_val_results.csv")
    report = evaluate(preds, refs, lang, with_graphemes=False)
    assert report.n_samples == 1000
    assert report.empty_predictions == 0
    assert round(report.exact_match_wrr, 2) == wrr
    assert round(report.crr_codepoint, 2) == crr_cp
    assert round(report.legacy_crr_utf8_bytes, 2) == crr_bytes
    assert report.wer == pytest.approx(100 - report.exact_match_wrr)  # one word per sample, no spaces


def test_legacy_matches_saved_notebook_output_for_telugu():
    """notebooks/04_Evaluation_Results.ipynb cell 7 printed 90.5647 / 42.5 (cell 12: CER 9.4353, WER 57.5)."""
    preds, refs = metrics.read_results_csv(RESULTS / "telugu_val_results.csv")
    assert round(legacy_fastwer_cer(preds, refs), 4) == 9.4353
    assert round(wer(preds, refs), 4) == 57.5


def test_cli_markdown_and_json(capsys, tmp_path):
    csv_path = tmp_path / "r.csv"
    csv_path.write_text("pred,actual\nab,ab\n,cd\n", encoding="utf-8")  # second prediction empty
    assert metrics.main([str(csv_path)]) == 0
    out = capsys.readouterr().out
    assert "| r.csv | none | 2 | 50.00 | 50.00 | 50.00 |" in out
    assert metrics.main([str(csv_path), "--format", "json", "--no-graphemes"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data[0]["empty_predictions"] == 1
    assert data[0]["cer_grapheme"] is None
    assert not math.isnan(data[0]["cer_codepoint"])


def test_read_results_csv_missing_column(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("prediction,label\na,b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing column"):
        metrics.read_results_csv(bad)
