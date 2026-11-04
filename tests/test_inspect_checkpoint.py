"""Pins the checkpoint evidence used in docs/DOCTR_FORK.md (reads raw storages; nothing is unpickled)."""

import hashlib
from pathlib import Path

import pytest

from inspect_checkpoint import classifier_report, main, read_float_tensor

MODELS = Path(__file__).resolve().parent.parent / "models"


@pytest.mark.parametrize(
    ("name", "classes", "vocab_txt", "trained", "odd_untrained"),
    [
        ("crnn_vgg16_bn_devanagari.pt", 216, 107, 108, True),
        ("crnn_vgg16_bn_tamil.pt", 145, 71, 72, False),
        ("crnn_vgg16_bn_telugu.pt", 174, 86, 87, True),
    ],
)
def test_classifier_rows(name, classes, vocab_txt, trained, odd_untrained):
    report = classifier_report(MODELS / name)
    assert report.n_classes == classes
    assert len(report.trained_like) == trained == vocab_txt + 1
    assert len(report.trained_like) + len(report.untrained_like) == classes - 1
    assert report.untrained_are_odd is odd_untrained
    assert report.gap[1] - report.gap[0] > 0.5  # clean separation between the two groups


def test_tamil_irregular_start():
    report = classifier_report(MODELS / "crnn_vgg16_bn_tamil_cont.pt")
    assert report.untrained_like[:3] == [1, 2, 4]
    assert report.trained_like[:3] == [0, 3, 5]


def test_reading_does_not_modify_checkpoint(capsys):
    path = MODELS / "crnn_vgg16_bn_telugu.pt"
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    assert read_float_tensor(path, "linear.weight").size == 174 * 256
    with pytest.raises(KeyError):
        read_float_tensor(path, "no.such.tensor")
    assert main([str(path)]) == 0
    assert "| crnn_vgg16_bn_telugu.pt | 174 | 87 | 86 |" in capsys.readouterr().out
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    assert main([]) == 2
