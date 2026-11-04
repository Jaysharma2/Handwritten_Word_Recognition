import itertools

import numpy as np
import pytest

from ctc import (
    collapse,
    ctc_log_likelihood,
    encode,
    greedy_decode,
    lexicon_decode,
    log_softmax,
    snap_to_lexicon,
)

VOCAB = "abc"  # docTR convention: classes 0..2 = a, b, c ; blank = 3
B = 3


def one_hot(indices, n_classes=4, hot=5.0):
    logits = np.zeros((len(indices), n_classes))
    logits[np.arange(len(indices)), indices] = hot
    return logits


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ([B, 0, 0, B, 0, 1, 1, B], "aab"),  # repeats merge unless separated by a blank
        ([0, 0, 0], "a"),
        ([B, B, B], ""),  # all blank -> empty prediction (pandas would read it back as NaN)
        ([2, B, 2, 1, 0], "ccba"),
        ([], ""),
    ],
)
def test_greedy_decode_paths(path, expected):
    assert greedy_decode(np.array(path, dtype=int), VOCAB) == expected
    if path:
        assert greedy_decode(one_hot(path), VOCAB) == expected


def test_greedy_decode_blank_first_and_vocab_mismatch():
    # blank at index 0 (PyTorch default) -> class i is vocab[i - 1]
    assert greedy_decode(np.array([0, 1, 1, 0, 3]), VOCAB, blank=0) == "ac"
    with pytest.raises(ValueError, match="classes"):
        greedy_decode(np.zeros((5, 216)), "x" * 107)  # committed Devanagari checkpoint vs vocab.txt
    with pytest.raises(ValueError, match="outside the vocab"):
        greedy_decode(np.array([7]), VOCAB)
    with pytest.raises(ValueError):
        greedy_decode(np.zeros((2, 2, 2)), VOCAB)


def test_greedy_decode_indic_vocab():
    vocab = ["క", "ా", "ల"]  # Telugu KA, sign AA, LA
    assert greedy_decode(np.array([0, 0, 1, 3, 2, 3]), vocab) == "కాల"


def test_encode_roundtrip_and_errors():
    assert encode("cab", VOCAB) == [2, 0, 1]
    assert encode("cab", VOCAB, blank=0) == [3, 1, 2]
    assert encode("a", "a a") == [0]  # duplicated entries: first occurrence wins (docTR uses str.index)
    with pytest.raises(ValueError, match="not in the vocab"):
        encode("z", VOCAB)
    assert collapse([1, 1, 3, 1], blank=3) == [1, 1]


def brute_force_likelihood(log_probs, target, blank):
    n_frames, n_classes = log_probs.shape
    total = 0.0
    for path in itertools.product(range(n_classes), repeat=n_frames):
        if collapse(path, blank) == list(target):
            total += np.exp(sum(log_probs[t, k] for t, k in enumerate(path)))
    return np.log(total) if total > 0 else -np.inf


@pytest.mark.parametrize("target", [[], [0], [0, 1], [1, 1], [2, 0, 2]])
def test_ctc_forward_matches_brute_force(target):
    rng = np.random.default_rng(42)
    log_probs = log_softmax(rng.normal(size=(5, 4)))
    expected = brute_force_likelihood(log_probs, target, blank=B)
    assert ctc_log_likelihood(log_probs, target, blank=B) == pytest.approx(expected)


def test_ctc_impossible_target_has_zero_probability():
    log_probs = log_softmax(np.zeros((2, 4)))
    assert ctc_log_likelihood(log_probs, [0, 0], blank=B) == -np.inf  # "aa" needs >= 3 frames


def test_lexicon_decode_recovers_in_lexicon_word():
    # frames: a, a, blank, b, (c vs a ambiguous; greedy picks a)
    logits = one_hot([0, 0, B, 1, 0], hot=3.0)
    logits[4, 2] = 2.9
    assert greedy_decode(logits, VOCAB) == "aba"
    word, score = lexicon_decode(logits, VOCAB, ["abc", "cab", "bbb", "abx"])
    assert word == "abc" and np.isfinite(score)
    # characters outside the vocab or words too long for the frames are never chosen
    word, _ = lexicon_decode(logits, VOCAB, ["abx", "aaaaaaaaaa"])
    assert word == "aba"


def test_snap_to_lexicon():
    assert snap_to_lexicon("abd", ["xyz", "abc", "abe"]) == "abc"
    assert snap_to_lexicon("abd", []) == "abd"
