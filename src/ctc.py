"""CTC decoding utilities (NumPy only; no torch/docTR needed).

* :func:`greedy_decode` - best-path decoding as done by docTR's CRNN post-processor: arg-max per frame, merge
  repeats, drop blanks. docTR uses ``blank = len(vocab)`` (the last class), which is the default here.
* :func:`ctc_log_likelihood` - ``log p(target | frames)`` with the CTC forward algorithm.
* :func:`lexicon_decode` - **EXPERIMENTAL / OPTIONAL**: lexicon-constrained decoding. Candidate words (e.g. from
  ``dataset/<lang>/unique_words.txt``) are pre-selected by edit distance to the greedy output and re-scored with the
  CTC likelihood. Not evaluated on real model outputs in this repository (the docTR fork that produces the logits is
  not included). Note that ``unique_words.txt`` was built from train **and validation** labels, so using it on the
  validation set would leak the answers.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from metrics import edit_distance


def _blank(vocab: Sequence[str], blank: int | None) -> int:
    return len(vocab) if blank is None else blank


def log_softmax(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=float)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def collapse(indices: Iterable[int], blank: int) -> list[int]:
    """Merge consecutive repeats, then remove blanks (the CTC many-to-one mapping B)."""
    out: list[int] = []
    previous = None
    for index in indices:
        index = int(index)
        if index != previous and index != blank:
            out.append(index)
        previous = index
    return out


def _char(index: int, vocab: Sequence[str], blank: int) -> str:
    position = index if index < blank else index - 1  # classes other than the blank map to vocab in order
    if not 0 <= position < len(vocab):
        raise ValueError(f"class index {index} is outside the vocab ({len(vocab)} characters + blank {blank})")
    return vocab[position]


def greedy_decode(scores: np.ndarray, vocab: Sequence[str], blank: int | None = None) -> str:
    """Decode ``scores`` of shape ``(T, C)`` (logits or probabilities) or ``(T,)`` (arg-max indices).

    ``vocab`` is the vocab *string* (or list of characters) the model was trained with. With the default
    ``blank = len(vocab)`` (docTR), class ``i`` is ``vocab[i]``. ``C != len(vocab) + 1`` raises ``ValueError`` -
    decoding the committed checkpoints (216/145/174 classes) with ``dataset/*/vocab.txt`` (107/71/86 characters)
    would otherwise silently produce wrong characters.
    """
    scores = np.asarray(scores)
    blank = _blank(vocab, blank)
    if scores.ndim == 2:
        if scores.shape[1] != len(vocab) + 1:
            raise ValueError(f"model has {scores.shape[1]} classes but vocab has {len(vocab)} characters + 1 blank")
        indices = scores.argmax(axis=-1)
    elif scores.ndim == 1:
        indices = scores
    else:
        raise ValueError(f"expected (T, C) scores or (T,) indices, got shape {scores.shape}")
    return "".join(_char(i, vocab, blank) for i in collapse(indices, blank))


def encode(text: str, vocab: Sequence[str], blank: int | None = None) -> list[int]:
    """Class indices of ``text`` (raises ``ValueError`` for characters missing from ``vocab``)."""
    blank = _blank(vocab, blank)
    lookup = {c: i for i, c in reversed(list(enumerate(vocab)))}  # first occurrence wins, like docTR's str.index
    try:
        positions = [lookup[c] for c in text]
    except KeyError as exc:
        raise ValueError(f"character {exc.args[0]!r} is not in the vocab") from None
    return [p if p < blank else p + 1 for p in positions]


def ctc_log_likelihood(log_probs: np.ndarray, target: Sequence[int], blank: int) -> float:
    """``log p(target | x)`` for per-frame log-probabilities ``log_probs`` of shape ``(T, C)`` (forward algorithm)."""
    log_probs = np.asarray(log_probs, dtype=float)
    n_frames = log_probs.shape[0]
    extended = [blank]
    for label in target:
        extended += [int(label), blank]
    n_states = len(extended)
    ext = np.array(extended)
    # transitions s-2 -> s allowed when ext[s] is a label different from ext[s-2]
    skip = np.zeros(n_states, dtype=bool)
    skip[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])
    alpha = np.full(n_states, -np.inf)
    alpha[0] = log_probs[0, blank]
    if n_states > 1:
        alpha[1] = log_probs[0, ext[1]]
    for t in range(1, n_frames):
        stay = alpha
        step = np.concatenate(([-np.inf], alpha[:-1]))
        jump = np.where(skip, np.concatenate(([-np.inf, -np.inf], alpha[:-2])), -np.inf)
        alpha = np.logaddexp(np.logaddexp(stay, step), jump) + log_probs[t, ext]
    if n_states == 1:
        return float(alpha[0])
    return float(np.logaddexp(alpha[-1], alpha[-2]))


def snap_to_lexicon(text: str, lexicon: Sequence[str]) -> str:
    """Closest lexicon word by code-point edit distance (first one on ties); ``text`` if the lexicon is empty."""
    if not lexicon:
        return text
    return min(lexicon, key=lambda word: edit_distance(text, word))


def lexicon_decode(
    logits: np.ndarray,
    vocab: Sequence[str],
    lexicon: Sequence[str],
    blank: int | None = None,
    max_candidates: int = 100,
) -> tuple[str, float]:
    """EXPERIMENTAL: best lexicon word for ``logits`` ``(T, C)`` and its CTC log-likelihood.

    The ``max_candidates`` words closest (edit distance) to the greedy output are re-scored with
    :func:`ctc_log_likelihood`; words with characters outside ``vocab`` are ignored. Falls back to the greedy output
    (score ``-inf``) when no candidate can be scored.
    """
    blank = _blank(vocab, blank)
    log_probs = log_softmax(logits)
    greedy = greedy_decode(log_probs, vocab, blank)
    vocab_chars = set(vocab)
    usable = [w for w in lexicon if w and set(w) <= vocab_chars]
    candidates = sorted(usable, key=lambda w: edit_distance(greedy, w))[:max_candidates]
    best, best_score = greedy, -np.inf
    for word in candidates:
        score = ctc_log_likelihood(log_probs, encode(word, vocab, blank), blank)
        if score > best_score:
            best, best_score = word, score
    return best, float(best_score)
