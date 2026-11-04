"""Central configuration shared by ``src/test.py`` and ``src/get_results.py``.

Nothing here is machine specific: every path defaults to a location inside this repository and can be overridden
with an environment variable (listed next to each value) or with the command-line flags of the scripts.

The original version hard-coded ``/data/trainset/`` etc. and pinned ``RESUME_FILE`` to the *Tamil* ``_cont``
checkpoint whatever ``LANGUAGE`` was; the model path is now derived from the language.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LANGUAGES = ("devanagari", "tamil", "telugu")
ARCH = "crnn_vgg16_bn"


def _path_env(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else default


DATA_ROOT = _path_env("HWR_DATA_ROOT", REPO_ROOT / "data")
TRAIN_PATH = _path_env("HWR_TRAIN_PATH", DATA_ROOT / "trainset")  # contains one sub-folder per language
VALIDATION_PATH = _path_env("HWR_VALIDATION_PATH", DATA_ROOT / "validationset")
TEST_PATH = _path_env("HWR_TEST_PATH", DATA_ROOT / "testset")
MODELS_PATH = _path_env("HWR_MODELS_PATH", REPO_ROOT / "models")
RESULTS_PATH = _path_env("HWR_RESULTS_PATH", REPO_ROOT / "results")
FONT_PATH = _path_env("HWR_FONT", REPO_ROOT / "font.ttf")
# The docTR fork (git-ignored, not part of this repository) is expected at ./doctr; see docs/DOCTR_FORK.md.
DOCTR_ROOT = _path_env("HWR_DOCTR_ROOT", REPO_ROOT / "doctr")
DOCTR_TRAIN_SCRIPT = _path_env("HWR_DOCTR_SCRIPT", DOCTR_ROOT / "references" / "recognition" / "train_pytorch.py")
DEVICE = os.environ.get("HWR_DEVICE", "0")  # CUDA device index passed to docTR; "" = do not pass --device

LANGUAGE = os.environ.get("HWR_LANGUAGE", "telugu")
if LANGUAGE not in LANGUAGES:
    raise ValueError(f"HWR_LANGUAGE={LANGUAGE!r} is not one of {LANGUAGES}")

# Values from the README training command (documentation only; no committed script trains a model).
EPOCHS = 100
BATCH_SIZE = 1024


def model_path(language: str, cont: bool = False) -> Path:
    """Checkpoint shipped in ``models/``: ``crnn_vgg16_bn_<lang>.pt`` or the ``_cont`` (continued-training) one."""
    if language not in LANGUAGES:
        raise ValueError(f"unknown language {language!r}; expected one of {LANGUAGES}")
    return MODELS_PATH / f"{ARCH}_{language}{'_cont' if cont else ''}.pt"


def train_path(language: str) -> Path:
    return TRAIN_PATH / language


def results_csv(language: str) -> Path:
    """Where the docTR fork writes per-sample predictions (``results/<lang>_results.csv``, see docs/DOCTR_FORK.md)."""
    return RESULTS_PATH / f"{language}_results.csv"


RESUME_FILE = model_path(LANGUAGE)
