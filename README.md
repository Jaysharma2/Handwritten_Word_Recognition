# Handwritten Word Recognition for Indian Languages using CRNN (docTR)

Word-level handwriting recognition for **three Indic scripts: Devanagari (Hindi), Tamil and Telugu**. Each
script has its own CRNN (`crnn_vgg16_bn`: a VGG16-BN feature extractor, a 2-layer BiLSTM and a CTC output layer),
trained with a modified copy of [docTR](https://github.com/mindee/doctr).

The work was done for the [ICDAR 2023 Competition on Indic Handwriting Text Recognition (IHTR 2023)](https://ilocr.iiit.ac.in/ihtr/index.html),
and the [dataset](https://ilocr.iiit.ac.in/ihtr/dataset.html) comes from that competition. The competition covered
**10** Indic languages. This repository contains models and results for **3** of them.

> **Code layout (read this first).** The notebooks in `notebooks/` and `experiments/` are the **original,
> unmodified** exploratory notebooks. They are kept with their saved outputs as a historical record and have known bugs
> (listed in [Limitations](#limitations)). The maintained, tested code is in **`src/`**:
>
> | Original notebook / script | Maintained module (CLI) |
> |---|---|
> | `notebooks/01_preprocessing.ipynb`, `make_dataset` in `03_*` | `src/data_prep.py` (IHTR split → docTR `images/` + `labels.json`) |
> | `notebooks/02_vocab_creation.ipynb` | `src/vocab.py` (+ `src/text_norm.py`: NFC normalisation, script regexes) |
> | `skewCorrection` / `imagePre` in `notebooks/03_*` | `src/preprocess.py` (Otsu, erosion, guarded Hough deskew) |
> | `notebooks/04_Evaluation_Results.ipynb` (`fastwer`) | `src/metrics.py`, `src/get_results.py` (code-point CER/WER, legacy byte CER) |
> | `src/test.py` | `src/test.py` (rewritten: filename-safe mapping, clear errors), `src/doctr_runner.py` |
> | — | `src/ctc.py` (greedy CTC decoder, optional lexicon decoding), `src/inspect_checkpoint.py` |

## What this repository is / is not

**It is:** six trained checkpoints (`models/`, two per script), the per-script character inventories and word lists
(`dataset/`), per-word validation predictions (`results/`), sample predictions (`test_samples/`), the preprocessing,
vocabulary and evaluation code, and a test suite that needs no data or GPU.

**It is not:**
- **Self-contained.** Training and inference ran through a **modified docTR fork that is not committed** (the
  `doctr/` folder is git-ignored). The vocab strings used for training are not committed either, and they differ
  from `dataset/*/vocab.txt` (see [docs/DOCTR_FORK.md](docs/DOCTR_FORK.md)). As a result, the checkpoints cannot be
  decoded from this repository alone.
- A 10-language system, a full-page OCR pipeline (inputs are cropped word images), or a pretrained-backbone model.
  The documented training command trains from scratch; ImageNet pre-training is not verified.

## Method

1. **Data conversion**: IHTR split files (`<image path> <label>`) are converted to docTR's
   `images/` + `labels.json` layout (`src/data_prep.py`).
2. **Optional image preprocessing** (`src/preprocess.py`): greyscale → Otsu binarisation → 5×5 erosion (thickens
   strokes) → Hough-line deskew. `TODO(you):` state whether the released models were trained on raw images
   (what `01_preprocessing` produced) or on preprocessed ones. There is no ablation in this repository.
3. **Vocabulary** (`src/vocab.py`): characters of each script's Unicode block found in the train + validation
   labels, with words longer than 32 code points skipped (the CRNN emits 32 frames).
4. **Model**: docTR `crnn_vgg16_bn`, CTC loss, greedy CTC decoding. Output classes per checkpoint: 216 / 145 / 174
   (Devanagari / Tamil / Telugu), read from the checkpoints with `python src/inspect_checkpoint.py models/*.pt`.
5. **Training** (README command, run with the fork): `--epochs 100 --b 1024 --lr 0.01`, no `--pretrained`.
   `TODO(you):` epochs actually run, the meaning of the `_cont` checkpoints, augmentations and input size
   (see [docs/DOCTR_FORK.md](docs/DOCTR_FORK.md) §3).

Started from docTR's reference recognition training script (`references/recognition/train_pytorch.py`,
[mindee/doctr](https://github.com/mindee/doctr), Apache-2.0), which was modified for these vocabularies and to write
per-sample predictions.

## Results

**1,000 validation words per script**, recomputed from the committed prediction files with:

```bash
python src/metrics.py results/devanagari_val_results.csv results/tamil_val_results.csv results/telugu_val_results.csv
```

| Script | Exact-match WRR | CRR, Unicode code points | CRR, grapheme clusters¹ | *Legacy CRR, UTF-8 bytes (as produced by fastwer)* |
|---|---|---|---|---|
| Devanagari | 45.10 % | 76.72 % | 65.84 % | *86.20 %* |
| Tamil | 66.90 % | 90.68 % | 85.49 % | *94.37 %* |
| Telugu | 42.50 % | 84.11 % | 74.18 % | *90.56 %* |

- CRR = 100 − CER, with CER = Σ edit distance / Σ reference length (corpus level). WRR = share of words predicted
  exactly. Labels and predictions are not Unicode-normalised. With `--normalize NFC`, Devanagari becomes 45.30 % WRR and
  76.80 % code-point CRR, and the other scripts are unchanged (see [docs/UNICODE.md](docs/UNICODE.md)).
- ¹ Grapheme clusters from `regex` 2026.9.29 (Unicode 16.0). Older versions split conjuncts differently.
- **Legacy column.** The original notebook (`notebooks/04_Evaluation_Results.ipynb`) used `fastwer`, which computes
  edit distance over **UTF-8 bytes** (3 bytes per Indic code point). That inflates the character score. Its Telugu
  output (cell 7: 90.5647 = 100 − 9.4353; cell 12: CER 9.4353, WER 57.5) is reproduced exactly by the legacy column
  (`tests/test_metrics.py`). Do not quote it as a CRR.
- **Provenance and caveats.** The Telugu CSV comes from the non-`_cont` checkpoint (it matches notebook 04 cell 12,
  "saved pt file"). For the Devanagari and Tamil CSVs the checkpoint is not recorded: `TODO(you)`. The notebook's
  Devanagari outputs (cells 9–10: byte CER 16.27 / 15.42, WER 48.6 / 48.5) do **not** match the committed
  Devanagari CSV, so they come from a different run. The README previously reported "up to 51.5 % WRR". That is
  100 − 48.5 from the Devanagari saved-checkpoint output (`notebooks/04_Evaluation_Results.ipynb` cell 10), a
  different run from the committed CSV, so it cannot be reproduced from the files in this repository.
- `TODO(you):` the previous README also claimed "90.42 % CRR". That number does not appear anywhere in this
  repository. Add its source (for example, the official leaderboard and its metric definition) or drop it.
- `TODO(you):` the previous README stated "6th place in the IHTR competition". Link the
  [leaderboard](https://ilocr.iiit.ac.in/ihtr/leaderboard.html) entry or a screenshot (team name, track, metric)
  before restating it.
- If the same 1,000 words were also used to select checkpoints, these numbers are optimistic. `TODO(you):` confirm.

## Installation

```bash
git clone https://github.com/Jaysharma2/Handwritten_Word_Recognition.git
cd Handwritten_Word_Recognition
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt        # numpy, opencv-python-headless, Pillow, regex (+ pytest, ruff)
```

Requirements: Python ≥ 3.10 (tested locally on 3.14; CI runs 3.10 and 3.12). To re-run the original notebooks, also
install `requirements-notebooks.txt` (`fastwer` needs a C++ compiler). Training and inference need the docTR fork
(PyTorch + docTR, versions `TODO(you)`; see [docs/DOCTR_FORK.md](docs/DOCTR_FORK.md)). Stock docTR is not a drop-in
replacement: the scripts expect the fork's vocab entries named `devanagari`, `tamil` and `telugu` (exact content
unknown) and its per-sample `results/<lang>_results.csv` output.

## Usage

Commands marked ✅ were run while preparing this README. ⚠️ means not runnable here (needs the fork, data or a GPU).

```bash
pytest -q && ruff check .                                     # ✅ 87 tests, no data/GPU needed
python src/metrics.py results/*_val_results.csv [--normalize NFC]  # ✅ the results table above
python src/get_results.py --skip-run --results-csv results/telugu_val_results.csv   # ✅ score an existing CSV
python src/inspect_checkpoint.py models/*.pt                  # ✅ classes per checkpoint (nothing is unpickled)

# ✅ (on sample/synthetic inputs) dataset conversion, optional preprocessing, vocabulary
python src/data_prep.py --split path/to/train.txt --src-root path/to/split_root --out data/telugu/train [--preprocess]
python src/vocab.py --labels path/to/train.txt path/to/val.txt --script telugu --out dataset/telugu_nfc

# ⚠️ needs the docTR fork in ./doctr (or HWR_DOCTR_SCRIPT=/path/to/train_pytorch.py) and a CUDA device
python src/test.py --data path/to/words --lang telugu --model models/crnn_vgg16_bn_telugu.pt   # words/images/*.jpg
python src/get_results.py --data path/to/validation/telugu --lang telugu --model models/crnn_vgg16_bn_telugu.pt
python doctr/references/recognition/train_pytorch.py crnn_vgg16_bn --train_path path/to/train/ \
  --val_path path/to/val/ --vocab tamil --epochs 100 --b 1024 --device 0 --lr 0.01
```

- `src/test.py` writes `<data>/labels.json` (empty labels, sorted file names), runs the fork with `--test-only`, and maps
  predictions back **by file name** if the fork's CSV has a file-name column. Otherwise it matches rows to the
  sorted file list after checking the row count. It then writes the predictions to `labels.json` and draws them on
  the images in `<data>/outputs/`. It refuses to overwrite a `labels.json` that holds non-empty labels unless you
  pass `--force`, and it stops with a clear error if the fork fails or leaves a stale CSV. `test_samples/*/labels.json`
  hold predictions made by the original script.
- Paths are configured in `src/config.py` and can be overridden with `HWR_DATA_ROOT`, `HWR_TRAIN_PATH`,
  `HWR_MODELS_PATH`, `HWR_RESULTS_PATH`, `HWR_DOCTR_SCRIPT`, `HWR_DEVICE`, `HWR_LANGUAGE` and `HWR_FONT`, or with CLI flags.

## Limitations

- The checkpoints need the fork **and** the exact training vocab strings (216 / 145 / 174 classes vs 107 / 71 / 86
  characters in `vocab.txt`). The evidence and hypotheses are in [docs/DOCTR_FORK.md](docs/DOCTR_FORK.md).
- Labels are not NFC-normalised (241 Devanagari and 38 Tamil unique words change under NFC), and the Devanagari vocab
  contains both the precomposed and the base + nukta forms of the same letters. The script regexes truncate labels at
  a hyphen, although the model emits hyphens. See [docs/UNICODE.md](docs/UNICODE.md). New code normalises explicitly;
  the committed `dataset/*` files are left as they were generated.
- The evaluation set is small (1,000 words per script), and checkpoint selection may have used the same set.
- Known bugs in the original notebooks, fixed in the `src/` equivalents: a duplicate `os.makedirs` in
  `01_preprocessing` cell 3; an undefined `sets` loop variable, O(n²) list membership and hash-order-dependent
  `vocab.txt` in `02_vocab_creation` cell 8; `labels.json` rewritten for every image in `make_dataset`; deskew that can
  rotate a word by about 90° when vertical strokes dominate, plus a crash when no line is found; byte-level CER in `04`.
  Some saved outputs are stale (e.g. `03_Dataset_methods` cell 19 prints mean≈0 / std≈1 although standardisation is
  commented out).
- `src/ctc.py:lexicon_decode` is **experimental**. It was not evaluated on real logits, and `unique_words.txt`
  includes validation words, so it must not be scored on the validation set.
- **Large files:** the six checkpoints (~63 MB each) are stored directly in git. `TODO(you):` move future checkpoints to
  Git LFS or GitHub release assets (history was not rewritten).

## Contributors

`TODO(you):` list the team members and what each contributed.

## License and credits

Code: MIT (see [LICENSE](LICENSE)). Dataset: [IHTR 2023](https://ilocr.iiit.ac.in/ihtr/dataset.html) (not
redistributed here; see the organisers' terms). Training framework: [docTR](https://github.com/mindee/doctr) by Mindee
(Apache-2.0). `font.ttf` is *Akshar Unicode* v0.8 (© 2005 Kamban Software, "All rights reserved", according to its
name table). It is **not** covered by the MIT license. `TODO(you):` confirm that it may be redistributed, or replace it
with an openly licensed font such as Noto Sans Devanagari / Tamil / Telugu (SIL OFL).
