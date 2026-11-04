# The docTR fork: what this repository depends on, and what is still unknown

Training and inference were run with a **modified copy of [mindee/doctr](https://github.com/mindee/doctr)**
cloned into `./doctr/`. That folder is listed in `.gitignore`, so **the fork is not part of this repository**,
and neither are the exact vocab strings the checkpoints were trained with. Without these, the six
checkpoints in `models/` cannot be loaded and decoded reliably. This page records what can be inferred from
the files that *are* committed, and marks with `TODO(you):` what only the owner can fill in.

## 1. Version and diff (unknown, owner must record)

| Item | Value |
|---|---|
| Upstream repository | https://github.com/mindee/doctr (Apache-2.0) |
| Base version / commit of the fork | `TODO(you):` output of `git -C doctr log -1 --format='%H %ad'` and `git -C doctr describe --tags` |
| Fork changes | `TODO(you):` commit the patch: `git -C doctr diff <base-commit> > docs/doctr_fork.patch` |
| PyTorch / torchvision / CUDA versions used | `TODO(you):` from the training environment (`pip freeze`) |
| Python | 3.10.6 according to the notebooks' kernel metadata (not necessarily the training environment) |

What the committed checkpoints show (read with `python src/inspect_checkpoint.py models/*.pt`, which
does **not** unpickle anything): each file is a PyTorch zip archive (format `version` 3) holding a plain `state_dict`
(the archive has 96 entries: `data.pkl`, `version` and 94 tensor storages) saved from `cuda:1`. Load it with `map_location="cpu"`.

## 2. What `src/test.py` and `src/get_results.py` expect from the fork

These scripts treat the fork as a black box and call (see `src/doctr_runner.py`):

```
python doctr/references/recognition/train_pytorch.py crnn_vgg16_bn \
    --train_path <data>/trainset/<lang> --val_path <folder> --epochs 1 -b 1 --test-only \
    --vocab <lang> --resume <checkpoint> [--device <idx>]
```

1. `--vocab devanagari|tamil|telugu` must be valid vocab names. Stock docTR has no vocab entries with
   these names as far as I know, so the fork presumably added them to `doctr/datasets/vocabs.py`.
   `TODO(you):` confirm, and paste the three strings into section 4.
2. `--val_path <folder>` must contain `images/` and `labels.json`. The fork must accept empty labels, because
   `src/test.py` writes `""` for unlabelled images. The original script did the same, and its outputs are in
   `test_samples/`.
3. The fork must write **`results/<lang>_results.csv`** (relative to its working directory; `src/*.py` run it from
   the repository root) with one row per image and the columns `pred,actual`. The committed
   `results/*_val_results.csv` have this format. As far as I know, stock docTR's reference script prints aggregate
   metrics but does not write per-sample predictions. `TODO(you):` confirm against the diff.
4. **Recommended fork change:** add a file-name column (`file`, `filename` or `image`; see
   `doctr_runner.FILENAME_COLUMNS`). With it, `src/test.py` joins predictions to images **by name**. Without it,
   rows are matched to the sorted image list after a row-count check. That fallback is only correct if the fork
   iterates `labels.json` in order (validation loader without shuffling). `TODO(you):` implement it in the fork's
   evaluation loop. In docTR's `RecognitionDataset` the file names are in `dataset.data[i][0]`, in the same order
   as the sequential validation loader when the batch size is 1.

## 3. Training configuration (owner must fill in)

| Item | What the repository shows | Owner input |
|---|---|---|
| Architecture | `crnn_vgg16_bn` (checkpoint keys/shapes: VGG16-BN features, 2-layer BiLSTM with hidden size 128, linear 256 → C) | — |
| Initialisation | README command has no `--pretrained` → from scratch | `TODO(you):` confirm. The old README said "VGG16 pre-trained on ImageNet", which is unverified |
| Input size | not recorded. In the stock reference script `--input_size` (height) defaults to 32 and images are resized to height × 4·height; verify in the fork | `TODO(you):` `--input_size` used |
| Epochs | README: "up to 100" (`--epochs 100`) | `TODO(you):` epochs actually run per checkpoint, and what `_cont` ("continued") means |
| Batch size / LR | README: `--b 1024`, `--lr 0.01` | `TODO(you):` optimizer, scheduler, weight decay |
| Augmentations | old README: "cropping, rotation, scaling" (no code in this repo) | `TODO(you):` the fork's train transforms |
| Training images | `notebooks/01_preprocessing.ipynb` copies **raw** images (Tamil: 87,334 images from `trainset_big`); `notebooks/03_*` can write Otsu/eroded/deskewed images | `TODO(you):` raw or preprocessed, and which train set (`trainset` vs `trainset_big`) per language |
| Validation set for checkpoint selection | `validationset_small` appears in `02_vocab_creation` | `TODO(you):` was the same 1,000-word set used to pick checkpoints *and* to produce `results/*_val_results.csv`? If so, those numbers are optimistic |
| Which checkpoint produced each CSV | Telugu CSV = the non-`_cont` checkpoint (its byte-level CER equals the "saved pt file" output, notebook 04 cell 12); Devanagari/Tamil unknown | `TODO(you):` |

## 4. The vocab used for training ≠ `dataset/*/vocab.txt`

| Script | Output classes C (checkpoint `linear.bias`) | `vocab.txt` characters | 2 × `vocab.txt` | C − 1 |
|---|---|---|---|---|
| Devanagari | 216 | 107 | 214 | 215 |
| Tamil | 145 | 71 | 142 | 144 |
| Telugu | 174 | 86 | 172 | 173 |

docTR's CRNN has `len(vocab) + 1` outputs: one per vocab entry plus the CTC blank, which is the **last** index. So the
training vocab strings had 215 / 144 / 173 entries, about twice the number of characters in `vocab.txt`.

**Evidence collected** (all commands run on the committed files):

1. *Untrained rows in the output layer.* A class that is never a CTC target only ever gets pushed down, so its
   weight row stays small. `python src/inspect_checkpoint.py models/*.pt` splits the C − 1 non-blank rows by the
   largest gap in their L2 norms, and the split is clean (e.g. Telugu: 2.47 → 6.29):

   | checkpoint | trained-like rows | untrained-like rows | untrained rows |
   |---|---|---|---|
   | devanagari, devanagari_cont | 108 | 107 | exactly the odd indices 1, 3, …, 213 |
   | telugu, telugu_cont | 87 | 86 | exactly the odd indices 1, 3, …, 171 |
   | tamil, tamil_cont | 72 | 72 | 1, 2, then even indices 4, 6, …, 142 (trained: 0, then odd 3, …, 143) |

2. *The model emits a character that `vocab.txt` cannot contain.* The Devanagari predictions in
   `results/devanagari_val_results.csv` contain `-` nine times, including the exact match for the label `शुभ-सूचना`.
   The regex in `02_vocab_creation.ipynb` (`[ऀ-ॿ]+`) cannot produce a hyphen (see `docs/UNICODE.md`).

**Hypotheses** (not proven; the actual strings are needed to settle this):

- **H1 (best supported): one never-used separator between characters.** If the vocab string was the
  *space-separated* content of a `vocab.txt`-style file, every second entry is a space. Labels never contain
  spaces, so those classes are never targets. This predicts an alternating trained/untrained pattern with
  n trained rows and n − 1 untrained rows (2n − 1 entries). That is exactly what Devanagari (n = 108) and
  Telugu (n = 87) show, each one character more than `vocab.txt`. For Devanagari the extra character is
  consistent with `-` (point 2). Tamil has n = 72 trained rows (also one more than `vocab.txt`) plus one additional
  untrained entry at index 1 or 2. That entry could be a character absent from the training labels or a second
  separator; the data cannot tell.
- **H2 (not supported): docTR's built-in sets (digits, punctuation, Latin) appended to the script characters.**
  That would produce one *contiguous* block of untrained rows, not an alternating pattern. The differences
  C − 1 − |vocab.txt| = 108 / 73 / 87 also vary by language, which a shared appended set would not cause.

**Consequences**

- Decoding these checkpoints with `"".join(vocab.txt)` or with the space-separated file maps most classes to the wrong
  character. `src/ctc.py:greedy_decode` refuses a vocab whose length is not C − 1.
- Under H1, class `2k` is the k-th character of the training string. The **order** of that string is unknown. If it
  was derived from a `vocab.txt` written from a Python `set`, its order is arbitrary and is **not** the committed
  order. For this reason the committed `dataset/*/vocab.txt` files were left untouched (not re-sorted).
- About half of each output layer is wasted on separator classes. That costs parameters, and probably accuracy
  too, because the separators still take part in the softmax.

`TODO(you):` paste the exact vocab strings, for example as `models/<checkpoint>.vocab.json` sidecars:
`{"vocab": "<string>", "len": 215}`. Print them with
`python -c "from doctr.datasets import VOCABS; import json; print(json.dumps({k: VOCABS[k] for k in ['devanagari','tamil','telugu']}, ensure_ascii=False))"`
inside the fork.

**For new training:** build the vocab with `python src/vocab.py ...` and pass the *separator-free* string
`vocab.doctr_vocab_string(chars)` (see `src/vocab.py`). Store it next to the checkpoint.

## 5. Large files

The six checkpoints (~63 MB each, ~380 MB total) are committed directly to git. History was **not** rewritten.
`TODO(you):` for future versions, use Git LFS (`git lfs track "models/*.pt"`) or attach the checkpoints
to a GitHub release and download them in a script.
