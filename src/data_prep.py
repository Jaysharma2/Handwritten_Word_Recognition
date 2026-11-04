"""Convert an IHTR split into docTR's recognition format (``images/`` + ``labels.json``).

Script version of ``notebooks/01_preprocessing.ipynb`` (copy raw images) and of ``make_dataset`` in
``notebooks/03_dataset_processing.ipynb`` (``--preprocess``: Otsu + erosion + deskew, see ``preprocess.py``).

Fixes relative to the notebooks:

* ``images/`` is created with ``exist_ok`` - the notebook called ``os.makedirs(dest_path)`` twice, so on a fresh
  destination the second call raised ``FileExistsError`` and ``images/`` was never created;
* ``labels.json`` is written **once** after the loop (``make_dataset`` rewrote the whole file for every image:
  O(n^2) I/O, ~16 images/s on 69,853 images);
* labels are Unicode-normalised (``--normalize NFC`` by default, ``none`` reproduces the notebooks);
* missing / unreadable images raise a clear error (or are skipped with ``--skip-missing``);
* split files are parsed by splitting on the first space (no pandas type inference).

Example::

    python src/data_prep.py --split /data/IHTR/trainset/tamil/train.txt --src-root /data/IHTR/trainset/tamil \\
        --out data/tamil/train --rename-dir train=images
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path, PurePosixPath

from text_norm import NORMALIZATION_FORMS, normalize_label


def read_split_file(path: str | Path) -> list[tuple[str, str]]:
    """``(relative image path, label)`` pairs from an IHTR ``train.txt``/``val.txt`` (``<path> <label>`` lines)."""
    items = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\r\n")
            if line.strip():
                rel, _, label = line.partition(" ")
                items.append((rel, label))
    return items


def rename_component(rel_path: str, old: str, new: str) -> str:
    """Replace a whole path component (the notebook used ``str.replace("train", "images")`` on the full path)."""
    parts = [new if part == old else part for part in PurePosixPath(rel_path).parts]
    return str(PurePosixPath(*parts))


def write_labels_json(labels: dict[str, str], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(labels, handle, ensure_ascii=False, indent=4)
        handle.write("\n")


def convert_split(
    items: Iterable[tuple[str, str]],
    src_root: str | Path,
    dest_dir: str | Path,
    *,
    normalization: str | None = "NFC",
    preprocess: bool = False,
    ext: str | None = None,
    name_prefix: str = "",
    rename_dir: tuple[str, str] | None = None,
    limit: int | None = None,
    skip_missing: bool = False,
) -> dict[str, str]:
    """Copy (or preprocess) images to ``dest_dir/images/<prefix><i><ext>`` and write ``dest_dir/labels.json`` once."""
    src_root, dest_dir = Path(src_root), Path(dest_dir)
    img_dir = dest_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    if preprocess:
        import cv2

        from preprocess import load_image, preprocess_image

    labels: dict[str, str] = {}
    skipped = 0
    for index, (rel, label) in enumerate(items):
        if limit is not None and index >= limit:
            break
        if rename_dir:
            rel = rename_component(rel, *rename_dir)
        src = src_root / rel
        name = f"{name_prefix}{index}{ext or src.suffix or '.jpg'}"
        try:
            if preprocess:
                if not cv2.imwrite(str(img_dir / name), preprocess_image(load_image(src))):
                    raise OSError(f"cv2.imwrite failed for {img_dir / name}")
            else:
                shutil.copy2(src, img_dir / name)
        except FileNotFoundError:
            if not skip_missing:
                raise FileNotFoundError(f"image not found or unreadable: {src} (use --skip-missing to skip)") from None
            skipped += 1
            continue
        labels[name] = normalize_label(label, normalization)
    write_labels_json(labels, dest_dir / "labels.json")
    if skipped:
        print(f"WARNING: skipped {skipped} missing/unreadable images", file=sys.stderr)
    return labels


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert an IHTR split file into docTR's images/ + labels.json layout.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--split", required=True, help="IHTR split file (<relative image path> <label> per line)")
    parser.add_argument("--src-root", required=True, help="folder the image paths in --split are relative to")
    parser.add_argument("--out", required=True, help="destination folder (images/ and labels.json are created)")
    parser.add_argument("--normalize", default="NFC", choices=NORMALIZATION_FORMS, help="Unicode normalisation")
    parser.add_argument("--preprocess", action="store_true", help="Otsu + 5x5 erosion + deskew instead of copying")
    parser.add_argument("--ext", default=None, help="output extension, e.g. .png (default: keep source extension)")
    parser.add_argument("--name-prefix", default="", help="prefix of the new file names (03_* used 'img_')")
    parser.add_argument("--rename-dir", default=None, help="OLD=NEW path component rewrite, e.g. train=images")
    parser.add_argument("--limit", type=int, default=None, help="only convert the first N items")
    parser.add_argument("--skip-missing", action="store_true", help="skip missing/unreadable images with a warning")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    rename = None
    if args.rename_dir:
        old, sep, new = args.rename_dir.partition("=")
        if not sep or not old or not new:
            print("ERROR: --rename-dir expects OLD=NEW", file=sys.stderr)
            return 2
        rename = (old, new)
    try:
        labels = convert_split(
            read_split_file(args.split),
            args.src_root,
            args.out,
            normalization=args.normalize,
            preprocess=args.preprocess,
            ext=args.ext,
            name_prefix=args.name_prefix,
            rename_dir=rename,
            limit=args.limit,
            skip_missing=args.skip_missing,
        )
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {len(labels)} images and {Path(args.out) / 'labels.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
