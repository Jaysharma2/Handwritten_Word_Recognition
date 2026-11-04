"""Recognise every word image in ``<data>/images/`` with a trained docTR CRNN and save the predictions.

Pipeline (same evaluation path as the original script, made fail-loud):

1. write ``<data>/labels.json`` with an empty label for every image, keys in **sorted** file-name order
   (docTR's dataset needs a label file); an existing file with non-empty labels is never overwritten without
   ``--force`` because it may hold ground truth;
2. run the docTR fork's ``train_pytorch.py --test-only`` (``check=True``; a missing/stale results CSV is an error);
3. map predictions to files by the CSV's file-name column if present, otherwise by labels.json order after a
   row-count check (see ``doctr_runner.read_predictions``); empty predictions stay ``""`` (never NaN);
4. overwrite ``<data>/labels.json`` with the predictions (original behaviour; see ``test_samples/*/labels.json``)
   and draw each prediction on a copy of its image in ``<data>/outputs/``.

Example::

    python src/test.py --data test_samples/sample1 --lang telugu --model models/crnn_vgg16_bn_telugu.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import config
from doctr_runner import PipelineError, build_command, check_inputs, list_images, read_predictions, run_doctr


def write_placeholder_labels(data_dir: Path, files: Sequence[str], force: bool = False) -> Path:
    """Write ``labels.json`` with an empty label per image (sorted keys); refuse to clobber real labels."""
    labels_path = data_dir / "labels.json"
    if labels_path.exists() and not force:
        try:
            existing = json.loads(labels_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise PipelineError(f"{labels_path} is not valid JSON ({exc}); pass --force to replace it") from exc
        non_empty = sum(1 for v in existing.values() if v) if isinstance(existing, dict) else len(existing)
        if non_empty:
            raise PipelineError(
                f"{labels_path} already has {non_empty} non-empty label(s) (ground truth or earlier predictions). "
                "Use src/get_results.py for labelled data, or pass --force to overwrite it."
            )
    write_json(labels_path, {name: "" for name in files})
    return labels_path


def write_json(path: Path, mapping: Mapping[str, str]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(dict(mapping), handle, ensure_ascii=False, indent=4, allow_nan=False)
        handle.write("\n")


def store_image_results(
    img_dir: Path, predictions: Mapping[str, str], out_dir: Path, font_path: Path = config.FONT_PATH, size: int = 40
) -> int:
    """Draw each prediction in red at the top-left of its image and save it to ``out_dir``; returns #images written.

    Uses Pillow + a TrueType font because OpenCV's Hershey fonts cannot render Indic scripts. Complex-script
    shaping (conjuncts, pre-base vowel signs) is only correct if Pillow was built with libraqm.
    """
    from PIL import Image, ImageDraw, ImageFont

    if not font_path.is_file():
        raise PipelineError(f"font not found: {font_path} (set --font or HWR_FONT)")
    font = ImageFont.truetype(str(font_path), size=size, encoding="unic")  # loaded once, not per image
    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for name, text in predictions.items():
        try:
            with Image.open(img_dir / name) as img:
                canvas = img.convert("RGB")
        except OSError as exc:
            print(f"WARNING: skipping unreadable image {name}: {exc}", file=sys.stderr)
            continue
        ImageDraw.Draw(canvas).text((10, 10), text or "", font=font, fill=(255, 0, 0))
        canvas.save(out_dir / name)
        written += 1
    return written


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a trained docTR CRNN on <data>/images and save predictions + annotated images.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data", type=Path, required=True, help="folder containing images/ (labels.json is written)")
    parser.add_argument("--lang", choices=config.LANGUAGES, default=config.LANGUAGE, help="script / vocab name")
    parser.add_argument("--model", type=Path, default=None, help="checkpoint (default: models/crnn_vgg16_bn_<lang>.pt)")
    parser.add_argument("--doctr-script", type=Path, default=config.DOCTR_TRAIN_SCRIPT, help="fork's train_pytorch.py")
    parser.add_argument("--train-path", type=Path, default=None, help="--train_path for docTR (default: per language)")
    parser.add_argument("--results-csv", type=Path, default=None, help="CSV the fork writes (default: per language)")
    parser.add_argument("--workdir", type=Path, default=config.REPO_ROOT, help="working directory for the docTR run")
    parser.add_argument("--device", default=config.DEVICE, help="CUDA device index for docTR ('' to omit)")
    parser.add_argument("--font", type=Path, default=config.FONT_PATH, help="TrueType font able to render the script")
    parser.add_argument("--no-draw", action="store_true", help="do not write annotated images")
    parser.add_argument("--force", action="store_true", help="overwrite an existing labels.json with real labels")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    data_dir = args.data.resolve()
    model = (args.model or config.model_path(args.lang)).resolve()
    results_csv = (args.results_csv or config.results_csv(args.lang)).resolve()
    try:
        check_inputs(data_dir=data_dir, model=model, doctr_script=args.doctr_script)
        files = list_images(data_dir / "images")
        if not files:
            raise PipelineError(f"no images found in {data_dir / 'images'}")
        labels_path = write_placeholder_labels(data_dir, files, force=args.force)
        cmd = build_command(
            data_dir=data_dir,
            language=args.lang,
            model=model,
            doctr_script=args.doctr_script.resolve(),
            train_path=args.train_path.resolve() if args.train_path else None,
            device=args.device,
        )
        run_doctr(cmd, results_csv=results_csv, cwd=args.workdir.resolve())
        predictions = read_predictions(results_csv, files)
        write_json(labels_path, predictions)
        print(f"Wrote {len(predictions)} predictions to {labels_path}")
        if not args.no_draw:
            n = store_image_results(data_dir / "images", predictions, data_dir / "outputs", args.font)
            print(f"Wrote {n} annotated images to {data_dir / 'outputs'}")
    except PipelineError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
