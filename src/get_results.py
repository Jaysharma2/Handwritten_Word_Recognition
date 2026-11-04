"""Evaluate a checkpoint on a *labelled* folder and report code-point CER/WER (plus the legacy byte-level CER).

Two modes:

* full run - executes the docTR fork's ``train_pytorch.py --test-only`` on ``--data`` (which must contain
  ``images/`` and a ground-truth ``labels.json``), then scores the ``pred,actual`` CSV it writes::

      python src/get_results.py --data path/to/validation/telugu --lang telugu \\
          --model models/crnn_vgg16_bn_telugu.pt

* scoring only - no docTR needed; scores an existing CSV (this is how the README numbers were produced)::

      python src/get_results.py --skip-run --results-csv results/telugu_val_results.csv

Metric definitions are in ``src/metrics.py``. The "legacy" column reproduces what ``fastwer`` reported in
``notebooks/04_Evaluation_Results.ipynb`` (edit distance over UTF-8 bytes) and must not be used as a CRR.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import config
import metrics
from doctr_runner import PipelineError, build_command, check_inputs, run_doctr


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run docTR --test-only on a labelled folder and/or score its pred,actual CSV.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data", type=Path, default=None, help="labelled folder with images/ and labels.json")
    parser.add_argument("--lang", choices=config.LANGUAGES, default=config.LANGUAGE, help="script / vocab name")
    parser.add_argument("--model", type=Path, default=None, help="checkpoint (default: models/crnn_vgg16_bn_<lang>.pt)")
    parser.add_argument("--doctr-script", type=Path, default=config.DOCTR_TRAIN_SCRIPT, help="fork's train_pytorch.py")
    parser.add_argument("--train-path", type=Path, default=None, help="--train_path for docTR (default: per language)")
    parser.add_argument("--results-csv", type=Path, default=None, help="CSV the fork writes (default: per language)")
    parser.add_argument("--workdir", type=Path, default=config.REPO_ROOT, help="working directory for the docTR run")
    parser.add_argument("--device", default=config.DEVICE, help="CUDA device index for docTR ('' to omit)")
    parser.add_argument("--skip-run", action="store_true", help="only score an existing --results-csv")
    parser.add_argument("--normalize", default="none", choices=metrics.NORMALIZATIONS, help="Unicode normalisation")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    results_csv = (args.results_csv or config.results_csv(args.lang)).resolve()
    try:
        if not args.skip_run:
            if args.data is None:
                raise PipelineError("--data is required unless --skip-run is given")
            data_dir = args.data.resolve()
            model = (args.model or config.model_path(args.lang)).resolve()
            check_inputs(data_dir=data_dir, model=model, doctr_script=args.doctr_script)
            if not (data_dir / "labels.json").is_file():
                raise PipelineError(f"{data_dir / 'labels.json'} not found: a labelled folder is required")
            cmd = build_command(
                data_dir=data_dir,
                language=args.lang,
                model=model,
                doctr_script=args.doctr_script.resolve(),
                train_path=args.train_path.resolve() if args.train_path else None,
                device=args.device,
            )
            run_doctr(cmd, results_csv=results_csv, cwd=args.workdir.resolve())
        if not results_csv.is_file():
            raise PipelineError(f"results CSV not found: {results_csv}")
        try:
            preds, refs = metrics.read_results_csv(results_csv)
            report = metrics.evaluate(preds, refs, results_csv.name, args.normalize)
        except ValueError as exc:
            raise PipelineError(str(exc)) from exc
    except PipelineError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(metrics.format_markdown([report]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
