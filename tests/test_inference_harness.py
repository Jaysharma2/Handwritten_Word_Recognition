"""Tests for src/test.py + src/doctr_runner.py with a fake docTR fork (no torch / docTR needed)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

import config
import doctr_runner
from doctr_runner import PipelineError, build_command, read_predictions

SRC = Path(__file__).resolve().parent.parent / "src"
_spec = importlib.util.spec_from_file_location("hwr_test_script", SRC / "test.py")
test_script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(test_script)

FAKE_DOCTR = r'''
"""Stand-in for the docTR fork's train_pytorch.py --test-only: predicts "P_<file stem>" for every image."""
import argparse, csv, json, os, sys
p = argparse.ArgumentParser()
p.add_argument("arch"); p.add_argument("--val_path"); p.add_argument("--vocab")
a, _ = p.parse_known_args()
mode = os.environ.get("FAKE_MODE", "ordered")
if mode == "fail":
    sys.exit(3)
if mode == "noop":
    sys.exit(0)
labels = json.load(open(os.path.join(a.val_path, "labels.json"), encoding="utf-8"))
names = list(labels)
preds = {n: ("" if n.startswith("b") else "P_" + n.split(".")[0]) for n in names}  # b*.jpg -> empty prediction
os.makedirs("results", exist_ok=True)
with open(os.path.join("results", a.vocab + "_results.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    if mode == "filename":
        w.writerow(["file", "pred", "actual"])
        for n in reversed(names):  # deliberately NOT in labels.json order
            w.writerow([n, preds[n], labels[n]])
    else:
        w.writerow(["pred", "actual"])
        rows = names[:-1] if mode == "short" else names
        for n in rows:
            w.writerow([preds[n], labels[n]])
'''


def _make_image(path: Path) -> None:
    from PIL import Image

    Image.new("RGB", (64, 32), "white").save(path)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    data = tmp_path / "data"
    (data / "images").mkdir(parents=True)
    for name in ("c.jpg", "a.jpg", "b.jpg"):
        _make_image(data / "images" / name)
    (data / "images" / ".DS_Store").write_bytes(b"\0")  # non-image files must be ignored
    script = tmp_path / "fake_train_pytorch.py"
    script.write_text(FAKE_DOCTR, encoding="utf-8")
    model = tmp_path / "model.pt"
    model.write_bytes(b"not a real checkpoint")
    workdir = tmp_path / "work"
    workdir.mkdir()
    argv = [
        "--data",
        str(data),
        "--lang",
        "telugu",
        "--model",
        str(model),
        "--doctr-script",
        str(script),
        "--workdir",
        str(workdir),
        "--results-csv",
        str(workdir / "results" / "telugu_results.csv"),
        "--device",
        "",
    ]
    return {"data": data, "argv": argv, "workdir": workdir, "monkeypatch": monkeypatch}


def _labels(data: Path) -> dict:
    text = (data / "labels.json").read_text(encoding="utf-8")
    return json.loads(text, parse_constant=lambda c: pytest.fail(f"non-standard JSON constant {c}"))


def test_filename_column_maps_by_name_even_if_rows_are_shuffled(setup):
    setup["monkeypatch"].setenv("FAKE_MODE", "filename")
    assert test_script.main(setup["argv"]) == 0
    assert _labels(setup["data"]) == {"a.jpg": "P_a", "b.jpg": "", "c.jpg": "P_c"}
    assert sorted(p.name for p in (setup["data"] / "outputs").iterdir()) == ["a.jpg", "b.jpg", "c.jpg"]


def test_row_order_fallback_uses_sorted_labels_and_keeps_empty_predictions(setup, capsys):
    setup["monkeypatch"].setenv("FAKE_MODE", "ordered")
    assert test_script.main(setup["argv"]) == 0
    labels = _labels(setup["data"])
    assert list(labels) == ["a.jpg", "b.jpg", "c.jpg"]  # deterministic order, .DS_Store ignored
    assert labels == {"a.jpg": "P_a", "b.jpg": "", "c.jpg": "P_c"}  # empty prediction is "" not NaN
    assert "no file-name column" in capsys.readouterr().err


def test_row_count_mismatch_is_an_error(setup, capsys):
    setup["monkeypatch"].setenv("FAKE_MODE", "short")
    assert test_script.main(setup["argv"]) == 1
    assert "has 2 rows but 3 images" in capsys.readouterr().err


def test_docTR_failure_is_reported(setup, capsys):
    setup["monkeypatch"].setenv("FAKE_MODE", "fail")
    assert test_script.main(setup["argv"]) == 1
    assert "exited with status 3" in capsys.readouterr().err


def test_stale_results_csv_is_rejected(setup, capsys):
    stale = setup["workdir"] / "results" / "telugu_results.csv"
    stale.parent.mkdir()
    stale.write_text("pred,actual\nold1,\nold2,\nold3,\n", encoding="utf-8")
    setup["monkeypatch"].setenv("FAKE_MODE", "noop")
    assert test_script.main(setup["argv"]) == 1
    assert "stale" in capsys.readouterr().err


def test_existing_ground_truth_is_not_overwritten_without_force(setup, capsys):
    labels_path = setup["data"] / "labels.json"
    labels_path.write_text(json.dumps({"a.jpg": "truth"}), encoding="utf-8")
    setup["monkeypatch"].setenv("FAKE_MODE", "filename")
    assert test_script.main(setup["argv"]) == 1
    assert "non-empty label" in capsys.readouterr().err
    assert json.loads(labels_path.read_text(encoding="utf-8")) == {"a.jpg": "truth"}
    assert test_script.main([*setup["argv"], "--force"]) == 0


def test_missing_doctr_script_gives_clear_message(setup, capsys):
    argv = list(setup["argv"])
    argv[argv.index("--doctr-script") + 1] = str(setup["workdir"] / "nope.py")
    assert test_script.main(argv) == 1
    err = capsys.readouterr().err
    assert "docTR training script not found" in err
    assert "DOCTR_FORK.md" in err


def test_read_predictions_with_nan_like_cells_and_duplicates(tmp_path):
    csv_path = tmp_path / "r.csv"
    csv_path.write_text("filename,pred\nimages/x.jpg,NaN\ny.jpg,\n", encoding="utf-8")
    # a literal "NaN" prediction stays a string; an empty cell becomes ""
    assert read_predictions(csv_path, ["x.jpg", "y.jpg"]) == {"x.jpg": "NaN", "y.jpg": ""}
    with pytest.raises(PipelineError, match="missing"):
        read_predictions(csv_path, ["x.jpg", "z.jpg"])
    csv_path.write_text("filename,pred\nx.jpg,a\nx.jpg,b\n", encoding="utf-8")
    with pytest.raises(PipelineError, match="duplicate"):
        read_predictions(csv_path, ["x.jpg"])
    csv_path.write_text("prediction\na\n", encoding="utf-8")
    with pytest.raises(PipelineError, match="no 'pred' column"):
        read_predictions(csv_path, ["x.jpg"])


def test_store_image_results_skips_unreadable_images(tmp_path, capsys):
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    _make_image(img_dir / "ok.jpg")
    (img_dir / "broken.jpg").write_bytes(b"not an image")
    n = test_script.store_image_results(img_dir, {"ok.jpg": "క", "broken.jpg": ""}, tmp_path / "out")
    assert n == 1
    assert (tmp_path / "out" / "ok.jpg").is_file()
    assert "skipping unreadable image broken.jpg" in capsys.readouterr().err


def test_build_command_uses_requested_language_and_device():
    cmd = build_command(data_dir=Path("/d"), language="devanagari", model=Path("/m.pt"), device="1", python="py")
    assert cmd[cmd.index("--train_path") + 1] == str(config.train_path("devanagari"))
    assert cmd[cmd.index("--vocab") + 1] == "devanagari"
    assert cmd[-2:] == ["--device", "1"]
    assert "--device" not in build_command(data_dir=Path("/d"), language="tamil", model=Path("/m.pt"), device="")


def test_default_model_follows_language():
    assert config.model_path("tamil").name == "crnn_vgg16_bn_tamil.pt"
    assert config.model_path("telugu", cont=True).name == "crnn_vgg16_bn_telugu_cont.pt"
    with pytest.raises(ValueError):
        config.model_path("bengali")
    for lang in config.LANGUAGES:  # the six committed checkpoints are where config expects them
        assert config.model_path(lang).is_file()
        assert config.model_path(lang, cont=True).is_file()


def test_get_results_skip_run_scores_existing_csv(capsys):
    spec = importlib.util.spec_from_file_location("hwr_get_results", SRC / "get_results.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    csv_path = config.REPO_ROOT / "results" / "telugu_val_results.csv"
    assert module.main(["--skip-run", "--results-csv", str(csv_path)]) == 0
    assert "| telugu_val_results.csv | none | 1000 | 42.50 | 84.11 |" in capsys.readouterr().out
    assert module.main(["--lang", "tamil"]) == 1
    assert "--data is required" in capsys.readouterr().err


def test_subprocess_uses_current_interpreter():
    assert build_command(data_dir=Path("/d"), language="tamil", model=Path("/m.pt"))[0] == sys.executable
    assert doctr_runner.IMAGE_EXTENSIONS[0] == ".jpg"


def test_config_paths_come_from_environment(tmp_path):
    """No machine-specific defaults: everything is inside the repo or overridden by HWR_* variables."""
    import os
    import subprocess

    code = "import config; print(config.model_path('tamil')); print(config.DOCTR_TRAIN_SCRIPT); print(config.LANGUAGE)"
    env = {
        **os.environ,
        "PYTHONPATH": str(SRC),
        "PYTHONDONTWRITEBYTECODE": "1",
        "HWR_MODELS_PATH": str(tmp_path / "m"),
        "HWR_DOCTR_ROOT": str(tmp_path / "fork"),
        "HWR_LANGUAGE": "devanagari",
    }
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    lines = out.stdout.splitlines()
    assert lines[0] == str(tmp_path / "m" / "crnn_vgg16_bn_tamil.pt")
    assert lines[1] == str(tmp_path / "fork" / "references" / "recognition" / "train_pytorch.py")
    assert lines[2] == "devanagari"
    bad = subprocess.run(
        [sys.executable, "-c", "import config"], env={**env, "HWR_LANGUAGE": "klingon"}, capture_output=True
    )
    assert bad.returncode != 0 and b"HWR_LANGUAGE" in bad.stderr
    assert '"/data/' not in (SRC / "config.py").read_text(encoding="utf-8")  # no absolute string literal paths
