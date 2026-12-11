import json

import cv2
import numpy as np
import pytest

import data_prep
import preprocess
from preprocess import binarize, deskew, erode, estimate_skew, preprocess_image, rotate, skew_from_thetas


def text_line(width=400, height=120):
    """Synthetic word image: dark text with a headline (like the Devanagari shirorekha) on white paper."""
    img = np.full((height, width), 255, np.uint8)
    cv2.putText(img, "Handwriting", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 0, 4)
    cv2.line(img, (20, 40), (380, 40), 0, 4)
    return img


def vertical_strokes(width=200, height=120):
    """Only vertical edges: Hough normals at theta ~ 0 / ~179 degrees (the wrap-around case)."""
    img = np.full((height, width), 255, np.uint8)
    for x in range(30, 180, 25):
        cv2.line(img, (x, 15), (x, 105), 0, 4)
    return img


@pytest.mark.parametrize("angle", [-15, -10, -5, -2, 3, 7, 12])
def test_skew_estimate_on_synthetic_rotated_lines(angle):
    rotated = rotate(text_line(), angle)  # counter-clockwise by `angle`
    estimate = estimate_skew(rotated)
    assert estimate is not None
    assert estimate == pytest.approx(-angle, abs=1.5)  # the correction undoes the rotation
    corrected, applied = deskew(rotated)
    assert applied == estimate
    residual = estimate_skew(corrected)
    assert residual is not None and abs(residual) <= 1.5


def test_vertical_strokes_are_not_rotated_by_90_degrees():
    """Regression: the notebook's median over all lines gave theta {0, 1, 179} -> rotation of -89 degrees."""
    img = vertical_strokes()
    lines = cv2.HoughLines(cv2.Canny(img, 50, 150, apertureSize=3), 1, np.pi / 180, 50)
    legacy_rotation = np.median(np.degrees(lines[:, 0, 1])) - 90  # what skewCorrection() applied
    assert abs(legacy_rotation) > 80
    assert estimate_skew(img) is None
    out, applied = deskew(img)
    assert applied == 0.0
    np.testing.assert_array_equal(out, img)


def test_theta_wrap_around_near_0_and_180_degrees():
    deg = np.radians
    assert skew_from_thetas(deg([1.0, 179.0, 179.0])) is None  # all near-vertical (legacy: 179-90 = +89)
    assert skew_from_thetas(deg([0.0, 179.0, 88.0, 92.0])) == pytest.approx(0.0)  # vertical ones ignored
    assert skew_from_thetas(deg([95.0, 96.0, 97.0])) == pytest.approx(6.0)
    assert skew_from_thetas(deg([65.0]), max_skew=30) == pytest.approx(-25.0)
    assert skew_from_thetas(deg([65.0]), max_skew=20) is None
    assert skew_from_thetas(np.array([])) is None
    # top_k keeps the strongest lines (by votes) among the near-horizontal ones
    thetas, votes = deg([80.0, 91.0, 92.0, 2.0, 100.0]), np.array([5, 50, 40, 99, 1])
    assert skew_from_thetas(thetas, votes=votes, top_k=2) == pytest.approx(1.5)
    assert skew_from_thetas(thetas) == pytest.approx(1.5)  # all-lines median over {-10, 1, 2, 10}


@pytest.mark.parametrize("angle", [-20, 20])
def test_top_k_is_more_accurate_than_all_lines_median_at_large_skew(angle):
    rotated = rotate(text_line(), angle)
    assert abs(estimate_skew(rotated, top_k=3) + angle) <= 1.0 + 1e-3
    assert abs(estimate_skew(rotated, top_k=None) + angle) > 2.5  # median over all lines (notebook)


def test_blank_image_has_no_lines_and_is_unchanged():
    """Regression: skewCorrection(img, SKEW_RESULTS=True) raised AttributeError when HoughLines returned None."""
    blank = np.full((40, 40), 255, np.uint8)
    assert estimate_skew(blank) is None
    out, applied = deskew(blank)
    assert applied == 0.0 and (out == 255).all()


def test_binarize_and_erode():
    gray = np.full((50, 50), 200, np.uint8)
    gray[20:30, 10:40] = 30  # dark stroke
    gray += np.random.default_rng(0).integers(0, 10, gray.shape, dtype=np.uint8)
    binary = binarize(gray)
    assert set(np.unique(binary)) == {0, 255}
    assert (binary[20:30, 10:40] == 0).all() and (binary[:15] == 255).all()
    eroded = erode(binary, 5)
    assert (eroded == 0).sum() > (binary == 0).sum()  # erosion = local minimum: dark ink grows
    np.testing.assert_array_equal(erode(binary, 1), binary)


def test_preprocess_image_on_color_input():
    bgr = cv2.cvtColor(rotate(text_line(), 5), cv2.COLOR_GRAY2BGR)
    out = preprocess_image(bgr)
    assert out.ndim == 2 and out.dtype == np.uint8
    assert out.min() == 0 and out.max() == 255  # binary ink/paper (rotation interpolates edge pixels)
    assert abs(estimate_skew(out) or 0.0) <= 1.5
    with pytest.raises(ValueError):
        preprocess.to_gray(np.zeros((4, 4, 2), np.uint8))


# ------------------------------------------------------------------ dataset conversion (01_preprocessing / 03_*)


@pytest.fixture
def split(tmp_path):
    src = tmp_path / "src"
    (src / "HindiSeg" / "train").mkdir(parents=True)
    lines = []
    for i, label in enumerate(["कर", "फ़ा", "ग"]):
        cv2.imwrite(str(src / "HindiSeg" / "train" / f"{i}.jpg"), text_line())
        lines.append(f"HindiSeg/train/{i}.jpg {label}")
    split_file = src / "train.txt"
    split_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return src, split_file


def test_convert_split_fresh_destination_and_single_labels_write(split, tmp_path, monkeypatch):
    """Regressions: duplicate os.makedirs (FileExistsError, no images/) and labels.json rewritten per image."""
    src, split_file = split
    dumps = []
    real_dump = json.dump
    monkeypatch.setattr(data_prep.json, "dump", lambda *a, **k: (dumps.append(1), real_dump(*a, **k)))
    dest = tmp_path / "fresh" / "tamil" / "train"  # does not exist yet
    labels = data_prep.convert_split(data_prep.read_split_file(split_file), src, dest)
    assert len(dumps) == 1
    assert sorted(p.name for p in (dest / "images").iterdir()) == ["0.jpg", "1.jpg", "2.jpg"]
    on_disk = json.loads((dest / "labels.json").read_text(encoding="utf-8"))
    assert on_disk == labels
    assert on_disk["1.jpg"] == "फ़ा"  # NFC by default
    # re-running into an existing destination works too
    data_prep.convert_split(data_prep.read_split_file(split_file), src, dest, normalization="none")
    assert json.loads((dest / "labels.json").read_text(encoding="utf-8"))["1.jpg"] == "फ़ा"


def test_convert_split_preprocess_rename_and_missing(split, tmp_path, capsys):
    src, split_file = split
    (src / "HindiSeg" / "images").mkdir()
    (src / "HindiSeg" / "train" / "0.jpg").rename(src / "HindiSeg" / "images" / "0.jpg")
    items = data_prep.read_split_file(split_file)
    with pytest.raises(FileNotFoundError, match="skip-missing"):
        data_prep.convert_split(items, src, tmp_path / "o1", rename_dir=("train", "images"), preprocess=True)
    labels = data_prep.convert_split(
        items, src, tmp_path / "o2", rename_dir=("train", "images"), preprocess=True, ext=".png", skip_missing=True
    )
    assert list(labels) == ["0.png"]
    img = cv2.imread(str(tmp_path / "o2" / "images" / "0.png"), cv2.IMREAD_GRAYSCALE)
    assert img is not None and img.min() == 0 and img.max() == 255
    assert "skipped 2" in capsys.readouterr().err


def test_split_parsing_and_cli(split, tmp_path):
    src, split_file = split
    split_file.write_text("a/1.jpg w\na/2.jpg\n\nb/3.jpg two words\n", encoding="utf-8")
    assert data_prep.read_split_file(split_file) == [("a/1.jpg", "w"), ("a/2.jpg", ""), ("b/3.jpg", "two words")]
    assert data_prep.rename_component("HindiSeg/train/8/train.jpg", "train", "images") == "HindiSeg/images/8/train.jpg"
    assert data_prep.main(["--split", str(split_file), "--src-root", str(src), "--out", str(tmp_path / "o")]) == 1
    assert data_prep.main(["--split", str(split_file), "--src-root", str(src), "--out", "x", "--rename-dir", "a"]) == 2


@pytest.mark.parametrize("theta_deg, skew", [(110.0, 20.0), (70.0, -20.0)])
def test_lines_exactly_at_max_skew_survive_float32_rounding(theta_deg, skew):
    # Regression: OpenCV returns float32 thetas; 110 degrees became a skew of 20.0000003 and was dropped by
    # the strict "<= max_skew" test, so CI (OpenCV 5.1) estimated -15 instead of -20 degrees.
    thetas = np.array([np.deg2rad(theta_deg)], dtype=np.float32)
    assert skew_from_thetas(thetas, max_skew=20.0) == pytest.approx(skew, abs=1e-4)
