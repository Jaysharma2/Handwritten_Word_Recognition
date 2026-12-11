"""Image preprocessing from ``notebooks/03_dataset_processing.ipynb`` (``imagePre`` / ``skewCorrection``).

Pipeline (same order as the notebook): greyscale -> Otsu binarisation (ink 0, paper 255) -> 5x5 erosion (a local
minimum, so dark strokes get *thicker* and small gaps close; it can also fill loops and merge dots such as the
anusvara or nukta) -> Hough-based deskew.

Skew estimation. ``cv2.HoughLines`` returns the angle ``theta`` of each line's *normal* in ``[0, 180)`` degrees; a
horizontal line has ``theta = 90``. The skew of a line is therefore ``theta - 90`` in ``[-90, 90)`` and rotating
the image by that angle (``cv2.getRotationMatrix2D``: positive = counter-clockwise) makes it horizontal.
The notebook took the median over *all* lines. When vertical strokes dominate (short words, scripts without a
headline) their normals have ``theta`` close to 0 or close to 180 - the two ends of the range, i.e. skews close
to -90 or +89 - and the median then rotates the word by about 90 degrees. Here only lines within ``max_skew``
degrees of horizontal vote, which also removes the 0/180 wrap-around; with no such line the image is left as is
(the notebook additionally crashed with ``AttributeError`` when ``SKEW_RESULTS=True`` and no line was found).
The estimate is the median of the ``top_k`` (default 3) near-horizontal lines with the most Hough votes: on synthetic
text lines rotated by -20..+20 degrees (1 degree steps) the median over *all* near-horizontal lines was off by up to
4.5-5 degrees, the top-3 median by at most 1 degree (``top_k=None`` restores the all-lines median).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

DEFAULT_MAX_SKEW = 20.0  # degrees; handwritten word crops are rarely rotated more than this
ANGLE_TOLERANCE_DEG = 1e-3  # far below the 1-degree Hough resolution; absorbs float32 rounding


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.ndim == 3 and img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.ndim == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"unsupported image shape {img.shape}")


def binarize(gray: np.ndarray) -> np.ndarray:
    """Otsu threshold: dark ink -> 0, light paper -> 255 (``THRESH_BINARY + THRESH_OTSU`` as in the notebook)."""
    return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def erode(binary: np.ndarray, ksize: int = 5) -> np.ndarray:
    """Grey-level erosion with a ``ksize`` x ``ksize`` rectangle (thickens dark strokes); ``ksize <= 1`` is a no-op."""
    if ksize <= 1:
        return binary.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
    return cv2.erode(binary, kernel, iterations=1)


def skew_from_thetas(
    thetas_rad: np.ndarray,
    max_skew: float = DEFAULT_MAX_SKEW,
    votes: np.ndarray | None = None,
    top_k: int | None = None,
) -> float | None:
    """Median skew (degrees) of the near-horizontal Hough lines, or ``None`` if there are none.

    ``theta`` near 0 and near 180 degrees both describe near-*vertical* lines; they map to skews near -90 and +90
    and are discarded instead of being averaged across the wrap-around. With ``top_k``, only the ``top_k`` lines
    with the most ``votes`` (or the first ``top_k``, OpenCV returns lines sorted by votes) enter the median.
    """
    skews = np.degrees(np.asarray(thetas_rad, dtype=float).ravel()) - 90.0
    # OpenCV returns theta as float32: 110 degrees comes back as 20.0000003 degrees of skew. Without a
    # tolerance, lines at exactly +/-max_skew were dropped depending on the OpenCV build (CI, OpenCV 5.1).
    keep = np.abs(skews) <= max_skew + ANGLE_TOLERANCE_DEG
    near = skews[keep]
    if near.size == 0:
        return None
    if top_k is not None:
        if votes is not None:
            near = near[np.argsort(-np.asarray(votes, dtype=float).ravel()[keep], kind="stable")]
        near = near[:top_k]
    return float(np.median(near))


def hough_lines(edges: np.ndarray, threshold: int = 50) -> tuple[np.ndarray, np.ndarray | None] | None:
    """``(thetas in radians, votes or None)`` of the standard Hough transform (1 px, 1 degree resolution)."""
    if hasattr(cv2, "HoughLinesWithAccumulator"):
        lines = cv2.HoughLinesWithAccumulator(edges, 1, np.pi / 180, threshold)
        if lines is None:
            return None
        lines = lines.reshape(-1, lines.shape[-1])  # (N, 1, 3) in OpenCV 4, (N, 3) in OpenCV 5
        return lines[:, 1], lines[:, 2]
    lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold)  # pragma: no cover - old OpenCV
    if lines is None:  # pragma: no cover
        return None
    return lines.reshape(-1, lines.shape[-1])[:, 1], None  # pragma: no cover


def estimate_skew(
    img: np.ndarray,
    max_skew: float = DEFAULT_MAX_SKEW,
    top_k: int | None = 3,
    canny_thresholds: tuple[int, int] = (50, 150),
    hough_threshold: int = 50,
) -> float | None:
    """Skew angle in degrees to pass to :func:`rotate` (``None`` if no near-horizontal line is found)."""
    edges = cv2.Canny(to_gray(img), canny_thresholds[0], canny_thresholds[1], apertureSize=3)
    lines = hough_lines(edges, hough_threshold)
    if lines is None:
        return None
    thetas, votes = lines
    return skew_from_thetas(thetas, max_skew, votes, top_k)


def rotate(img: np.ndarray, angle: float, border: int = 255) -> np.ndarray:
    """Rotate about the image centre by ``angle`` degrees (counter-clockwise), filling corners with ``border``."""
    h, w = img.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    fill = (border,) * (1 if img.ndim == 2 else img.shape[2])
    return cv2.warpAffine(img, matrix, (w, h), borderValue=fill)


def deskew(img: np.ndarray, max_skew: float = DEFAULT_MAX_SKEW, **kwargs) -> tuple[np.ndarray, float]:
    """Return ``(deskewed image, applied angle)``; the angle is 0.0 when no reliable skew was found."""
    angle = estimate_skew(img, max_skew, **kwargs)
    if angle is None or angle == 0.0:
        return img.copy(), 0.0
    return rotate(img, angle), angle


def preprocess_image(
    img: np.ndarray, erode_ksize: int = 5, deskew_enabled: bool = True, max_skew: float = DEFAULT_MAX_SKEW
) -> np.ndarray:
    """greyscale -> Otsu -> erosion -> deskew, returning a uint8 single-channel image."""
    out = erode(binarize(to_gray(img)), erode_ksize)
    if deskew_enabled:
        out, _ = deskew(out, max_skew)
    return out


def load_image(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"cannot read image {path}")
    return img
