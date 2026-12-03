"""Cartoon style: turn a photo of a person into a clean line drawing like the bundled Jensen cartoon.

A photo traced edge by edge gives broken, hairy lines. This style instead locates the face with the
YuNet detector (eyes, nose tip and mouth corners) and builds each part from a cartoon template fitted
to the photo: the jaw is snapped to the strongest skin/background boundary near the expected face
shape, the hair outline follows the subject silhouette and its strands follow the hair direction, and
eyes, brows, glasses, nose and mouth are drawn as simple shapes placed on the measured features.

Geometry is built in a face frame: origin between the eyes, u along the eye line, v downward, and
one unit equal to the eye distance, so tilted and turned heads need no special cases.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .convert import brightness, colour_features, colour_space  # noqa: E402

MODEL = Path(__file__).with_name('models') / 'face_detection_yunet_2023mar.onnx'


def _cv2():
    from .convert import _cv2 as load
    return load()


@dataclass(frozen=True)
class Face:
    """Five landmarks in image pixels; eye_a is the eye on the image left."""

    eye_a: np.ndarray
    eye_b: np.ndarray
    nose: np.ndarray
    mouth_a: np.ndarray
    mouth_b: np.ndarray
    detected: bool = True

    @property
    def d(self) -> float:
        return float(np.linalg.norm(self.eye_b - self.eye_a))

    @property
    def ux(self) -> np.ndarray:
        return (self.eye_b - self.eye_a) / max(self.d, 1e-9)

    @property
    def vy(self) -> np.ndarray:
        return np.array([-self.ux[1], self.ux[0]])

    @property
    def origin(self) -> np.ndarray:
        return (self.eye_a + self.eye_b) / 2.0

    def img(self, uv) -> np.ndarray:
        """Face-frame (u, v) points to image pixels."""
        uv = np.asarray(uv, dtype=np.float64)
        return self.origin + self.d * (uv[..., :1] * self.ux + uv[..., 1:2] * self.vy)

    def uv(self, pts) -> np.ndarray:
        """Image pixels to face-frame (u, v)."""
        rel = (np.asarray(pts, dtype=np.float64) - self.origin) / self.d
        return np.stack([rel @ self.ux, rel @ self.vy], axis=-1)


def detect_face(bgr: np.ndarray, model: Path = MODEL) -> Face | None:
    """Largest confident face from YuNet, or None when there is no model or no face."""
    cv2 = _cv2()
    if not model.is_file() or not hasattr(cv2, 'FaceDetectorYN'):
        return None
    h, w = bgr.shape[:2]
    detector = cv2.FaceDetectorYN.create(str(model), '', (w, h), 0.6, 0.3, 5000)
    _, faces = detector.detect(bgr)
    if faces is None or len(faces) == 0:
        return None
    f = max(faces, key=lambda r: float(r[2] * r[3] * r[14]))
    pts = f[4:14].reshape(5, 2).astype(np.float64)
    # YuNet order: right eye, left eye (the person's), nose tip, right and left mouth corner.
    eyes, mouth = pts[:2], pts[3:5]
    eye_a, eye_b = sorted(eyes, key=lambda p: p[0])
    mouth_a, mouth_b = sorted(mouth, key=lambda p: p[0])
    face = Face(eye_a, eye_b, pts[2], mouth_a, mouth_b)
    if face.d < 12:
        return None
    return face


def detect_face_any_size(bgr: np.ndarray, max_side: int = 1280) -> Face | None:
    """detect_face on a copy no larger than max_side, with the landmarks scaled back to bgr."""
    cv2 = _cv2()
    h, w = bgr.shape[:2]
    k = min(1.0, max_side / float(max(h, w)))
    small = bgr if k == 1.0 else cv2.resize(bgr, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
    face = detect_face(small)
    if face is None or k == 1.0:
        return face
    return Face(face.eye_a / k, face.eye_b / k, face.nose / k, face.mouth_a / k, face.mouth_b / k, face.detected)


def find_portrait(bgr: np.ndarray) -> tuple[np.ndarray, Face | None]:
    """Return an upright source and the best available landmarks for the primary subject."""
    cv2 = _cv2()
    h, w = bgr.shape[:2]
    if min(h, w) < 32 or max(h, w) > 32 * min(h, w):
        return bgr, None
    face = detect_face_any_size(bgr)
    if _is_upright(face):
        return bgr, face

    # Boost only the detector's input, keeping the original colours for the drawing.
    scale = min(1.0, 960.0 / max(h, w))
    small = cv2.resize(bgr, (max(32, round(w * scale)), max(32, round(h * scale))),
                       interpolation=cv2.INTER_AREA) if scale < 1 else bgr
    ycc = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
    ycc[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(ycc[..., 0])
    face = detect_face(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR))
    if _is_upright(face):
        return bgr, _remap_face(face, np.array([w / small.shape[1], h / small.shape[0]]), (0, 0))

    # Searching overlapping crops recovers small faces that disappear when a large photo is resized.
    if max(h, w) >= 1000:
        tile_w, tile_h = round(w * .58), round(h * .58)
        found = []
        if min(tile_w, tile_h) >= 32:
            for y in (0, h - tile_h):
                for x in (0, w - tile_w):
                    hit = detect_face_any_size(bgr[y:y + tile_h, x:x + tile_w])
                    if _is_upright(hit):
                        found.append(_remap_face(hit, 1.0, (x, y)))
        if found:
            return bgr, max(found, key=lambda item: item.d)

    # Some exported screenshots carry sideways pixels with no EXIF orientation.
    for rotation in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180):
        probe = cv2.rotate(small, rotation)
        face = detect_face(probe)
        if _is_upright(face):
            upright = cv2.rotate(bgr, rotation)
            scale_xy = np.array([upright.shape[1] / probe.shape[1], upright.shape[0] / probe.shape[0]])
            return upright, _remap_face(face, scale_xy, (0, 0))
    return bgr, None


def _is_upright(face: Face | None) -> bool:
    if face is None:
        return False
    dx, dy = face.eye_b - face.eye_a
    mouth = (face.mouth_a + face.mouth_b) / 2
    return abs(dy) <= 1.35 * dx and mouth[1] > face.origin[1] + .15 * face.d


def _remap_face(face: Face, scale, offset) -> Face:
    points = (face.eye_a, face.eye_b, face.nose, face.mouth_a, face.mouth_b)
    return Face(*(point * scale + offset for point in points), detected=face.detected)


def lift_portrait_shadows(bgr: np.ndarray) -> np.ndarray:
    """Recover visible detail in very dark photos while keeping black and white endpoints."""
    cv2 = _cv2()
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    luminance = ycc[..., 0]
    low, high = np.percentile(luminance[::4, ::4], (10, 94))
    if not (18 < high < 145 and high - low > 16):
        return bgr
    gamma = max(.53, math.log(177 / 255) / math.log(high / 255))
    lookup = np.round(255 * (np.arange(256) / 255) ** gamma).astype(np.uint8)
    ycc[..., 0] = cv2.LUT(luminance, lookup)
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


def estimate_face(fg: np.ndarray) -> Face | None:
    """Fallback landmarks from the subject silhouette: a frontal face in the upper part of the head."""
    rows = np.flatnonzero(fg.any(axis=1))
    if len(rows) == 0:
        return None
    top, bottom = rows[0], rows[-1]
    head_rows = [r for r in range(top, min(bottom, top + int(0.45 * (bottom - top)) + 1))]
    spans = [np.flatnonzero(fg[r]) for r in head_rows]
    spans = [(s[0], s[-1]) for s in spans if len(s) > 4]
    if not spans:
        return None
    width = float(np.percentile([b - a for a, b in spans], 80))
    cx = float(np.median([(a + b) / 2 for a, b in spans]))
    d = 0.42 * width
    eye_y = top + 1.05 * d * 1.6
    eye_a, eye_b = np.array([cx - d / 2, eye_y]), np.array([cx + d / 2, eye_y])
    nose = np.array([cx, eye_y + 0.75 * d])
    return Face(eye_a, eye_b, nose, np.array([cx - 0.45 * d, eye_y + 1.15 * d]),
                np.array([cx + 0.45 * d, eye_y + 1.15 * d]), detected=False)


def _sample(img: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Bilinear samples of a float image (H, W) or (H, W, C) at pixel points (..., 2)."""
    cv2 = _cv2()
    pts = np.asarray(pts)
    flat = pts.reshape(-1, 2).astype(np.float32)
    n = len(flat)
    # remap maps must stay under 32767 rows and columns: lay the points out 1024 to a row.
    cols = min(1024, max(1, n))
    rows = -(-n // cols)
    grid = np.zeros((rows * cols, 2), np.float32)
    grid[:n] = flat
    grid = grid.reshape(rows, cols, 2)
    out = cv2.remap(img.astype(np.float32), grid[..., 0], grid[..., 1], cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)
    out = out.reshape(rows * cols, *img.shape[2:])[:n]
    return out.reshape(pts.shape[:-1] + img.shape[2:])


def _skin_probability(lab: np.ndarray, face: Face) -> np.ndarray:
    """Likelihood (0..1) that a pixel matches the cheek colour, from a Gaussian fit to cheek samples."""
    rng = np.random.default_rng(0)
    centres = [(-0.42, 0.55), (0.42, 0.55), (0.0, 0.45)]
    samples = []
    for c in centres:
        offs = rng.normal(0, 0.08, size=(120, 2)) + c
        samples.append(_sample(lab, face.img(offs)))
    s = np.concatenate(samples)
    mu = np.median(s, axis=0)
    # Robust per-channel spread: glasses rims and shadows in the samples must not widen the model,
    # or a dark jacket ends up counted as skin.
    sigma = 1.4826 * np.median(np.abs(s - mu), axis=0)
    sigma = np.clip(sigma, [6.0, 2.5, 2.5], [22.0, 8.0, 8.0])
    z2 = np.sum(((lab - mu) / sigma) ** 2, axis=-1)
    return np.exp(-z2 / 18.0)


def _median(r: np.ndarray, size: int) -> np.ndarray:
    """Running median with edge padding (cv2.medianBlur only takes 8-bit images)."""
    half = size // 2
    pad = np.r_[np.full(half, r[0]), r, np.full(half, r[-1])]
    return np.median(np.lib.stride_tricks.sliding_window_view(pad, size), axis=1)


def _smooth_closed(r: np.ndarray, sigma: float) -> np.ndarray:
    half = max(1, int(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.r_[r[:half][::-1], r, r[-half:][::-1]]
    return np.convolve(pad, k, 'valid')


def _jaw(face: Face, lab: np.ndarray, skin: np.ndarray, *, chin_v: float, u0: float) -> np.ndarray:
    """Face outline from temple to temple through the chin, as face-frame (u, v) points.

    Dynamic programming over rays from the cheek centre picks one radius per ray, rewarding a
    strong colour edge with skin inside and non-skin outside, and keeping close to an ellipse prior.
    """
    centre_v = 0.55
    angles = np.radians(np.linspace(-108, 108, 109))  # 0 = straight down the face
    radii = np.linspace(0.45, 2.1, 100)
    a_side = 1.05
    b_down = max(0.9, chin_v - centre_v)
    b_up = 0.75
    dirs = np.stack([np.sin(angles), np.cos(angles)], axis=1)
    b = np.where(np.cos(angles) > 0, b_down, b_up)
    prior = 1.0 / np.sqrt((np.sin(angles) / a_side) ** 2 + (np.cos(angles) / b) ** 2)
    centre = np.array([u0, centre_v])
    uv = centre + radii[None, :, None] * dirs[:, None, :]
    step = 0.035
    outer = _sample(lab, face.img(uv + step * dirs[:, None, :]))
    inner = _sample(lab, face.img(uv - step * dirs[:, None, :]))
    edge = np.linalg.norm(outer - inner, axis=-1)
    edge /= max(float(np.percentile(edge, 95)), 1e-6)
    s_in = np.mean([_sample(skin, face.img(uv - t * dirs[:, None, :])) for t in (0.04, 0.08, 0.12)], axis=0)
    s_out = np.mean([_sample(skin, face.img(uv + t * dirs[:, None, :])) for t in (0.04, 0.08, 0.12)], axis=0)
    score = np.minimum(edge, 1.5) + 1.2 * (s_in - s_out)
    cost = -score + 0.6 * ((radii[None, :] - prior[:, None]) / 0.25) ** 2
    n_a, n_r = cost.shape
    acc = cost.copy()
    back = np.zeros((n_a, n_r), dtype=int)
    for k in range(1, n_a):
        best = np.full(n_r, np.inf)
        arg = np.zeros(n_r, dtype=int)
        for dj in (-2, -1, 0, 1, 2):
            prev = np.roll(acc[k - 1], dj)
            if dj > 0:
                prev[:dj] = np.inf
            elif dj < 0:
                prev[dj:] = np.inf
            cand = prev + 0.08 * abs(dj)
            better = cand < best
            best[better] = cand[better]
            arg[better] = (np.arange(n_r) - dj)[better]
        acc[k] = cost[k] + best
        back[k] = arg
    j = int(np.argmin(acc[-1]))
    path = [j]
    for k in range(n_a - 1, 0, -1):
        j = back[k, j]
        path.append(j)
    r = radii[np.array(path[::-1])]
    r = _smooth_closed(r, 2.0)
    return centre + r[:, None] * dirs


def _ray_outer(mask: np.ndarray, face: Face, centre_uv, angles, r_max: float) -> np.ndarray:
    """Outermost radius along each ray (face units) where the mask is still set."""
    radii = np.linspace(0.05, r_max, 240)
    dirs = np.stack([np.sin(angles), -np.cos(angles)], axis=1)  # 0 = straight up the face
    uv = np.asarray(centre_uv) + radii[None, :, None] * dirs[:, None, :]
    inside = _sample(mask.astype(np.float32), face.img(uv)) > 0.5
    out = np.zeros(len(angles))
    for k, row in enumerate(inside):
        idx = np.flatnonzero(row)
        out[k] = radii[idx[-1]] if len(idx) else 0.0
    return out


def _streamlines(orient_x: np.ndarray, orient_y: np.ndarray, mask: np.ndarray, seeds: np.ndarray,
                 step: float, max_len: float, max_turn: float = 0.35) -> list[np.ndarray]:
    """Trace curves through a unit orientation field (pixels), in both directions from each seed."""
    h, w = mask.shape
    lines = []
    for seed in seeds:
        halves = []
        for sign in (1.0, -1.0):
            p = seed.astype(np.float64).copy()
            prev = None
            pts = []
            travelled = 0.0
            turned = 0.0
            while travelled < max_len / 2:
                x, y = int(round(p[0])), int(round(p[1]))
                if not (0 <= x < w and 0 <= y < h) or not mask[y, x]:
                    break
                v = np.array([orient_x[y, x], orient_y[y, x]]) * sign
                if prev is not None:
                    if np.dot(v, prev) < 0:
                        v = -v
                    turn = math.acos(float(np.clip(np.dot(v, prev), -1, 1)))
                    turned += turn
                    if turn > max_turn or turned > 1.4:  # no hooks or loops
                        break
                pts.append(p.copy())
                p = p + step * v
                prev = v
                travelled += step
            halves.append(pts)
        line = halves[1][::-1] + halves[0][1:]
        if len(line) >= 3:
            lines.append(np.array(line))
    return lines


def _ellipse(c, a, b, t0=0.0, t1=2 * math.pi, n=48) -> np.ndarray:
    t = np.linspace(t0, t1, n)
    return np.stack([c[0] + a * np.cos(t), c[1] + b * np.sin(t)], axis=1)


def _rounded_rect(c, w, h, r, n=10) -> np.ndarray:
    x0, x1, y0, y1 = c[0] - w / 2, c[0] + w / 2, c[1] - h / 2, c[1] + h / 2
    pts = []
    for cx, cy, a0 in ((x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180)):
        t = np.radians(np.linspace(a0, a0 + 90, n))
        pts.append(np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], axis=1))
    out = np.concatenate(pts)
    return np.r_[out, out[:1]]


def _spiral_dot(c, radius, pitch) -> np.ndarray:
    turns = max(1.0, radius / pitch)
    t = np.linspace(0, 2 * math.pi * turns, int(36 * turns))
    r = radius * t / t[-1]
    return np.stack([c[0] + r * np.cos(t), c[1] + r * np.sin(t)], axis=1)


def _dark_curve(gray: np.ndarray, face: Face, u_range, v_lo, v_hi, n=24) -> tuple[np.ndarray, np.ndarray]:
    """For columns across u_range, the v of the darkest pixel between v_lo(u) and v_hi(u), and its depth."""
    us = np.linspace(u_range[0], u_range[1], n)
    vs = np.linspace(0, 1, 40)
    lo, hi = np.broadcast_to(v_lo, us.shape), np.broadcast_to(v_hi, us.shape)
    grid_v = lo[:, None] + (hi - lo)[:, None] * vs[None, :]
    uv = np.stack([np.broadcast_to(us[:, None], grid_v.shape), grid_v], axis=-1)
    vals = _sample(gray, face.img(uv))
    idx = vals.argmin(axis=1)
    depth = np.median(vals, axis=1) - vals.min(axis=1)
    return np.stack([us, grid_v[np.arange(n), idx]], axis=1), depth


def _fit_quadratic(pts: np.ndarray, weights: np.ndarray | None = None, n=24) -> np.ndarray:
    coef = np.polyfit(pts[:, 0], pts[:, 1], 2, w=weights)
    us = np.linspace(pts[0, 0], pts[-1, 0], n)
    return np.stack([us, np.polyval(coef, us)], axis=1)


@dataclass(frozen=True)
class Glasses:
    top: tuple[float, float]  # frame-top v over the image-left and image-right lens
    outer: tuple[float, float]  # outer frame edge u, image-left and image-right


def _glasses(face: Face, gray: np.ndarray) -> Glasses | None:
    """Find a thin dark frame line that crosses both eyes and the nose bridge; None without glasses.

    Eyebrows are too thick for the small black-hat kernel and never cross the bridge, so they do
    not count. The band is +-0.06 eye distances so a frame tilted against the eye line still counts.
    """
    cv2 = _cv2()
    k = max(3, int(round(0.07 * face.d)) | 1)
    blackhat = cv2.morphologyEx(gray.astype(np.uint8), cv2.MORPH_BLACKHAT,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(np.float32)
    band = blackhat[max(0, int(face.origin[1] - face.d)):max(1, int(face.origin[1] + face.d))]
    thresh = max(12.0, float(np.percentile(band, 90))) if band.size else 12.0
    offs = np.linspace(-0.06, 0.06, 7)
    us = np.linspace(-0.85, 0.85, 69)
    best_v, best_cov = None, 0.0
    for v in np.linspace(-0.42, -0.02, 41):
        uv = np.stack(np.meshgrid(us, v + offs, indexing='ij'), axis=-1)
        line = _sample(blackhat, face.img(uv)).max(axis=1) > thresh
        cov, bridge = float(line.mean()), float(line[np.abs(us) < 0.15].mean())
        if bridge >= 0.6 and cov > best_cov:
            best_v, best_cov = float(v), cov
    if best_v is None or best_cov < 0.6:
        return None
    # Follow the frame outward from the bridge to its outer ends, and read each lens's own top line.
    wide = np.linspace(-1.7, 1.7, 137)
    offs = np.linspace(-0.09, 0.09, 10)
    uv = np.stack(np.meshgrid(wide, best_v + offs, indexing='ij'), axis=-1)
    vals = _sample(blackhat, face.img(uv))
    present = vals.max(axis=1) > thresh
    top_v = best_v + offs[vals.argmax(axis=1)]
    outer, tops = [], []
    eyes = (face.uv(face.eye_a)[0], face.uv(face.eye_b)[0])
    for sign, eye_u in ((-1, eyes[0]), (1, eyes[1])):
        idx = np.flatnonzero((np.sign(wide) == sign) & present)
        idx = idx[np.argsort(np.abs(wide[idx]))]
        reach, last = 0.0, 0.0
        for i in idx:
            if abs(wide[i]) - last > 0.12:
                break
            last = abs(wide[i])
            reach = last
        reach = float(np.clip(reach, abs(eye_u) + 0.25, abs(eye_u) + 0.6))
        outer.append(sign * reach)
        lens = (np.sign(wide) == sign) & present & (np.abs(wide) > 0.15) & (np.abs(wide) < reach)
        tops.append(float(np.median(top_v[lens])) if lens.any() else best_v)
    return Glasses(top=(tops[0], tops[1]), outer=(outer[0], outer[1]))


def subject_mask(bgr: np.ndarray, face: Face) -> np.ndarray:
    """Person silhouette by GrabCut, seeded from the face landmarks.

    Face, neck and chest centre are certain subject; the band above and beside the head is certain
    background, so a busy or face-coloured backdrop cannot leak into the hair outline.
    """
    cv2 = _cv2()
    h, w = bgr.shape[:2]
    scale = 0.5 if max(h, w) > 500 else 1.0
    sh, sw = max(32, int(h * scale)), max(32, int(w * scale))
    small = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float64)
    xy_scale = np.array([w / sw, h / sh])
    uv = face.uv(np.stack([xx, yy], axis=-1) * xy_scale)
    u, v = uv[..., 0], uv[..., 1]
    nose_u = face.uv(face.nose)[0]
    u0 = float(np.clip(-0.9 * nose_u, -0.45, 0.45))
    chin_v = float((face.uv(face.mouth_a)[1] + face.uv(face.mouth_b)[1]) / 2) + 0.62
    mask = np.full((sh, sw), cv2.GC_PR_BGD, np.uint8)
    head = ((u - u0 * 0.5) / 1.8) ** 2 + ((v + 0.1) / 2.05) ** 2 < 1
    torso = (v > chin_v - 0.1) & (np.abs(u - u0) < 1.2 + 0.9 * np.maximum(v - chin_v, 0))
    mask[head | torso] = cv2.GC_PR_FGD
    mask[(v < -2.75) | ((np.abs(u - u0 * 0.5) > 2.7) & (v < chin_v + 0.2))] = cv2.GC_BGD
    sure = (((u - u0) / 0.72) ** 2 + ((v - 0.6) / 0.95) ** 2 < 1)
    sure |= (np.abs(u - u0) < 0.3) & (v > chin_v) & (v < chin_v + 0.45)
    sure |= (np.abs(u - u0) < 0.6) & (v > chin_v + 0.8) & (v < chin_v + 1.6)
    mask[sure] = cv2.GC_FGD
    bg_model, fg_model = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        # GrabCut models colours with Gaussians; in HSV mode give it the circular-hue features.
        source = small if colour_space() == 'lab' else colour_features(small)
        cv2.grabCut(source, mask, None, bg_model, fg_model, 5, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        pass
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    k = max(3, int(0.05 * face.d * scale) | 1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    num, labels = cv2.connectedComponents(fg)
    centre = face.img(np.array([u0, 0.6])) / xy_scale
    cx, cy = int(np.clip(centre[0], 0, sw - 1)), int(np.clip(centre[1], 0, sh - 1))
    if num > 1 and labels[cy, cx] > 0:
        fg = np.where(labels == labels[cy, cx], 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(fg, contours, -1, 255, cv2.FILLED)
    return cv2.resize(fg, (w, h), interpolation=cv2.INTER_LINEAR) >= 128


def _hair_strands(gray: np.ndarray, hair: np.ndarray, d: float) -> list[np.ndarray]:
    """Up to 18 well-spaced curves (image pixels) following the hair direction inside a hair mask."""
    cv2 = _cv2()
    h, w = gray.shape
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    sig = max(2.0, 0.06 * d)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), sig)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), sig)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), sig)
    theta = 0.5 * np.arctan2(2 * jxy, jxx - jyy) + math.pi / 2  # along the strands, across the gradient
    ox, oy = np.cos(theta), np.sin(theta)
    inner_hair = cv2.erode(hair, np.ones((5, 5), np.uint8)) > 0
    spacing = max(4, int(0.22 * d))
    seeds = np.array([[x, y] for y in range(spacing // 2, h, spacing) for x in range(spacing // 2, w, spacing)
                      if inner_hair[y, x]], dtype=np.float64)
    strands = _streamlines(ox, oy, inner_hair, seeds, step=max(1.0, 0.02 * d), max_len=1.3 * d)
    strands.sort(key=lambda s: -len(s))
    chosen: list[np.ndarray] = []
    for s in strands:
        if len(s) * 0.02 * d < 0.35 * d:
            continue
        mid = s[len(s) // 2]
        if all(np.min(np.linalg.norm(c - mid, axis=1)) > 0.16 * d for c in chosen):
            chosen.append(s)
        if len(chosen) >= 18:
            break
    return chosen


def _pupil(gray: np.ndarray, face: Face, e_uv: np.ndarray, region=None) -> np.ndarray:
    """Face-frame position of the darkest spot near an eye landmark (inside region when given)."""
    offs = np.stack(np.meshgrid(np.linspace(-0.12, 0.12, 13), np.linspace(-0.06, 0.06, 7)), axis=-1).reshape(-1, 2)
    cand = e_uv + offs
    vals = _sample(gray, face.img(cand))
    if region is not None:
        vals = np.where(region(cand), vals, np.inf)
        if not np.isfinite(vals).any():
            vals = _sample(gray, face.img(cand))
    return cand[int(np.argmin(vals))]


# CelebAMask-HQ classes of the face-parsing model.
SKIN, L_BROW, R_BROW, L_EYE, R_EYE, GLASSES, L_EAR, R_EAR, EARRING, NOSE, MOUTH, U_LIP, L_LIP, NECK, NECKLACE, CLOTH, HAIR, HAT = range(1, 19)
FACE_PARTS = (SKIN, L_BROW, R_BROW, L_EYE, R_EYE, GLASSES, NOSE, MOUTH, U_LIP, L_LIP)


@dataclass
class Parse:
    """Face-parsing labels on a square, eye-aligned crop: `half` face units either side of `centre`."""

    labels: np.ndarray
    centre: np.ndarray
    half: float

    @property
    def size(self) -> int:
        return self.labels.shape[0]

    def uv(self, px: np.ndarray) -> np.ndarray:
        return self.centre - self.half + (np.asarray(px, dtype=np.float64) + 0.5) / self.size * 2 * self.half

    def lookup(self, uv: np.ndarray) -> np.ndarray:
        """Label at face-frame points; -1 outside the crop."""
        px = np.floor((np.asarray(uv) - (self.centre - self.half)) / (2 * self.half) * self.size).astype(int)
        inside = np.all((px >= 0) & (px < self.size), axis=-1)
        pxc = np.clip(px, 0, self.size - 1)
        return np.where(inside, self.labels[pxc[..., 1], pxc[..., 0]].astype(np.int16), -1)

    def mask(self, classes) -> np.ndarray:
        return np.isin(self.labels, classes).astype(np.uint8) * 255


def parse_face(bgr: np.ndarray, face: Face, u0: float, half: float = 2.5) -> Parse | None:
    """Run the face-parsing model on an eye-aligned crop; None when the model is not fetched."""
    from .models import forward

    cv2 = _cv2()
    size = 512
    centre = np.array([u0 * 0.5, 0.3])
    t = (np.arange(size) + 0.5) / size * 2 * half - half
    grid = np.stack(np.meshgrid(centre[0] + t, centre[1] + t), axis=-1)
    pts = face.img(grid).astype(np.float32)
    crop = cv2.remap(bgr, pts[..., 0], pts[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    logits = forward('face_parsing', rgb.transpose(2, 0, 1)[None].astype(np.float32))
    if logits is None:
        return None
    labels = logits[0].argmax(axis=0).astype(np.uint8)
    return Parse(labels, centre, half)


def _contours(mask: np.ndarray, min_area: float, largest: bool = False) -> list[np.ndarray]:
    cv2 = _cv2()
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    found, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    found = [c.reshape(-1, 2).astype(np.float64) for c in found if cv2.contourArea(c) >= min_area]
    found.sort(key=lambda c: -len(c))
    return found[:1] if largest else found


def _away_from(contour: np.ndarray, near: np.ndarray, size: int, min_len: int) -> list[np.ndarray]:
    """Runs of a closed contour that do not touch the `near` mask or the crop border."""
    x, y = contour[:, 0].astype(int), contour[:, 1].astype(int)
    ok = (near[np.clip(y, 0, size - 1), np.clip(x, 0, size - 1)] == 0)
    ok &= (x > 2) & (y > 2) & (x < size - 3) & (y < size - 3)
    if ok.all():
        return [np.r_[contour, contour[:1]]]
    # Rotate so a run never wraps around the start of the closed contour.
    start = int(np.flatnonzero(~ok)[0])
    contour, ok = np.roll(contour, -start, axis=0), np.roll(ok, -start)
    return [contour[a:b] for a, b in _runs(ok) if b - a >= min_len]


def _parsed_features(p: Parse, face: Face, gray: np.ndarray, add, bold, notes: dict,
                     unit_mm: float = 25.0, *, jensen_style: bool = False) -> tuple[float, np.ndarray, np.ndarray]:
    """Draw head, hair, ears, neck, brows, eyes, glasses, nose and mouth from the parsing labels.

    The shapes follow the person; the drawing style follows the bundled Jensen cartoon: heavy
    outlines and frames, round eyes with dot pupils and bag lines, a bulb nose, a bold mouth and a
    chin crease. `unit_mm` is the size of one face unit (the eye distance) on the sheet.

    Returns (chin v, hair mask, skin mask) with the masks in image pixels.
    """
    cv2 = _cv2()
    d_px = p.size / (2 * p.half)  # crop pixels per face unit
    grow = lambda m, k=5: cv2.dilate(m, np.ones((k, k), np.uint8))
    face_m = p.mask(FACE_PARTS)
    face_m = cv2.morphologyEx(face_m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    hair_m = p.mask((HAIR, HAT))
    small = 0.02 * d_px ** 2
    min_run = max(4, int(0.12 * d_px))

    head = _contours(face_m, 0.3 * d_px ** 2, largest=True)
    chin_v = 1.7
    if head:
        outline = head[0]
        uv = p.uv(outline)
        chin_v = float(uv[np.abs(uv[:, 0] - p.centre[0] * 2) < 0.6, 1].max(initial=1.7))
        # Heavy where the face meets background, neck or ears; a single line along the hairline.
        jaw_weight = 1 if jensen_style else 2
        for run in _away_from(outline, grow(hair_m, 7), p.size, min_run):
            bold(p.uv(run), (p.centre[0] * 2, 0.5), weight=jaw_weight)
        for run in _away_from(outline, cv2.bitwise_not(grow(hair_m, 7)), p.size, min_run):
            add(p.uv(run))
    for c in _contours(hair_m, 0.15 * d_px ** 2):
        for run in _away_from(c, grow(face_m, 7), p.size, min_run):
            if jensen_style:
                add(p.uv(run))
            else:
                bold(p.uv(run), (p.centre[0], -0.6))
    for c in _contours(p.mask((L_EAR, R_EAR)), small):
        uv_c = p.uv(c)
        centre = uv_c.mean(axis=0)
        for run in _away_from(c, grow(face_m), p.size, min_run):
            if jensen_style:
                add(p.uv(run))
            else:
                bold(p.uv(run), centre)
            add(centre + 0.5 * (p.uv(run) - centre))  # inner curl
    for c in _contours(p.mask((NECK,)), small * 4):
        for run in _away_from(c, grow(face_m), p.size, min_run):
            uv_n = p.uv(run)
            if jensen_style:
                # Keep only neck side walls; drop bottom horizontal box seam.
                span_u, span_v = np.ptp(uv_n[:, 0]), np.ptp(uv_n[:, 1])
                if span_v < 0.15 or span_u > 1.6 * span_v:
                    continue
            add(uv_n)
    for c in _contours(p.mask((L_BROW, R_BROW)), small * 0.5):
        uv_b = p.uv(c)
        if jensen_style:
            # Smooth double-weight arched brow centerline instead of closed zigzag mask box.
            us = np.linspace(float(uv_b[:, 0].min()), float(uv_b[:, 0].max()), 16)
            med_v = np.array([float(np.median(uv_b[np.abs(uv_b[:, 0] - u) < 0.08, 1]))
                              if np.any(np.abs(uv_b[:, 0] - u) < 0.08) else float(np.median(uv_b[:, 1])) for u in us])
            arch = _fit_quadratic(np.stack([us, med_v], axis=1), n=16)
            add(arch)
            add(arch + [0.0, 0.035])
        else:
            bold(p.uv(np.r_[c, c[:1]]))  # thick brows

    glasses = _contours(p.mask((GLASSES,)), small)
    notes['glasses'] = bool(glasses)
    for c in glasses:
        bold(p.uv(np.r_[c, c[:1]]), weight=2)  # heavy frames
    dark_lenses = False
    if glasses:
        # Sunglasses: the lens area is much darker than the cheeks.
        lens = p.uv(np.argwhere(p.labels == GLASSES)[:, ::-1])
        cheek = p.uv(np.argwhere(p.labels == SKIN)[:, ::-1])
        if len(lens) and len(cheek):
            lens_l = float(np.median(_sample(gray, face.img(lens[:: max(1, len(lens) // 400)]))))
            cheek_l = float(np.median(_sample(gray, face.img(cheek[:: max(1, len(cheek) // 400)]))))
            # Dark AND hiding the eye: blue or tinted frames around visible eyes are not sunglasses.
            rng = np.random.default_rng(0)
            eye_contrast = min(float(np.ptp(np.percentile(_sample(gray, face.img(face.uv(e) + rng.normal(0, 0.07, (200, 2)))),
                                                          [10, 90]))) for e in (face.eye_a, face.eye_b))
            dark_lenses = lens_l < 0.6 * cheek_l and eye_contrast < 30.0
    notes['dark_lenses'] = dark_lenses
    eyes = _contours(p.mask((L_EYE, R_EYE)), small * 0.3)
    in_eye = lambda uv: np.isin(p.lookup(uv), (L_EYE, R_EYE))
    dot = max(0.035, 0.7 / unit_mm)
    for side, eye in ((-1, face.eye_a), (1, face.eye_b)):
        e = face.uv(eye)
        mine = [c for c in eyes if np.min(np.linalg.norm(p.uv(c) - e, axis=1)) < 0.25]
        if dark_lenses and not mine:
            continue  # behind dark lenses: the frames say enough
        if mine:
            uv_e = p.uv(mine[0])
            centre = uv_e.mean(axis=0)
            r = float(np.clip(0.6 * np.ptp(uv_e[:, 0]), 0.11, 0.17))
            pupil = _pupil(gray, face, e, in_eye)
        else:
            centre, r = e + [0.0, 0.01], 0.14
            pupil = _pupil(gray, face, e)
        # Round cartoon eye; the pupil keeps the person's gaze direction inside it.
        add(_ellipse(centre, r, 0.85 * r, 0, 2 * math.pi, 36))
        gaze = np.clip(pupil - centre, -0.45 * r, 0.45 * r)
        add(_spiral_dot(centre + gaze, dot, 0.02))
        add(_ellipse((centre[0], centre[1] + 0.85 * r + 0.07), 0.75 * r, 0.05, 0.15 * math.pi, 0.85 * math.pi, 14))

    # Bulb nose with wings and nostrils, sized to the person's nose.
    from .convert import _chaikin_smooth
    nose_uv = face.uv(face.nose)
    nose = _contours(p.mask((NOSE,)), small, largest=True)
    if nose:
        uv_n = p.uv(nose[0])
        low = uv_n[uv_n[:, 1] > nose_uv[1] - 0.12]
        low = low if len(low) >= 3 else uv_n
        hw = float(np.clip(np.ptp(low[:, 0]) / 2, 0.16, 0.3))
        base = np.array([float(np.median(low[:, 0])), float(low[:, 1].max())])
    else:
        hw, base = 0.22, nose_uv + [0.0, 0.08]
    # _chaikin_smooth calls a curve closed when its ends are within 1.5: it works in mm, not face units.
    curve = lambda pts: _chaikin_smooth((base + hw * np.asarray(pts, float)) * unit_mm, iterations=3) / unit_mm
    # One stroke round both wings and under the tip (the original's bulb), then two nostril marks.
    # Open at the top like "(‿‿)": the wings start straight above their outer bulge.
    add(curve([[-0.72, -0.45], [-0.9, -0.08], [-0.78, 0.18], [-0.5, 0.22], [-0.3, 0.32], [0.0, 0.36],
               [0.3, 0.32], [0.5, 0.22], [0.78, 0.18], [0.9, -0.08], [0.72, -0.45]]))
    for sx in (-1, 1):
        add(curve([[sx * 0.5, 0.1], [sx * 0.38, 0.0], [sx * 0.26, 0.06]]))

    # Mouth: a bold lip line (an open mouth is filled dark), then a chin crease.
    lips_found = False
    mouth_w, lip_bottom, mouth_u = 0.5, None, float(nose_uv[0])
    upper = _contours(p.mask((U_LIP,)), small * 0.5, largest=True)
    lower = _contours(p.mask((L_LIP,)), small * 0.5, largest=True)
    opening = _contours(p.mask((MOUTH,)), 0.04 * d_px ** 2, largest=True)
    if jensen_style and not opening and (upper or lower):
        # Smooth continuous mouth seam for closed-mouth smiles instead of stiff double bars.
        m_a, m_b = face.uv(face.mouth_a), face.uv(face.mouth_b)
        span = (min(m_a[0], m_b[0]) - 0.03, max(m_a[0], m_b[0]) + 0.03)
        cline = lambda u: m_a[1] + (m_b[1] - m_a[1]) * (u - m_a[0]) / max(m_b[0] - m_a[0], 1e-6)
        us = np.linspace(span[0], span[1], 22)
        lip_pts, depth = _dark_curve(gray, face, span, cline(us) - 0.12, cline(us) + 0.12, 22)
        mouth = _fit_quadratic(lip_pts, weights=np.sqrt(depth + 1.0), n=22) if float(np.median(depth)) > 3.5 else np.stack([us, cline(us)], 1)
        add(mouth)
        mouth_w = float(span[1] - span[0])
        mouth_u = float(np.mean(span))
        if lower:
            uv_l = p.uv(lower[0])
            lip_bottom = float(uv_l[:, 1].max())
        else:
            lip_bottom = float(mouth[:, 1].max()) + 0.08
        add(_ellipse((mouth_u, lip_bottom - 0.02), mouth_w * 0.24, 0.045, 0.15 * math.pi, 0.85 * math.pi, 12))
        lips_found = True
    else:
        if upper:
            for run in _away_from(upper[0], cv2.bitwise_not(grow(p.mask((L_LIP, MOUTH)), 5)), p.size, min_run):
                bold(p.uv(run), p.uv(upper[0]).mean(axis=0))
                lips_found = True
            mouth_w = float(np.ptp(p.uv(upper[0])[:, 0]))
            mouth_u = float(p.uv(upper[0])[:, 0].mean())
        if lower:
            uv_l = p.uv(lower[0])
            lip_bottom = float(uv_l[:, 1].max())
            for run in _away_from(lower[0], grow(p.mask((U_LIP, MOUTH)), 5), p.size, min_run):
                uv = p.uv(run)
                span = np.ptp(uv[:, 0])
                mid = np.abs(uv[:, 0] - uv[:, 0].mean()) < 0.3 * span
                if mid.sum() >= 3:
                    add(uv[mid])  # middle of the lower lip's lower edge
        if opening:
            uv_o = p.uv(np.r_[opening[0], opening[0][:1]])
            centre = uv_o.mean(axis=0)
            reach = float(np.max(np.linalg.norm(uv_o - centre, axis=1)))
            step = 0.6 / unit_mm
            k = 0
            while reach * (1 - k * step / reach) > 1.5 * step:  # concentric fill, like the original's open mouth
                add(centre + (1 - k * step / reach) * (uv_o - centre))
                k += 1
            lips_found = True
            lip_bottom = max(lip_bottom or 0.0, float(uv_o[:, 1].max()))
    notes['lips'] = lips_found
    if lip_bottom is not None:
        add(_ellipse((mouth_u, lip_bottom + 0.16), 0.28 * mouth_w + 0.05, 0.05, 0.2 * math.pi, 0.8 * math.pi, 14))

    # Masks back in image pixels for the hair strands and the clothes.
    def image_mask(classes):
        img_h, img_w = gray.shape
        yy, xx = np.mgrid[0:img_h, 0:img_w]
        lab = p.lookup(face.uv(np.stack([xx, yy], axis=-1).astype(np.float64)))
        return np.isin(lab, classes).astype(np.uint8) * 255

    return chin_v, image_mask((HAIR, HAT)), image_mask(FACE_PARTS + (L_EAR, R_EAR, NECK))


@dataclass
class Cartoon:
    face: Face
    lines: list[np.ndarray]  # image-pixel polylines, outline weight
    fills: list[np.ndarray]  # image-pixel hatch segments
    notes: dict
    gray_fills: list[np.ndarray] = field(default_factory=list)
    green_strokes: list[np.ndarray] = field(default_factory=list)


def _heart_halo(face: Face, fg: np.ndarray, u0: float, w: int, h: int, mm_per_px: float,
                *, detail: bool = False) -> list[np.ndarray]:
    """Green hatched heart behind the head (clipped cleanly outside foreground subject)."""
    cv2 = _cv2()
    from .convert import _hatch_mask

    t = np.linspace(0.0, 2.0 * math.pi, 240, endpoint=False)
    hx = 16.0 * (np.sin(t) ** 3)
    hy = -(13.0 * np.cos(t) - 5.0 * np.cos(2.0 * t) - 2.0 * np.cos(3.0 * t) - np.cos(4.0 * t))
    heart_uv = np.stack([u0 * 0.45 + 2.65 * (hx / 16.0), -0.45 + 2.35 * (hy / 16.0)], axis=1)
    pts = face.img(heart_uv).round().astype(np.int32)

    heart_mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(heart_mask, [pts], 255)
    heart_mask[:6, :] = heart_mask[-6:, :] = heart_mask[:, :6] = heart_mask[:, -6:] = 0

    pad_px = max(5, int(0.06 * face.d)) | 1
    fg_block = cv2.dilate((fg > 0).astype(np.uint8) * 255, np.ones((pad_px, pad_px), np.uint8))
    visible = cv2.subtract(heart_mask, fg_block)
    if not np.any(visible):
        return []

    out: list[np.ndarray] = []
    # Extract exact outer boundary of visible heart mask away from fg_block so outline meets hatch cleanly.
    near_fg = cv2.dilate(fg_block, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(visible, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for cnt in cnts:
        c = cnt.reshape(-1, 2).astype(np.float64)
        away = np.array([
            near_fg[int(np.clip(round(y), 0, h - 1)), int(np.clip(round(x), 0, w - 1))] == 0
            and 7 <= x <= w - 8 and 7 <= y <= h - 8
            for x, y in c
        ])
        for run in _runs(away):
            seg = c[run[0]:run[1]]
            if len(seg) >= 8:
                out.append(_smooth_open(seg, 0.03 * face.d))

    spacing_px = max(5, int(math.ceil((2.15 if detail else 2.9) / mm_per_px)))
    eroded = cv2.erode(visible, np.ones((3, 3), np.uint8))
    for seg in _hatch_mask(eroded, angle_deg=55.0, spacing=spacing_px, min_run_px=max(10.0, 4.5 / mm_per_px)):
        out.append(np.array(seg) * [w, h])
    return out


def build(bgr: np.ndarray, fg: np.ndarray, face: Face | None = None, *,
          mm_per_px: float = 0.25, jensen_style: bool = False, detail: bool = False) -> Cartoon:
    """Cartoon strokes (image pixels) for a resized portrait and its subject mask."""
    cv2 = _cv2()
    from .convert import _hatch_mask

    h, w = bgr.shape[:2]
    notes = {}
    if face is None:
        face = detect_face(bgr)
    if face is None:
        face = estimate_face(fg)
        notes['face'] = 'estimated'
    else:
        notes['face'] = 'detected' if face.detected else 'estimated'
    if face is None:
        raise ValueError('no person found in the picture; use a photo with one clear face')
    d = face.d

    smooth = cv2.bilateralFilter(bgr, 9, 40, 9)
    lab = cv2.GaussianBlur(colour_features(smooth).astype(np.float32), (0, 0), max(1.0, 0.02 * d))
    gray = cv2.GaussianBlur(brightness(smooth).astype(np.float32), (0, 0), max(0.8, 0.012 * d))
    skin = _skin_probability(lab, face)

    lines: list[np.ndarray] = []
    fills: list[np.ndarray] = []
    gray_fills: list[np.ndarray] = []

    def add(uv_pts, closed=False):
        p = face.img(np.asarray(uv_pts))
        if closed:
            p = np.r_[p, p[:1]]
        lines.append(p)

    m_a, m_b = face.uv(face.mouth_a), face.uv(face.mouth_b)
    nose = face.uv(face.nose)
    mouth_v = float((m_a[1] + m_b[1]) / 2)
    chin_v = mouth_v + 0.62
    u0 = float(np.clip(-0.9 * nose[0], -0.45, 0.45))

    # Face outline.
    def bold(uv_pts, centre=None, weight=1):
        """Heavy line like the original cartoon: the line plus `weight` copies 0.6 mm apart inside it."""
        uv_pts = np.asarray(uv_pts, dtype=np.float64)
        add(uv_pts)
        if len(uv_pts) < 3:
            return
        centre = uv_pts.mean(axis=0) if centre is None else np.asarray(centre)
        tangent = np.gradient(uv_pts, axis=0)
        normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
        normal *= np.sign(np.sum(normal * (centre - uv_pts), axis=1, keepdims=True) + 1e-12)
        for k in range(1, weight + 1):
            add(uv_pts + normal * (k * 0.6 / (mm_per_px * d)))

    yy, xx = np.mgrid[0:h, 0:w]
    uv_all = face.uv(np.stack([xx, yy], axis=-1).astype(np.float64))
    parsed = parse_face(bgr, face, u0) if face.detected else None
    notes['parsing'] = parsed is not None
    if parsed is not None:
        # The parsing model outlines this person's own hair, face, brows, eyes, glasses, nose and lips.
        chin_v, hair, skin_mask = _parsed_features(
            parsed, face, gray, add, bold, notes, mm_per_px * d, jensen_style=jensen_style
        )
        notes['chin_v'] = round(chin_v, 3)
        chosen = _hair_strands(gray, hair, d)
        if jensen_style:
            chosen = chosen[:5]
        lines.extend(chosen)
        notes['hair_strands'] = len(chosen)
        if jensen_style:
            # Diagonal gray hair shading across the hair silhouette, matching the bundled Jensen cartoon.
            if np.count_nonzero(hair) > 0.2 * d * d:
                spacing_px = max(4, int(math.ceil((2.05 if detail else 2.8) / mm_per_px)))
                for seg in _hatch_mask(cv2.erode(hair, np.ones((5, 5), np.uint8)), angle_deg=-32.0,
                                       spacing=spacing_px, min_run_px=max(8.0, 4.0 / mm_per_px)):
                    gray_fills.append(np.array(seg) * [w, h])
        elif np.count_nonzero(hair) > 0.2 * d * d:
            # Hatch the darker half of the hair, as the original shades its hair.
            hair_v = gray[hair > 0]
            shade = ((gray < np.percentile(hair_v, 45)) & (hair > 0)).astype(np.uint8) * 255
            shade = cv2.morphologyEx(shade, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
            spacing_px = max(4, int(math.ceil((2.05 if detail else 2.6) / mm_per_px)))
            for seg in _hatch_mask(cv2.erode(shade, np.ones((3, 3), np.uint8)), angle_deg=-32.0, spacing=spacing_px,
                                   min_run_px=max(8.0, 3.5 / mm_per_px)):
                fills.append(np.array(seg) * [w, h])
    else:
        jaw = _jaw(face, lab, skin, chin_v=chin_v, u0=u0)
        bold(jaw, (u0, 0.55))
        notes['chin_v'] = round(float(jaw[:, 1].max()), 3)

        # Hair silhouette above the temples, from the subject mask.
        angles = np.radians(np.linspace(-112, 112, 113))
        hair_c = np.array([u0 * 0.6, 0.15])
        r_hair = _ray_outer(fg > 0, face, hair_c, angles, 2.9)
        r_hair = _median(r_hair, 9)
        r_hair = _smooth_closed(np.clip(r_hair, 0.9, 2.7), 2.5)
        dirs_up = np.stack([np.sin(angles), -np.cos(angles)], axis=1)
        hair_uv = hair_c + r_hair[:, None] * dirs_up
        # Stop where the silhouette meets the face outline at the temples.
        jaw_top = min(jaw[0, 1], jaw[-1, 1])
        keep = hair_uv[:, 1] < jaw_top + 0.15
        if keep.sum() > 10:
            idx = np.flatnonzero(keep)
            hair_uv = hair_uv[idx[0]:idx[-1] + 1]
            bold(hair_uv, hair_c)

        # Regions: head polygon (hair outline + jaw), hair = head minus skin, body = subject below the chin.
        head_poly = np.r_[hair_uv, jaw[::-1]]
        head_mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(head_mask, [face.img(head_poly).round().astype(np.int32)], 255)
        yy, xx = np.mgrid[0:h, 0:w]
        uv_all = face.uv(np.stack([xx, yy], axis=-1).astype(np.float64))
        skin_mask = (skin > 0.5).astype(np.uint8) * 255
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        features = ((np.abs(uv_all[..., 0]) < 1.05) & (uv_all[..., 1] > -0.45)).astype(np.uint8) * 255
        # Hairline: walking up from the brows, where the skin ends. A photo where hair and skin look
        # alike (black and white) gives no clear edge; then use a typical hairline.
        cols = np.linspace(-1.1, 1.1, 45) + u0 * 0.5
        walk = np.linspace(-0.5, -2.4, 96)
        grid = np.stack(np.meshgrid(cols, walk, indexing='ij'), axis=-1)
        on_skin = _sample(skin, face.img(grid)) > 0.35
        in_subject = _sample((fg > 0).astype(np.float32), face.img(grid)) > 0.5
        hairline = np.full(len(cols), np.nan)
        for i, (row, inside) in enumerate(zip(on_skin, in_subject)):
            off = np.flatnonzero(~row | ~inside)
            # Skin running out inside the subject is a hairline; running into the background is not.
            if len(off) and off[0] > 2 and inside[off[0]]:
                hairline[i] = walk[off[0]]
        found = np.isfinite(hairline)
        if found.mean() >= 0.5 and np.nanmedian(hairline) > -1.9:
            hairline = np.interp(cols, cols[found], _median(hairline[found], 5))
            notes['hairline'] = 'measured'
        else:
            hairline = -1.15 - 0.2 * (cols - u0 * 0.5) ** 2
            notes['hairline'] = 'typical'
        above = uv_all[..., 1] < np.interp(uv_all[..., 0], cols, hairline)
        side_hair = (np.abs(uv_all[..., 0] - u0) > 1.0) & (uv_all[..., 1] < 0.25) & (skin < 0.35)
        hair = cv2.bitwise_and(head_mask, ((above | side_hair) & ~(features > 0)).astype(np.uint8) * 255)
        hair = cv2.morphologyEx(hair, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

        chosen = _hair_strands(gray, hair, d)
        lines.extend(chosen)
        notes['hair_strands'] = len(chosen)

        # Eyes, brows and glasses.
        specs = _glasses(face, gray)
        notes['glasses'] = specs is not None
        for side, eye in ((-1, face.eye_a), (1, face.eye_b)):
            e = face.uv(eye)
            ew, eh = 0.40, 0.15
            upper = _ellipse((e[0], e[1] + 0.02), ew / 2, eh, math.pi, 2 * math.pi, 28)
            lower = _ellipse((e[0], e[1] - 0.01), ew * 0.42, eh * 0.55, 0.25 * math.pi, 0.75 * math.pi, 14)
            add(upper)
            add(lower)
            # Pupil: darkest spot near the landmark, so the gaze matches the photo.
            offs = np.stack(np.meshgrid(np.linspace(-0.1, 0.1, 11), np.linspace(-0.05, 0.06, 7)), axis=-1).reshape(-1, 2)
            vals = _sample(gray, face.img(e + offs))
            pupil = e + offs[int(np.argmin(vals))]
            lines.append(_spiral_dot(face.img(pupil), 0.05 * d, max(1.0, 0.55 / mm_per_px)))
            lens_top = specs.top[0 if side < 0 else 1] if specs is not None else None
            # Brow: darkest curve in a narrow band where a brow sits, kept clear of a glasses frame.
            expect = (lens_top - 0.16) if lens_top is not None else e[1] - 0.36
            top_hi = min(expect + 0.11, (lens_top - 0.05) if lens_top is not None else e[1] - 0.16)
            top_lo = expect - 0.16
            brow_pts, depth = _dark_curve(gray, face, (e[0] - 0.25, e[0] + 0.25), top_lo, top_hi, 20)
            brow = None
            good = np.abs(brow_pts[:, 1] - np.median(brow_pts[:, 1])) < 0.06
            if float(np.median(depth)) > 6.0 and good.sum() >= 8:
                pts_ok, wts = brow_pts[good], np.sqrt(depth[good] + 1.0)
                coef = np.polyfit(pts_ok[:, 0], pts_ok[:, 1], 2, w=wts)
                if coef[0] < 0:  # a V or frown is a frame or shadow, not a brow: fall back to a straight fit
                    coef = np.r_[0.0, np.polyfit(pts_ok[:, 0], pts_ok[:, 1], 1, w=wts)]
                coef[0] = min(coef[0], 2.5)
                bu = np.linspace(brow_pts[0, 0], brow_pts[-1, 0], 20)
                bv = np.polyval(coef, bu)
                # Brows run roughly along the eye line: limit the tilt to about 14 degrees.
                mid_v = float(np.polyval(coef, e[0]))
                tilt = np.clip((bv[-1] - bv[0]) / (bu[-1] - bu[0]), -0.25, 0.25)
                bow = bv - (bv[0] + (bv[-1] - bv[0]) * (bu - bu[0]) / (bu[-1] - bu[0]))
                brow = np.stack([bu, mid_v + tilt * (bu - e[0]) + bow - bow[len(bow) // 2]], axis=1)
            if brow is None:
                brow = _ellipse((e[0], expect + 0.1), 0.24, 0.1, 1.15 * math.pi, 1.85 * math.pi, 20)
            add(brow)
            add(brow + [0.0, 0.04])
            if specs is not None:
                outer_u = specs.outer[0 if side < 0 else 1]
                inner_u = side * 0.13
                lens_h = 0.40
                lens_w = abs(outer_u - inner_u)
                add(_rounded_rect(((inner_u + outer_u) / 2, lens_top + lens_h / 2), lens_w, lens_h, 0.1, 8))
                add([[outer_u, lens_top + 0.04], [outer_u + side * 0.12, lens_top + 0.03]])  # temple arm
        if specs is not None:
            bridge_v = min(specs.top) + 0.07
            add(_ellipse((0.0, bridge_v), 0.13, 0.04, 1.0 * math.pi, 2.0 * math.pi, 10))

        # Nose: wings and a rounded tip around the nose landmark.
        n = nose
        add([[n[0] - 0.17, n[1] - 0.06], [n[0] - 0.21, n[1] + 0.02], [n[0] - 0.17, n[1] + 0.09], [n[0] - 0.09, n[1] + 0.10]])
        add([[n[0] + 0.17, n[1] - 0.06], [n[0] + 0.21, n[1] + 0.02], [n[0] + 0.17, n[1] + 0.09], [n[0] + 0.09, n[1] + 0.10]])
        add(_ellipse((n[0], n[1] + 0.06), 0.08, 0.06, 0.15 * math.pi, 0.85 * math.pi, 10))

        # Mouth: the dark lip line between the corners, then a short lower-lip arc.
        span = (min(m_a[0], m_b[0]) - 0.04, max(m_a[0], m_b[0]) + 0.04)
        centre_line = lambda u: m_a[1] + (m_b[1] - m_a[1]) * (u - m_a[0]) / max(m_b[0] - m_a[0], 1e-6)
        us = np.linspace(span[0], span[1], 22)
        lip, depth = _dark_curve(gray, face, span, centre_line(us) - 0.12, centre_line(us) + 0.12, 22)
        mouth = _fit_quadratic(lip, weights=np.sqrt(depth + 1.0), n=22) if float(np.median(depth)) > 4 else np.stack([us, centre_line(us)], 1)
        add(mouth)
        mid_u = float(np.mean(span))
        mw = span[1] - span[0]
        add(_ellipse((mid_u, centre_line(mid_u) + 0.12), mw * 0.22, 0.06, 0.15 * math.pi, 0.85 * math.pi, 12))

        # Ears where the silhouette bulges out past the face outline between eye and nose height.
        for side in (-1, 1):
            rows = jaw[(jaw[:, 1] > 0.0) & (jaw[:, 1] < 0.8) & (np.sign(jaw[:, 0] - u0) == side)]
            if len(rows) < 3:
                continue
            v_mid = 0.35
            edge_u = float(np.interp(v_mid, rows[:, 1][np.argsort(rows[:, 1])], rows[:, 0][np.argsort(rows[:, 1])]))
            ray = np.array([[edge_u + side * t, v_mid] for t in np.linspace(0.02, 0.5, 25)])
            inside = _sample((fg > 0).astype(np.float32), face.img(ray)) > 0.5
            out = np.flatnonzero(~inside)
            bulge = (out[0] if len(out) else len(ray)) * 0.02
            if bulge >= 0.10:
                ear_w = min(0.28, bulge)
                t0, t1 = (-0.5 * math.pi, 0.5 * math.pi) if side > 0 else (0.5 * math.pi, 1.5 * math.pi)
                add(_ellipse((edge_u, v_mid), ear_w, 0.32, t0, t1, 16))
                add(_ellipse((edge_u + side * ear_w * 0.25, v_mid), ear_w * 0.45, 0.16, t0 + 0.1 * math.pi, t1 - 0.1 * math.pi, 10))

        # Neck: two lines down from the jaw to where the skin ends.
        chin_v = float(jaw[:, 1].max())
        for side in (-1, 1):
            u = u0 + side * 0.52
            top = jaw[np.argmin(np.abs(jaw[:, 0] - u) + 10 * (jaw[:, 1] < chin_v - 0.6))]
            ray = np.array([[top[0], top[1] + t] for t in np.linspace(0.05, 1.2, 47)])
            on_skin = _sample(skin, face.img(ray)) > 0.2
            stop = np.flatnonzero(~on_skin)
            length = ray[stop[0]][1] if len(stop) and stop[0] > 3 else top[1] + 0.55
            add([[top[0], top[1] - 0.03], [top[0] - side * 0.02, length]])

    # Clothes: silhouette below the neck and the strongest long edges inside (collar, lapels).
    body = ((fg > 0) & (uv_all[..., 1] > chin_v + 0.1)).astype(np.uint8) * 255
    body = cv2.subtract(body, cv2.dilate(skin_mask, np.ones((3, 3), np.uint8)))
    body = cv2.morphologyEx(body, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    contours, _ = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for cnt in contours:
        pts = cnt.reshape(-1, 2).astype(np.float64)
        # Skip the image border and the mask's own cut just below the chin; neither is a real edge.
        on_border = (pts[:, 0] < 3) | (pts[:, 0] > w - 4) | (pts[:, 1] > h - 4)
        uv_pts = face.uv(pts)
        on_border |= uv_pts[:, 1] < chin_v + 0.18
        if jensen_style:
            # Exclude flat horizontal bottom cut of parsed NECK mask across the center chest.
            grad = np.gradient(uv_pts, axis=0)
            flat_neck = (np.abs(grad[:, 1]) < 0.35 * np.abs(grad[:, 0])) & (np.abs(uv_pts[:, 0] - u0) < 0.85) & (uv_pts[:, 1] > chin_v + 0.35)
            on_border |= flat_neck
        for run in _runs(~on_border):
            seg = pts[run[0]:run[1]]
            if len(seg) > 0.5 * d:
                lines.append(_smooth_open(seg, 0.04 * d))
    heavy = cv2.bilateralFilter(smooth, 9, 60, 9)
    heavy = cv2.GaussianBlur(brightness(heavy), (0, 0), max(1.5, 0.03 * d))
    edges = cv2.Canny(heavy, 18, 45)
    edges = cv2.bitwise_and(edges, cv2.erode(body, np.ones((7, 7), np.uint8)))
    inner, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    inner = sorted(inner, key=lambda c: -cv2.arcLength(c, False))
    collar = [c.reshape(-1, 2).astype(np.float64) for c in inner[:10] if cv2.arcLength(c, False) > 1.2 * d]
    lines.extend(collar)

    # Dark clothes: concentric collar/jacket contours in jensen_style, else diagonal hatching.
    if np.any(body):
        body_l = float(np.median(lab[..., 0][body > 0]))
        notes['body_lightness'] = round(body_l, 1)
        if jensen_style:
            dark = ((lab[..., 0] < max(125.0, min(145.0, body_l + 25.0))) & (body > 0)).astype(np.uint8) * 255
            dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            step_px = max(5, int(round((1.7 if detail else 2.0) / mm_per_px)) | 1)
            ring = dark.copy()
            for _ in range(3):
                if not np.any(ring):
                    break
                r_cnts, _ = cv2.findContours(ring, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                for cnt in r_cnts:
                    if cv2.arcLength(cnt, False) < 1.1 * d:
                        continue
                    pts = cnt.reshape(-1, 2).astype(np.float64)
                    on_edge = (pts[:, 0] < 5) | (pts[:, 0] > w - 6) | (pts[:, 1] > h - 6)
                    for run in _runs(~on_edge):
                        seg = pts[run[0]:run[1]]
                        if len(seg) > 0.45 * d:
                            lines.append(_smooth_open(seg, 0.04 * d))
                ring = cv2.erode(ring, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (step_px, step_px)))
        elif body_l < 95:
            dark = ((lab[..., 0] < body_l + 25) & (body > 0)).astype(np.uint8) * 255
            dark = cv2.erode(dark, np.ones((5, 5), np.uint8))
            spacing_px = max(4, int(math.ceil((2.15 if detail else 2.6) / mm_per_px)))
            for seg in _hatch_mask(dark, angle_deg=40.0, spacing=spacing_px, min_run_px=max(8.0, 4.0 / mm_per_px)):
                fills.append(np.array(seg) * [w, h])
            if body_l < 70:  # a black jacket reads solid in the original: cross-hatch it
                for seg in _hatch_mask(dark, angle_deg=-40.0, spacing=spacing_px, min_run_px=max(8.0, 4.0 / mm_per_px)):
                    fills.append(np.array(seg) * [w, h])
    green_strokes = _heart_halo(face, fg, u0, w, h, mm_per_px, detail=detail) if jensen_style else []
    return Cartoon(face, lines, fills, notes, gray_fills=gray_fills, green_strokes=green_strokes)



def _smooth_open(pts: np.ndarray, sigma_px: float) -> np.ndarray:
    """Gaussian-smooth a pixel polyline along its length (pixel-step contours), ends pinned."""
    half = max(1, int(3 * sigma_px))
    if len(pts) <= 2 * half:
        return pts
    k = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma_px) ** 2)
    k /= k.sum()
    pad = np.r_[np.repeat(pts[:1], half, 0), pts, np.repeat(pts[-1:], half, 0)]
    out = np.c_[np.convolve(pad[:, 0], k, 'valid'), np.convolve(pad[:, 1], k, 'valid')]
    out[0], out[-1] = pts[0], pts[-1]
    return out


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    padded = np.r_[False, mask, False].astype(np.int8)
    diff = np.diff(padded)
    return list(zip(np.flatnonzero(diff == 1), np.flatnonzero(diff == -1)))


def crop_to_bust(bgr: np.ndarray, face: Face, width: int = 760, below: float = 1.9,
                 side: float = 3.3, *, top: float = -2.9, pad_bg: bool = False) -> tuple[np.ndarray, Face]:
    """Crop to head and shoulders like the original cartoon, so a full-length photo still gets a big face.

    The crop is rescaled to `width` pixels, and the landmarks move with it. When `pad_bg` is True,
    any headroom requested beyond the photo edge is filled cleanly so background motifs fit.
    """
    cv2 = _cv2()
    h, w = bgr.shape[:2]
    nose_u = face.uv(face.nose)[0]
    u0 = float(np.clip(-0.9 * nose_u, -0.45, 0.45))
    chin_v = float((face.uv(face.mouth_a)[1] + face.uv(face.mouth_b)[1]) / 2) + 0.62
    corners = face.img(np.array([[u0 - side, top], [u0 + side, top], [u0 - side, chin_v + below], [u0 + side, chin_v + below]]))
    rx0, ry0 = np.floor(corners.min(axis=0)).astype(int)
    rx1, ry1 = np.ceil(corners.max(axis=0)).astype(int)
    x0, y0 = int(max(0, rx0)), int(max(0, ry0))
    x1, y1 = int(min(w, rx1)), int(min(h, ry1))
    if x1 - x0 < 32 or y1 - y0 < 32:
        return bgr, face
    patch = bgr[y0:y1, x0:x1]
    if pad_bg and (rx0 < 0 or ry0 < 0 or rx1 > w or ry1 > h):
        sample_y = min(h - 1, max(0, int(0.06 * h)))
        bg_col = [int(v) for v in np.median(bgr[sample_y:min(h, sample_y + 12), :], axis=(0, 1))]
        patch = cv2.copyMakeBorder(
            patch, max(0, -ry0), max(0, ry1 - h), max(0, -rx0), max(0, rx1 - w),
            cv2.BORDER_CONSTANT, value=bg_col,
        )
        x0, y0 = int(rx0), int(ry0)
    pw = max(1, patch.shape[1])
    ph = max(1, patch.shape[0])
    k = width / float(pw)
    crop = cv2.resize(patch, (width, max(32, int(round(ph * k)))),
                      interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    move = lambda p: (p - [x0, y0]) * k
    return crop, Face(move(face.eye_a), move(face.eye_b), move(face.nose), move(face.mouth_a), move(face.mouth_b),
                      face.detected)


def _normalize_lines(raw_lines: list[np.ndarray], mm_per_px: float, norm: float) -> list[list[list[float]]]:
    from .convert import _rdp_simplify, _resample_smooth

    out: list[list[list[float]]] = []
    for line in raw_lines:
        pts_mm = np.asarray(line, dtype=np.float64) * mm_per_px
        pts_mm = pts_mm[np.r_[True, np.any(np.abs(np.diff(pts_mm, axis=0)) > 1e-9, axis=1)]]
        if len(pts_mm) < 2:
            continue
        if np.hypot(*np.ptp(pts_mm, axis=0)) < 1.2 and len(pts_mm) < 8:
            continue
        pts_mm = _resample_smooth(pts_mm, step=0.4, sigma=0.6)
        pts_mm = _rdp_simplify(pts_mm, 0.08)
        if len(pts_mm) >= 2:
            out.append((pts_mm / mm_per_px / norm).round(5).tolist())
    return out


def _cartoon_paths_impl(
    bgr: np.ndarray,
    *,
    max_black: int,
    max_gray: int = 80,
    size_mm=None,
    face: Face | None = None,
    notes: dict | None = None,
    crop: bool = True,
    jensen_style: bool = False,
    detail: bool = False,
) -> tuple[list, list, list]:
    from .convert import _order_strokes_tsp, _pro_foreground_and_regions, _pro_portrait_paths
    from .path import resolve_size

    if face is None:
        face = detect_face(bgr)
    if face is not None and crop:
        if jensen_style:
            bgr, face = crop_to_bust(bgr, face, below=1.65, side=3.3, top=-3.15, pad_bg=True)
        else:
            bgr, face = crop_to_bust(bgr, face, below=1.25, side=2.9)
    h, w = bgr.shape[:2]
    norm = float(max(w, h))
    if face is not None:
        fg = subject_mask(bgr, face).astype(np.uint8) * 255
    else:
        fg, _, _ = _pro_foreground_and_regions(bgr)
    ys, xs = np.nonzero(fg)
    box = resolve_size(size_mm)
    span = np.array([max(1, np.ptp(xs)), max(1, np.ptp(ys))], dtype=float) if len(xs) else np.array([w, h], float)
    mm_per_px = float(np.min((box - np.minimum(10.0, box * 0.10)) / span))
    if face is None and detail:
        if notes is not None:
            notes['face'] = 'source contours'
        black, gray = _pro_portrait_paths(
            bgr, max_black=max_black, max_gray=max_gray if jensen_style else 0, size_mm=size_mm,
            detail=True, line_threshold=.18,
        )
        # A silhouette can position the decorative heart without supplying invented facial features.
        anchor = estimate_face(fg) if jensen_style else None
        heart = _heart_halo(anchor, fg, 0.0, w, h, mm_per_px, detail=True) if anchor else []
        return black, gray, _order_strokes_tsp(_normalize_lines(heart, mm_per_px, norm))
    art = build(bgr, fg, face, mm_per_px=mm_per_px, jensen_style=jensen_style, detail=detail)
    if notes is not None:
        notes.update(art.notes)

    lines = _normalize_lines(art.lines, mm_per_px, norm)
    fills = [(np.asarray(seg) / norm).round(5).tolist() for seg in art.fills]
    fills.sort(key=lambda p: -float(np.hypot(*np.subtract(p[-1], p[0]))))
    kept_black = [p for p in lines + fills[:max(0, max_black - len(lines))] if len(p) >= 2]

    kept_gray = [(np.asarray(seg) / norm).round(5).tolist() for seg in art.gray_fills if len(seg) >= 2][:max(0, max_gray)]
    kept_green = _normalize_lines(art.green_strokes, mm_per_px, norm)
    return _order_strokes_tsp(kept_black), _order_strokes_tsp(kept_gray), _order_strokes_tsp(kept_green)


def cartoon_portrait_paths(bgr: np.ndarray, *, max_black: int, size_mm=None, face: Face | None = None,
                           notes: dict | None = None, crop: bool = True, detail: bool = False) -> tuple[list, list]:
    """Black stroke polylines for the cartoon style, normalised by the larger image side."""
    black, _, _ = _cartoon_paths_impl(
        bgr, max_black=max_black, max_gray=0, size_mm=size_mm, face=face, notes=notes, crop=crop, detail=detail
    )
    return black, []


def jensen_portrait_paths(bgr: np.ndarray, *, max_black: int, max_gray: int = 80, size_mm=None,
                          face: Face | None = None, notes: dict | None = None, crop: bool = True,
                          detail: bool = False) -> tuple[list, list, list]:
    """Jensen-style cartoon polylines (black outlines, gray hair hatch, green heart halo)."""
    return _cartoon_paths_impl(
        bgr, max_black=max_black, max_gray=max_gray, size_mm=size_mm, face=face, notes=notes, crop=crop,
        jensen_style=True, detail=detail,
    )
