"""Convert portrait photos into marker stroke JSON and previews."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

from .path import resolve_size, strokes

INK = {'black': '#242423', 'green': '#45a35a', 'gray': '#888885', 'orange': '#de752a'}
STYLES = ('sketch', 'fine', 'marker', 'pro', 'cartoon', 'jensen', 'vectorpd', 'ehsv', 'trace', 'gemini', 'remote', 'pixel')
QUALITIES = ('high', 'standard', 'claude')
_HIGH_CAPS = {
    'sketch': (650, 440), 'fine': (650, 230), 'marker': (350, 150),
    'pro': (480, 200), 'cartoon': (360, 0), 'jensen': (420, 150),
    'ehsv': (420, 0), 'trace': (640, 260),
}


def _cv2():
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "Image conversion requires OpenCV (cv2). Install opencv-python-headless or run with lelab."
        ) from exc
    return cv2


def load_picture(image_path) -> np.ndarray:
    """Decode an upright BGR image and composite transparency over blank paper."""
    cv2 = _cv2()
    try:
        with Image.open(image_path) as source:
            rgba = ImageOps.exif_transpose(source).convert('RGBA')
    except UnidentifiedImageError:
        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr is not None:
            return bgr
        raise ValueError('Could not decode this image. Export it as JPEG, PNG, or WebP and try again.') from None
    except Image.DecompressionBombError:
        raise ValueError('This image is too large to convert. Resize it and try again.') from None
    paper = Image.new('RGBA', rgba.size, 'white')
    paper.alpha_composite(rgba)
    return cv2.cvtColor(np.asarray(paper), cv2.COLOR_RGBA2BGR)


def colour_space() -> str:
    """'hsv' (default) or 'lab', from PORTRAIT_COLOUR. The neural models always get RGB/BGR.

    On eight test portraits HSV matched LAB and separated people from busy backgrounds better.
    """
    import os
    return 'lab' if os.environ.get('PORTRAIT_COLOUR', '').strip().lower() == 'lab' else 'hsv'


def colour_features(bgr: np.ndarray) -> np.ndarray:
    """Three uint8 channels: brightness, then two colour axes (LAB, or HSV with hue on a circle).

    HSV hue wraps at red (skin sits near 0-25, pinks near 170-180), so it is encoded as the point
    (S cos H, S sin H): neighbouring hues stay neighbours and grey pixels sit at the centre.
    """
    cv2 = _cv2()
    if colour_space() == 'lab':
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    h, s_, v = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV))
    angle = h.astype(np.float32) * (np.pi / 90.0)
    chroma = 0.25 * s_.astype(np.float32)
    a = np.clip(128 + chroma * np.cos(angle), 0, 255).astype(np.uint8)
    b = np.clip(128 + chroma * np.sin(angle), 0, 255).astype(np.uint8)
    return cv2.merge([v, a, b])


def brightness(bgr: np.ndarray) -> np.ndarray:
    """Single-channel uint8 brightness: HSV value (V), or luma in LAB mode."""
    cv2 = _cv2()
    if colour_space() == 'lab':
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[:, :, 2]


def _order_nearest_neighbor(polylines: list[list[list[float]]]) -> list[list[list[float]]]:
    if len(polylines) <= 2:
        return polylines
    remaining = list(polylines)
    ordered = [remaining.pop(0)]
    cur = ordered[0][-1]
    while remaining:
        best_i = 0
        best_d = float('inf')
        flip = False
        for i, poly in enumerate(remaining):
            d0 = (poly[0][0] - cur[0]) ** 2 + (poly[0][1] - cur[1]) ** 2
            if d0 < best_d:
                best_d, best_i, flip = d0, i, False
            d1 = (poly[-1][0] - cur[0]) ** 2 + (poly[-1][1] - cur[1]) ** 2
            if d1 < best_d:
                best_d, best_i, flip = d1, i, True
        chosen = remaining.pop(best_i)
        if flip:
            chosen = list(reversed(chosen))
        ordered.append(chosen)
        cur = chosen[-1]
    return ordered


def _poly_len(poly: list[list[float]]) -> float:
    return sum(
        math.hypot(poly[i][0] - poly[i - 1][0], poly[i][1] - poly[i - 1][1])
        for i in range(1, len(poly))
    )


def _contours_to_polys(contours, w: int, h: int, eps: float = 1.4, min_arc: float = 14.0) -> list[list[list[float]]]:
    cv2 = _cv2()
    polys: list[list[list[float]]] = []
    for cnt in contours:
        if len(cnt) < 2 or cv2.arcLength(cnt, False) < min_arc:
            continue
        approx = cv2.approxPolyDP(cnt, epsilon=eps, closed=False).reshape(-1, 2)
        if len(approx) < 2:
            continue
        pts = [[round(float(x) / w, 5), round(float(y) / h, 5)] for x, y in approx]
        dedup = [pts[0]]
        for pt in pts[1:]:
            if pt != dedup[-1]:
                dedup.append(pt)
        if len(dedup) >= 2:
            polys.append(dedup)
    return polys


def _hatch_mask(mask: np.ndarray, angle_deg: float, spacing: int, min_run_px: float = 12.0) -> list[list[list[float]]]:
    cv2 = _cv2()
    h, w = mask.shape[:2]
    if not np.any(mask):
        return []
    center = (w / 2.0, h / 2.0)
    rot = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    inv = cv2.getRotationMatrix2D(center, -angle_deg, 1.0)
    warped = cv2.warpAffine(mask, rot, (w, h), flags=cv2.INTER_NEAREST)
    polys: list[list[list[float]]] = []
    for y in range(spacing // 2, h, spacing):
        row = warped[y] > 0
        if not np.any(row):
            continue
        padded = np.concatenate(([False], row, [False]))
        diff = np.diff(padded.astype(np.int8))
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0] - 1
        for x0, x1 in zip(starts, ends):
            if (x1 - x0) < min_run_px:
                continue
            pts = np.array([[x0, y], [x1, y]], dtype=np.float32)
            orig = (inv[:, :2] @ pts.T).T + inv[:, 2]
            p0 = [round(float(np.clip(orig[0, 0] / w, 0.0, 1.0)), 5), round(float(np.clip(orig[0, 1] / h, 0.0, 1.0)), 5)]
            p1 = [round(float(np.clip(orig[1, 0] / w, 0.0, 1.0)), 5), round(float(np.clip(orig[1, 1] / h, 0.0, 1.0)), 5)]
            if p0 != p1:
                polys.append([p0, p1])
    return polys


def _thin_corners(edge_mask: np.ndarray) -> np.ndarray:
    m = (edge_mask > 0).copy()
    h, w = m.shape
    if h < 3 or w < 3:
        return m.astype(np.uint8) * 255
    p = m[1:-1, 1:-1]
    n, s, e, west = m[:-2, 1:-1], m[2:, 1:-1], m[1:-1, 2:], m[1:-1, :-2]
    nw, ne, sw, se = m[:-2, :-2], m[:-2, 2:], m[2:, :-2], m[2:, 2:]
    drop = p & ((n & e & ~sw) | (e & s & ~nw) | (s & west & ~ne) | (west & n & ~se))
    m[1:-1, 1:-1][drop] = False
    return m.astype(np.uint8) * 255


def _trace_skeleton_paths(edge_mask: np.ndarray, w: int, h: int, eps: float = 1.1, min_arc: float = 10.0) -> list[list[list[float]]]:
    cv2 = _cv2()
    thinned = _thin_corners(edge_mask) > 0
    ys, xs = np.where(thinned)
    if len(xs) == 0:
        return []
    pixels = set(zip(xs.tolist(), ys.tolist()))
    offsets = ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))
    nbrs = {
        pt: [(pt[0] + dx, pt[1] + dy) for dx, dy in offsets if (pt[0] + dx, pt[1] + dy) in pixels]
        for pt in pixels
    }
    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    raw_chains: list[list[tuple[int, int]]] = []

    def mark_edge(a, b):
        visited_edges.add((a, b) if a < b else (b, a))

    def has_edge(a, b):
        return ((a, b) if a < b else (b, a)) in visited_edges

    def walk(start, nxt):
        chain = [start, nxt]
        mark_edge(start, nxt)
        prev, cur = start, nxt
        while True:
            cands = [n for n in nbrs[cur] if n != prev and not has_edge(cur, n)]
            if not cands:
                break
            vx, vy = cur[0] - prev[0], cur[1] - prev[1]
            vlen = math.hypot(vx, vy) or 1.0
            best_pt, best_dot = None, 0.0
            for n in cands:
                nx, ny = n[0] - cur[0], n[1] - cur[1]
                nlen = math.hypot(nx, ny) or 1.0
                dot = (vx * nx + vy * ny) / (vlen * nlen)
                if dot >= best_dot:
                    best_dot, best_pt = dot, n
            if best_pt is None:
                break
            mark_edge(cur, best_pt)
            chain.append(best_pt)
            prev, cur = cur, best_pt
            if cur == start:
                break
        return chain

    for group in (
        [p for p, adj in nbrs.items() if len(adj) == 1],
        [p for p, adj in nbrs.items() if len(adj) > 2],
        list(pixels),
    ):
        for pt in group:
            for nb in nbrs[pt]:
                if not has_edge(pt, nb):
                    raw_chains.append(walk(pt, nb))

    polys: list[list[list[float]]] = []
    for chain in raw_chains:
        if len(chain) < 2:
            continue
        arr = np.array(chain, dtype=np.float32).reshape(-1, 1, 2)
        if cv2.arcLength(arr, False) < min_arc:
            continue
        approx = cv2.approxPolyDP(arr, epsilon=eps, closed=False).reshape(-1, 2)
        if len(approx) < 2:
            continue
        pts = [
            [round(float(np.clip(x / w, 0.0, 1.0)), 5), round(float(np.clip(y / h, 0.0, 1.0)), 5)]
            for x, y in approx
        ]
        dedup = [pts[0]]
        for pt in pts[1:]:
            if pt != dedup[-1]:
                dedup.append(pt)
        if len(dedup) >= 2:
            polys.append(dedup)
    return polys


def _foreground_mask(bgr: np.ndarray, *, keep_top_title: bool = False) -> np.ndarray:
    cv2 = _cv2()
    h, w = bgr.shape[:2]
    lab = colour_features(bgr).astype(np.float32)
    gray = brightness(bgr)
    margin_pts = np.concatenate([lab[:, :12, :].reshape(-1, 3), lab[:, -12:, :].reshape(-1, 3)], axis=0)
    margin_gray = np.concatenate([gray[:, :12].ravel(), gray[:, -12:].ravel()])
    bright_bg = margin_pts[margin_gray >= np.percentile(margin_gray, 55)]
    bg_med = np.median(bright_bg if len(bright_bg) else margin_pts, axis=0)
    dist = np.linalg.norm(lab - bg_med, axis=2)
    grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))

    fg = ((dist > 24.0) | (grad > 28.0)).astype(np.uint8) * 255
    if keep_top_title:
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    else:
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        fg[:2, :] = 0

    num, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
    out = np.zeros_like(fg)
    if num > 1:
        candidates = [
            i for i in range(1, num)
            if stats[i, cv2.CC_STAT_WIDTH] > w * 0.18 and stats[i, cv2.CC_STAT_HEIGHT] > h * 0.25
        ]
        best = max(candidates, key=lambda i: stats[i, cv2.CC_STAT_AREA]) if candidates else (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))
        # A light collar can split the head from the torso; keep every big subject part, not just one.
        keep = [i for i in candidates if stats[i, cv2.CC_STAT_AREA] >= 0.15 * stats[best, cv2.CC_STAT_AREA]] or [best]
        out = np.where(np.isin(labels, keep), 255, 0).astype(np.uint8)
        ext, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, ext, -1, 255, cv2.FILLED)
        if keep_top_title:
            top_limit = int(h * 0.31)
            for idx in range(1, num):
                if idx == best:
                    continue
                _, y, _, ch, area = stats[idx]
                if y + ch <= top_limit and area >= 600 and ch >= 35:
                    out[labels == idx] = 255
    fg = out
    fg[0, :] = 0
    fg[-1, :] = 0
    fg[:, 0] = 0
    fg[:, -1] = 0
    return fg


def _detect_face_region(bgr: np.ndarray, fg: np.ndarray) -> tuple[tuple[int, int, int, int] | None, np.ndarray | None]:
    cv2 = _cv2()
    h, w = bgr.shape[:2]
    fg_rows = np.where(fg.any(axis=1))[0]
    if len(fg_rows) == 0:
        return None, None
    top_y, bot_y = int(fg_rows[0]), int(fg_rows[-1])
    upper_limit = min(h, top_y + int((bot_y - top_y) * 0.68))

    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    _, cr, cb = cv2.split(ycrcb)
    diff = cr.astype(np.int16) - cb.astype(np.int16)
    skin = ((fg > 0) & (cr >= 136) & (cr <= 188) & (cb <= 120) & (diff >= 18)).astype(np.uint8) * 255
    skin[upper_limit:, :] = 0
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))

    num, labels, stats, _ = cv2.connectedComponentsWithStats(skin)
    if num > 1:
        cands = [
            i for i in range(1, num)
            if stats[i, cv2.CC_STAT_AREA] >= (w * h * 0.012) and stats[i, cv2.CC_STAT_HEIGHT] >= 35
        ]
        if cands:
            best = max(cands, key=lambda i: stats[i, cv2.CC_STAT_AREA])
            fx, fy, fw, fh, _ = stats[best]
            chin_y = min(int(fy + fh), int(fy + fw * 1.12))
            face_skin = np.where(labels == best, 255, 0).astype(np.uint8)
            face_skin[chin_y:, :] = 0
            return (int(fx), int(fy), int(fw), int(chin_y - fy)), face_skin

    row_spans: list[tuple[int, int, int]] = []
    scan_end = min(h, top_y + int((bot_y - top_y) * 0.45))
    for r in range(top_y, scan_end):
        cols = np.where(fg[r] > 0)[0]
        if len(cols) > 20:
            row_spans.append((r, int(cols[0]), int(cols[-1] - cols[0])))
    if row_spans:
        head_w = float(np.percentile([sp[2] for sp in row_spans], 90))
        med_left = float(np.median([sp[1] for sp in row_spans if sp[2] >= head_w * 0.78] or [sp[1] for sp in row_spans]))
        fx = max(0, int(med_left + head_w * 0.08))
        fw = max(32, int(head_w * 0.84))
        fy = min(bot_y - 32, top_y + int(head_w * 0.22))
        chin_y = min(bot_y, top_y + int(head_w * 1.16))
        if chin_y > fy + 32:
            face_skin = np.zeros_like(fg)
            cx, cy = fx + fw // 2, fy + (chin_y - fy) // 2
            cv2.ellipse(face_skin, (cx, cy), (max(16, fw // 2), max(16, (chin_y - fy) // 2)), 0, 0, 360, 255, -1)
            face_skin = cv2.bitwise_and(face_skin, fg)
            return (fx, fy, fw, chin_y - fy), face_skin
    return None, None


def _landmark_face_region(fg, face):
    cv2 = _cv2()
    phase = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    chin = float(face.uv((face.mouth_a + face.mouth_b) / 2)[1]) + .58
    horizontal = np.clip(-.85 * face.uv(face.nose)[0], -.4, .4)
    mid = (chin - .95) / 2
    oval = np.column_stack((horizontal + 1.18 * np.cos(phase), mid + (chin - mid) * np.sin(phase)))
    mask = np.zeros_like(fg)
    cv2.fillConvexPoly(mask, face.img(oval).round().astype(np.int32), 255)
    return cv2.boundingRect(mask), cv2.bitwise_and(mask, fg)


def _eye_accents(bgr, face, polylines, size_mm):
    """Keep small dark eye marks that would otherwise vanish when contours are cleaned."""
    from .cartoon import _pupil, _spiral_dot

    if not polylines:
        return []
    h, w = bgr.shape[:2]
    norm = max(h, w)
    box = resolve_size(size_mm)
    span = np.maximum(np.ptp(np.concatenate(polylines), axis=0), 1e-6)
    mm_per_pixel = float(np.min((box - np.minimum(10.0, box * .10)) / span)) / norm
    gray = _cv2().GaussianBlur(brightness(bgr), (3, 3), 0)
    accents = []
    for eye in (face.eye_a, face.eye_b):
        x, y = eye.round().astype(int)
        if not (0 <= x < w and 0 <= y < h):
            continue
        r = max(2, round(.13 * face.d))
        patch = gray[max(0, y-r):min(h, y+r+1), max(0, x-r):min(w, x+r+1)]
        if patch.size == 0 or np.ptp(np.percentile(patch, [10, 85])) < 23:
            continue
        centre = face.img(_pupil(gray, face, face.uv(eye)))
        radius = .033 * face.d
        dot = _spiral_dot(centre, radius, radius / 2.4)
        if np.all(dot >= 0) and np.all(dot < [w, h]) and _poly_arc_mm(dot * mm_per_pixel) >= 3.85:
            accents.append((dot / norm).round(5).tolist())
    return accents


def _detect_face_ratios(gray: np.ndarray, face_box: tuple[int, int, int, int] | None = None) -> tuple[float, float, float]:
    h = gray.shape[0]
    if face_box is not None:
        _, fy, _, fh = face_box
        return max(0.0, (fy - 0.65 * fh) / h), min(1.0, (fy + 0.15 * fh) / h), min(0.95, (fy + 1.02 * fh) / h)
    return 0.0, 0.21, 0.40


def _trace_residual_flow_strokes(
    residual: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    fg: np.ndarray,
    *,
    max_strokes: int,
    min_peak: float = 0.20,
    min_walk: float = 0.08,
    step_px: float = 3.0,
    max_steps: int = 18,
    ink_drop: float = 0.42,
    ink_radius: int = 4,
    angle_bias_deg: float = 0.0,
    fixed_angle_deg: float | None = None,
    coherence: np.ndarray | None = None,
) -> list[list[list[float]]]:
    cv2 = _cv2()
    h, w = residual.shape
    norm = float(max(w, h))
    work = residual.copy()
    fg_bool = fg > 0

    if fixed_angle_deg is not None:
        fx0, fy0 = math.cos(math.radians(fixed_angle_deg)), math.sin(math.radians(fixed_angle_deg))
        if coherence is not None:
            w_flow = np.clip((coherence - 0.35) / 0.40, 0.0, 1.0)
            dot = tx * fx0 + ty * fy0
            sx = np.where(dot < 0.0, -tx, tx)
            sy = np.where(dot < 0.0, -ty, ty)
            ftx = (w_flow * sx + (1.0 - w_flow) * fx0).astype(np.float32)
            fty = (w_flow * sy + (1.0 - w_flow) * fy0).astype(np.float32)
            nrm = np.hypot(ftx, fty) + 1e-6
            ftx /= nrm
            fty /= nrm
        else:
            ftx = np.full((h, w), fx0, dtype=np.float32)
            fty = np.full((h, w), fy0, dtype=np.float32)
    elif angle_bias_deg != 0.0:
        ca, sa = math.cos(math.radians(angle_bias_deg)), math.sin(math.radians(angle_bias_deg))
        ftx = tx * ca - ty * sa
        fty = tx * sa + ty * ca
    else:
        ftx, fty = tx, ty

    ds = 4
    sw, sh = max(16, w // ds), max(16, h // ds)
    polys: list[list[list[float]]] = []

    def trace_dir(x0: float, y0: float, sign: float) -> list[tuple[float, float]]:
        pts: list[tuple[float, float]] = []
        x, y = x0, y0
        vx, vy = 0.0, 0.0
        for step in range(max_steps):
            ix, iy = int(round(x)), int(round(y))
            if ix < 1 or ix >= w - 1 or iy < 1 or iy >= h - 1 or not fg_bool[iy, ix]:
                break
            if step > 1 and work[iy, ix] < min_walk:
                break
            gx, gy = float(ftx[iy, ix]), float(fty[iy, ix])
            if step == 0:
                vx, vy = gx * sign, gy * sign
            else:
                if (gx * vx + gy * vy) < 0.0:
                    gx, gy = -gx, -gy
                vx = 0.55 * vx + 0.45 * gx
                vy = 0.55 * vy + 0.45 * gy
                nrm = math.hypot(vx, vy)
                if nrm < 1e-6:
                    break
                vx, vy = vx / nrm, vy / nrm
            x += vx * step_px
            y += vy * step_px
            pts.append((x, y))
        return pts

    for _ in range(max_strokes):
        blurred = cv2.GaussianBlur(work, (9, 9), 0)
        small = cv2.resize(blurred, (sw, sh), interpolation=cv2.INTER_AREA)
        iy_s, ix_s = divmod(int(np.argmax(small)), sw)
        if float(small[iy_s, ix_s]) < min_peak:
            break
        y0 = min(h - 2, max(1, iy_s * ds + ds // 2))
        x0 = min(w - 2, max(1, ix_s * ds + ds // 2))
        patch = blurred[max(1, y0 - 2) : min(h - 1, y0 + 3), max(1, x0 - 2) : min(w - 1, x0 + 3)]
        py_loc, px_loc = divmod(int(np.argmax(patch)), patch.shape[1])
        y0 = max(1, y0 - 2) + py_loc
        x0 = max(1, x0 - 2) + px_loc

        fwd = trace_dir(float(x0), float(y0), 1.0)
        bwd = trace_dir(float(x0), float(y0), -1.0)
        raw_pts = list(reversed(bwd)) + [(float(x0), float(y0))] + fwd
        if len(raw_pts) < 4:
            cv2.circle(work, (x0, y0), ink_radius + 2, 0.0, -1)
            continue
        arr = np.array(raw_pts, dtype=np.float32).reshape(-1, 1, 2)
        if cv2.arcLength(arr, False) < 9.0:
            cv2.circle(work, (x0, y0), ink_radius + 2, 0.0, -1)
            continue

        ink_mask = np.zeros((h, w), dtype=np.float32)
        int_pts = np.round(raw_pts).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(ink_mask, [int_pts], False, ink_drop, thickness=max(2, ink_radius * 2 - 1), lineType=cv2.LINE_AA)
        work = np.maximum(0.0, work - cv2.GaussianBlur(ink_mask, (7, 7), 0))

        approx = cv2.approxPolyDP(arr, epsilon=0.85, closed=False).reshape(-1, 2)
        if len(approx) >= 2:
            norm_pts = [
                [round(float(np.clip(px / norm, 0.0, 1.0)), 5), round(float(np.clip(py / norm, 0.0, 1.0)), 5)]
                for px, py in approx
            ]
            if norm_pts[0] != norm_pts[-1] or len(norm_pts) > 2:
                polys.append(norm_pts)
    return polys


def _sketch_portrait_paths(
    bgr: np.ndarray,
    fg: np.ndarray,
    face_box: tuple[int, int, int, int] | None,
    face_skin: np.ndarray | None,
    *,
    max_black: int,
    max_gray: int,
    detail: bool = False,
) -> tuple[list[list[list[float]]], list[list[list[float]]]]:
    cv2 = _cv2()
    h, w = bgr.shape[:2]
    norm = float(max(w, h))
    smooth = cv2.bilateralFilter(bgr, d=9, sigmaColor=24, sigmaSpace=24)
    lum = colour_features(smooth)[:, :, 0].astype(np.float32)

    fg_rows = np.where(fg.any(axis=1))[0]
    top_fg_y = int(fg_rows[0]) if len(fg_rows) else 0
    chin_y = (face_box[1] + face_box[3]) if face_box is not None else int(h * 0.52)

    if face_skin is not None:
        hair_zone = np.zeros_like(fg)
        hair_zone[top_fg_y : min(h, int(chin_y * 0.94)), :] = fg[top_fg_y : min(h, int(chin_y * 0.94)), :]
        hair_zone = cv2.subtract(hair_zone, cv2.dilate(face_skin, np.ones((5, 5), np.uint8)))
        face_zone = cv2.bitwise_and(cv2.dilate(face_skin, np.ones((11, 11), np.uint8)), fg)
        face_zone = cv2.subtract(face_zone, cv2.dilate(hair_zone, np.ones((7, 7), np.uint8)))
    else:
        hair_zone = np.zeros_like(fg)
        face_zone = np.zeros_like(fg)
        face_zone[:chin_y, :] = fg[:chin_y, :]

    neck_collar_zone = np.zeros_like(fg)
    if face_box is not None:
        fx, _, fw, _ = face_box
        nc_x0, nc_x1 = max(0, int(fx + fw * 0.04)), min(w, int(fx + fw * 0.96))
        neck_collar_zone[max(0, chin_y - 4) : min(h, int(h * 0.85)), nc_x0:nc_x1] = 255
        neck_collar_zone = cv2.bitwise_and(neck_collar_zone, fg)
    body_zone = cv2.subtract(fg, cv2.bitwise_or(face_zone, hair_zone))

    gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (19, 19), 0)
    jxy = cv2.GaussianBlur(gx * gy, (19, 19), 0)
    jyy = cv2.GaussianBlur(gy * gy, (19, 19), 0)
    phi = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
    tx, ty = -np.sin(phi).astype(np.float32), np.cos(phi).astype(np.float32)
    coh = (np.hypot(jxx - jyy, 2.0 * jxy) / (jxx + jyy + 1e-4)).astype(np.float32)

    blur_l = cv2.GaussianBlur(lum, (0, 0), sigmaX=22.0)
    local_detail = np.clip((blur_l - lum) / np.maximum(blur_l, 40.0), 0.0, 0.75)
    tone_dark = np.clip((188.0 - lum) / 172.0, 0.0, 1.0)

    face_vals = lum[face_zone > 0]
    hi_skin = float(np.percentile(face_vals, 80)) if len(face_vals) > 50 else 150.0
    lo_skin = float(np.percentile(face_vals, 3)) if len(face_vals) > 50 else 15.0
    face_dark = np.clip(0.68 * ((hi_skin - lum) / max(hi_skin - lo_skin, 40.0)) + 0.55 * local_detail, 0.0, 1.0)
    face_dark[face_zone == 0] = 0.0

    neck_vals = lum[(neck_collar_zone > 0) & (lum > 105)]
    hi_shirt = float(np.percentile(neck_vals, 85)) if len(neck_vals) > 50 else 185.0
    shirt_shadow = np.clip((hi_shirt - lum) / 85.0, 0.0, 1.0)
    shirt_shadow[(neck_collar_zone == 0) | (lum < 85)] = 0.0

    hair_med_lum = float(np.median(lum[hair_zone > 0])) if np.any(hair_zone > 0) else 80.0
    is_light_hair = hair_med_lum >= 120.0
    if is_light_hair:
        fine_strands = np.clip((cv2.GaussianBlur(lum, (0, 0), sigmaX=5.0) - lum) / np.maximum(lum, 50.0), 0.0, 0.40)
        hair_dark = np.clip(2.4 * fine_strands + 1.2 * local_detail + 0.30 * np.clip((228.0 - lum) / 145.0, 0.0, 1.0), 0.0, 1.0)
    else:
        hair_dark = np.clip(0.85 * tone_dark + 0.55 * local_detail, 0.0, 1.0)
    hair_dark[hair_zone == 0] = 0.0

    body_dark = np.clip(0.85 * tone_dark + 0.45 * local_detail, 0.0, 1.0)
    body_dark[body_zone == 0] = 0.0

    n_g_face = max(45, int(max_gray * 0.25))
    n_g_neck = max(18, int(max_gray * 0.08))
    n_g_hair = max(55, int(max_gray * (0.32 if is_light_hair else 0.16)))
    n_g_body = max(50, max_gray - n_g_face - n_g_neck - n_g_hair)

    face_midtone = np.where((face_dark >= 0.16) & (face_dark <= 0.56), (face_dark - 0.14) / 0.45, 0.0).astype(np.float32)
    g_face = _trace_residual_flow_strokes(
        np.clip(face_midtone, 0.0, 1.0), tx, ty, face_zone,
        max_strokes=n_g_face, min_peak=0.18, min_walk=0.07, step_px=2.4, max_steps=11,
        ink_drop=0.44, ink_radius=4, fixed_angle_deg=-40.0,
    )
    g_neck = _trace_residual_flow_strokes(
        np.clip((shirt_shadow - 0.18) / 0.82, 0.0, 1.0), tx, ty, neck_collar_zone,
        max_strokes=n_g_neck, min_peak=0.18, min_walk=0.08, step_px=2.6, max_steps=12,
        ink_drop=0.46, ink_radius=4, fixed_angle_deg=-36.0,
    )
    g_hair = _trace_residual_flow_strokes(
        np.clip((hair_dark - (0.06 if is_light_hair else 0.18)) / 0.90, 0.0, 1.0), tx, ty, hair_zone,
        max_strokes=n_g_hair, min_peak=(0.10 if is_light_hair else 0.18), min_walk=(0.04 if is_light_hair else 0.08),
        step_px=2.8, max_steps=16, ink_drop=0.42, ink_radius=3 if detail else 4,
        angle_bias_deg=(0.0 if is_light_hair else 25.0),
    )
    g_body1 = _trace_residual_flow_strokes(
        np.clip((body_dark - 0.18) / 0.82, 0.0, 1.0), tx, ty, body_zone,
        max_strokes=int(n_g_body * 0.68), min_peak=0.18, min_walk=0.08, step_px=3.2, max_steps=20,
        ink_drop=0.56, ink_radius=6, fixed_angle_deg=-38.0, coherence=coh,
    )
    g_body2 = _trace_residual_flow_strokes(
        np.clip((body_dark - 0.42) / 0.58, 0.0, 1.0), tx, ty, body_zone,
        max_strokes=max(15, n_g_body - len(g_body1)), min_peak=0.22, min_walk=0.10, step_px=3.0, max_steps=18,
        ink_drop=0.58, ink_radius=6, fixed_angle_deg=-8.0,
    )
    gray_polys = _order_nearest_neighbor(g_face + g_neck + g_hair + g_body1 + g_body2)

    gray_sharp = brightness(cv2.bilateralFilter(bgr, d=5, sigmaColor=14, sigmaSpace=14))
    gray_u8 = np.clip(lum, 0, 255).astype(np.uint8)
    edges_body = cv2.bitwise_and(cv2.Canny(gray_u8, 52, 132), cv2.subtract(fg, face_zone))
    edges_face_clean = cv2.bitwise_and(cv2.Canny(gray_sharp, 42, 112), face_zone)
    fg_outline = cv2.Canny(cv2.morphologyEx(fg, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)), 80, 160)
    fg_outline[:6, :] = 0
    fg_outline[-4:, :] = 0
    fg_outline[:, :4] = 0
    fg_outline[:, -4:] = 0

    anchor_edges = cv2.bitwise_or(cv2.bitwise_or(edges_body, edges_face_clean), fg_outline)
    anchor_polys = _trace_skeleton_paths(anchor_edges, int(norm), int(norm),
                                         eps=0.7 if detail else 0.9, min_arc=6.5 if detail else 8.0)
    face_anch = [p for p in anchor_polys if any(pt[1] * norm < chin_y + 18 for pt in p)]
    body_anch = sorted([p for p in anchor_polys if all(pt[1] * norm >= chin_y + 18 for pt in p) and _poly_len(p) >= 0.015], key=_poly_len, reverse=True)
    anchor_keep = sorted(face_anch, key=_poly_len, reverse=True)[:160 if detail else 115] + body_anch[:70 if detail else 45]

    rem_b = max(60, max_black - len(anchor_keep))
    n_b_face = max(55, int(rem_b * (0.34 if is_light_hair else 0.28)))
    n_b_hair = max(20, int(rem_b * (0.16 if is_light_hair else 0.44)))
    n_b_body = max(35, rem_b - n_b_face - n_b_hair)

    b_face = _trace_residual_flow_strokes(
        np.clip((face_dark - 0.50) / 0.50, 0.0, 1.0), tx, ty, face_zone,
        max_strokes=n_b_face, min_peak=0.17, min_walk=0.07, step_px=1.8, max_steps=9,
        ink_drop=0.38, ink_radius=2, fixed_angle_deg=4.0, coherence=coh,
    )
    hair_thresh = 0.65 if is_light_hair else 0.45
    b_hair1 = _trace_residual_flow_strokes(
        np.clip((hair_dark - hair_thresh) / max(1.0 - hair_thresh, 0.2), 0.0, 1.0), tx, ty, hair_zone,
        max_strokes=(n_b_hair if is_light_hair else int(n_b_hair * 0.65)),
        min_peak=0.18, min_walk=0.08, step_px=2.8, max_steps=15,
        ink_drop=0.48, ink_radius=4, angle_bias_deg=0.0,
    )
    b_hair2 = (
        []
        if is_light_hair
        else _trace_residual_flow_strokes(
            np.clip((hair_dark - 0.60) / 0.40, 0.0, 1.0), tx, ty, hair_zone,
            max_strokes=max(10, n_b_hair - len(b_hair1)), min_peak=0.22, min_walk=0.10, step_px=2.5, max_steps=12,
            ink_drop=0.52, ink_radius=4, angle_bias_deg=48.0,
        )
    )
    b_body1 = _trace_residual_flow_strokes(
        np.clip((body_dark - 0.50) / 0.50, 0.0, 1.0), tx, ty, body_zone,
        max_strokes=int(n_b_body * 0.64), min_peak=0.20, min_walk=0.08, step_px=3.0, max_steps=18,
        ink_drop=0.58, ink_radius=6, fixed_angle_deg=-38.0, coherence=coh,
    )
    b_body2 = _trace_residual_flow_strokes(
        np.clip((body_dark - 0.68) / 0.32, 0.0, 1.0), tx, ty, body_zone,
        max_strokes=max(10, n_b_body - len(b_body1)), min_peak=0.24, min_walk=0.10, step_px=2.8, max_steps=16,
        ink_drop=0.60, ink_radius=6, fixed_angle_deg=18.0,
    )
    black_polys = _order_nearest_neighbor(anchor_keep + b_face + b_hair1 + b_hair2 + b_body1 + b_body2)
    return black_polys, gray_polys


def _fine_pen_paths(
    bgr: np.ndarray,
    fg: np.ndarray,
    face_box: tuple[int, int, int, int] | None,
    face_skin: np.ndarray | None,
    chin_v: float,
    *,
    max_black: int,
    max_gray: int,
    detail: bool = False,
) -> tuple[list[list[list[float]]], list[list[list[float]]]]:
    cv2 = _cv2()
    h, w = bgr.shape[:2]
    smooth = cv2.bilateralFilter(bgr, d=9, sigmaColor=24, sigmaSpace=24)
    gray = brightness(smooth)
    hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV)
    chin_px = int(h * chin_v)
    if face_skin is not None:
        face_mask = cv2.bitwise_and(cv2.dilate(face_skin, np.ones((21, 21), np.uint8)), fg)
    else:
        face_mask = np.zeros_like(fg)
        face_mask[:chin_px, :] = fg[:chin_px, :]

    fg_rows = np.where(fg.any(axis=1))[0]
    top_fg_y = int(fg_rows[0]) if len(fg_rows) else 0
    hair_zone = np.zeros_like(fg)
    hair_zone[top_fg_y : min(h, int(chin_px * 0.94)), :] = fg[top_fg_y : min(h, int(chin_px * 0.94)), :]
    if face_skin is not None:
        hair_zone = cv2.subtract(hair_zone, cv2.dilate(face_skin, np.ones((5, 5), np.uint8)))

    gray_soft = brightness(cv2.bilateralFilter(bgr, d=5, sigmaColor=16, sigmaSpace=16))
    gray_soft_clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8)).apply(gray_soft)
    face_luma = cv2.addWeighted(gray_soft, .65, gray_soft_clahe, .35, 0) if detail else gray
    edges_face = cv2.bitwise_and(cv2.Canny(face_luma, 42 if detail else 48, 110 if detail else 125), face_mask)

    collar_zone = np.zeros_like(fg)
    collar_zone[max(0, int(chin_px * 0.82)) : min(h, int(h * 0.92)), int(w * 0.30) : int(w * 0.70)] = fg[
        max(0, int(chin_px * 0.82)) : min(h, int(h * 0.92)), int(w * 0.30) : int(w * 0.70)
    ]
    edges_collar = cv2.bitwise_and(cv2.Canny(gray_soft_clahe, 36, 94), collar_zone)
    edges_body = cv2.subtract(cv2.bitwise_and(cv2.Canny(gray, 52, 138), fg), cv2.erode(hair_zone, np.ones((7, 7), np.uint8)))
    fg_outline = cv2.Canny(cv2.morphologyEx(fg, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)), 80, 160)
    fg_outline[:6, :] = 0
    fg_outline[:, :4] = 0
    fg_outline[:, -4:] = 0

    skeleton_polys = _trace_skeleton_paths(
        cv2.bitwise_or(edges_face, cv2.bitwise_or(edges_collar, cv2.bitwise_or(edges_body, fg_outline))),
        w, h, eps=0.75 if detail else 1.0, min_arc=8.5 if detail else 11.0,
    )

    def in_mask(poly, mask):
        hits = sum(1 for px, py in poly if mask[min(h - 1, max(0, int(py * h))), min(w - 1, max(0, int(px * w)))] > 0)
        return hits * 2 >= len(poly)

    face_polys = [p for p in skeleton_polys if in_mask(p, face_mask)]
    hair_polys = [p for p in skeleton_polys if not in_mask(p, face_mask) and in_mask(p, hair_zone) and _poly_len(p) >= 0.025]
    body_polys = [p for p in skeleton_polys if not in_mask(p, face_mask) and not in_mask(p, hair_zone) and _poly_len(p) >= 0.018]

    bg_blur = cv2.GaussianBlur(gray_soft, (41, 41), 0)
    local_drop = bg_blur.astype(np.int16) - gray_soft.astype(np.int16)
    accent_roi = face_mask.copy()
    if face_box is not None:
        fx, fy, fw, fh = face_box
        core = np.zeros_like(face_mask)
        core[max(0, int(fy + 0.14 * fh)) : min(h, int(fy + 1.02 * fh)), max(0, int(fx + 0.14 * fw)) : min(w, int(fx + 0.86 * fw))] = 255
        accent_roi = cv2.bitwise_and(face_mask, core)
    dark_features = ((((local_drop > 28) & (gray_soft < 68)) | ((local_drop > 18) & (gray_soft < 44))) & (accent_roi > 0)).astype(np.uint8) * 255
    dark_features = cv2.morphologyEx(cv2.subtract(dark_features, cv2.dilate(hair_zone, np.ones((3, 3), np.uint8))), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    cnts, _ = cv2.findContours(dark_features, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    wide_accent = np.zeros_like(dark_features)
    for c in cnts:
        if cv2.contourArea(c) >= 42:
            cv2.drawContours(wide_accent, [c], -1, 255, cv2.FILLED)
    feature_hatch = _hatch_mask(wide_accent, angle_deg=-3.0, spacing=5, min_run_px=5.0)
    hair_hatch = sorted(_hatch_mask(cv2.erode(((gray < 52) & (hair_zone > 0)).astype(np.uint8) * 255, np.ones((3, 3), np.uint8)), angle_deg=-35.0, spacing=9, min_run_px=9.0), key=_poly_len, reverse=True)

    primary_face = (feature_hatch + sorted(face_polys, key=_poly_len, reverse=True))[: max(180, int(max_black * 0.56))]
    rem = max(0, max_black - len(primary_face))
    hair_out = sorted(hair_polys, key=_poly_len, reverse=True)[:68 if detail else 36]
    body_keep = sorted(body_polys, key=_poly_len, reverse=True)[: max(70, rem - len(hair_out) - 65)]
    rem2 = max(0, rem - len(hair_out) - len(body_keep))
    black_polys = _order_nearest_neighbor(primary_face + hair_out + body_keep + hair_hatch[:rem2])

    hair_mid = ((((gray >= 48) & (gray < 115)) | ((gray > 105) & (hsv[:, :, 1] < 40))) & (hair_zone > 0)).astype(np.uint8) * 255
    blazer_mid = ((gray >= 35) & (gray < 95) & (fg > 0)).astype(np.uint8) * 255
    blazer_mid[: int(h * min(0.95, chin_v + 0.05)), :] = 0
    blazer_mid = cv2.morphologyEx(blazer_mid, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    gray_polys = _hatch_mask(hair_mid, angle_deg=32.0, spacing=8, min_run_px=8.0)
    gray_polys.extend(_hatch_mask(blazer_mid, angle_deg=42.0, spacing=11 if detail else 13, min_run_px=15.0))
    gray_polys = _order_nearest_neighbor(sorted(gray_polys, key=_poly_len, reverse=True)[:max_gray])
    return black_polys, gray_polys


def _marker_paths(
    smooth: np.ndarray,
    gray: np.ndarray,
    fg: np.ndarray,
    hair_top_v: float,
    hair_bot_v: float,
    chin_v: float,
    *,
    max_black: int,
    max_gray: int,
    detail: bool = False,
) -> tuple[list[list[list[float]]], list[list[list[float]]]]:
    cv2 = _cv2()
    h, w = gray.shape[:2]
    edges = cv2.bitwise_and(cv2.Canny(gray, 55, 145), fg)
    adaptive = cv2.bitwise_and(
        cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 7),
        fg,
    )
    deep_shadow = ((gray < 34) & (fg > 0)).astype(np.uint8) * 255
    line_mask = cv2.bitwise_or(edges, cv2.subtract(adaptive, cv2.erode(deep_shadow, np.ones((7, 7), np.uint8))))
    if detail:
        # A broad marker covers each ridge in one pass along its centreline.
        black_contours = _trace_skeleton_paths(_zhang_suen_thin(line_mask), w, h, eps=1.15, min_arc=14.0)
    else:
        contours, _ = cv2.findContours(line_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        black_contours = _contours_to_polys(contours, w, h, eps=1.35, min_arc=13.0)
    face_contours = [p for p in black_contours if min(pt[1] for pt in p) < chin_v]
    body_contours = sorted([p for p in black_contours if min(pt[1] for pt in p) >= chin_v], key=_poly_len, reverse=True)

    jacket_shadow = deep_shadow.copy()
    jacket_shadow[: int(h * (chin_v + 0.02)), :] = 0
    jacket_shadow = cv2.morphologyEx(jacket_shadow, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    jacket_hatch = sorted(_hatch_mask(jacket_shadow, angle_deg=-35.0, spacing=14, min_run_px=16.0), key=_poly_len, reverse=True)
    face_keep = sorted(face_contours, key=_poly_len, reverse=True)[: max(100, int(max_black * 0.55))]
    black_polys = _order_nearest_neighbor(face_keep + (body_contours + jacket_hatch)[: max(0, max_black - len(face_keep))])

    hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV)
    hair_region = np.zeros_like(fg)
    hair_region[int(h * hair_top_v) : int(h * hair_bot_v), :] = fg[int(h * hair_top_v) : int(h * hair_bot_v), :]
    silver_hair = cv2.erode((((gray > 105) & (hsv[:, :, 1] < 40) & (hair_region > 0)).astype(np.uint8) * 255), np.ones((5, 5), np.uint8))
    jacket_mid = ((gray >= 45) & (gray < 95) & (fg > 0)).astype(np.uint8) * 255
    jacket_mid[: int(h * min(0.95, chin_v + 0.08)), :] = 0
    gray_polys = _hatch_mask(silver_hair, angle_deg=30.0, spacing=9, min_run_px=10.0)
    gray_polys.extend(_hatch_mask(jacket_mid, angle_deg=45.0, spacing=13 if detail else 15, min_run_px=16.0))
    gray_polys = _order_nearest_neighbor(sorted(gray_polys, key=_poly_len, reverse=True)[:max_gray])
    return black_polys, gray_polys


def _order_strokes_tsp(polylines: list[list[list[float]]]) -> list[list[list[float]]]:
    """Order strokes to minimize pen-up travel via nearest-neighbor + 2-opt with reversals."""
    if len(polylines) <= 1:
        return [list(p) for p in polylines]

    pts_list = [np.asarray(p, dtype=np.float64) for p in polylines if len(p) >= 2]
    n = len(pts_list)
    if n <= 1:
        return [p.tolist() for p in pts_list]

    # Nearest-neighbor pass starting closest to HOME (0, 0)
    remaining = list(range(n))
    cur = np.array([0.0, 0.0], dtype=np.float64)
    order: list[tuple[int, bool]] = []
    while remaining:
        best_pos = 0
        best_d2 = float('inf')
        best_rev = False
        for pos, idx in enumerate(remaining):
            poly = pts_list[idx]
            d0 = float(np.sum((poly[0] - cur) ** 2))
            if d0 < best_d2:
                best_d2, best_pos, best_rev = d0, pos, False
            d1 = float(np.sum((poly[-1] - cur) ** 2))
            if d1 < best_d2:
                best_d2, best_pos, best_rev = d1, pos, True
        chosen = remaining.pop(best_pos)
        order.append((chosen, best_rev))
        cur = pts_list[chosen][0] if best_rev else pts_list[chosen][-1]

    # Endpoints table for fast O(1) distance queries in 2-opt
    ends = np.empty((n, 2, 2), dtype=np.float64)
    for i, poly in enumerate(pts_list):
        ends[i, 0] = poly[0]
        ends[i, 1] = poly[-1]

    def start_pt(entry: tuple[int, bool]) -> np.ndarray:
        idx, rev = entry
        return ends[idx, 1 if rev else 0]

    def end_pt(entry: tuple[int, bool]) -> np.ndarray:
        idx, rev = entry
        return ends[idx, 0 if rev else 1]

    home = np.array([0.0, 0.0], dtype=np.float64)
    # 2-opt pass allowing reversing any contiguous slice [i..j] (including single-stroke flip i==j)
    for _ in range(10):
        improved = False
        for i in range(n):
            prev_end = home if i == 0 else end_pt(order[i - 1])
            s_i = start_pt(order[i])
            d_before_i = float(math.hypot(*(s_i - prev_end)))
            for j in range(i, n):
                next_start = home if j == n - 1 else start_pt(order[j + 1])
                e_j = end_pt(order[j])
                old_cost = d_before_i + float(math.hypot(*(next_start - e_j)))
                # Reversing order[i..j] and flipping each stroke maps new start -> old e_j, new end -> old s_i
                new_cost = float(math.hypot(*(e_j - prev_end))) + float(math.hypot(*(next_start - s_i)))
                if new_cost + 1e-9 < old_cost:
                    order[i : j + 1] = [(idx, not rev) for idx, rev in reversed(order[i : j + 1])]
                    improved = True
                    # Recompute prev-edge cost for updated order[i]
                    s_i = start_pt(order[i])
                    d_before_i = float(math.hypot(*(s_i - prev_end)))
        if not improved:
            break

    result: list[list[list[float]]] = []
    for idx, rev in order:
        poly = pts_list[idx][::-1] if rev else pts_list[idx]
        result.append([[round(float(x), 5), round(float(y), 5)] for x, y in poly])
    return result


def estimate_minutes(items: list[dict], size_mm=(136, 108)) -> float:
    """Estimate drawing duration in minutes for stroke JSON items on a sheet of size_mm.

    Matches portrait.path:trajectory() sampling: every 2.5 mm along pen-down strokes
    and pen-up travel (from HOME=(0,0) and back), plus an 8 mm lift and 8 mm drop per
    stroke, at 0.135 s per sample.
    """
    if not items:
        return 0.0
    box = resolve_size(size_mm)
    margin = np.minimum(10.0, box * 0.10)
    paths = [np.asarray(s['points'], dtype=float) for s in items if len(s.get('points', [])) >= 2]
    if not paths:
        return 0.0
    all_xy = np.concatenate(paths)
    lo, hi = all_xy.min(axis=0), all_xy.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)
    scale = float(np.min((box - margin) / span))
    center_xy = (lo + hi) / 2.0
    box_half = box / 2.0

    lift_samples = max(1, int(math.ceil(8.0 / 2.5)))
    samples = 1  # Initial HOME pose
    cur = np.array([0.0, 0.0], dtype=float)
    for xy in paths:
        xy_mm = (xy - center_xy) * scale + box_half
        travel = float(math.hypot(xy_mm[0, 0] - cur[0], xy_mm[0, 1] - cur[1]))
        samples += max(1, int(math.ceil(travel / 2.5)))
        samples += lift_samples  # Drop 8 mm
        diffs = np.diff(xy_mm, axis=0)
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        for seg_len in seg_lens:
            samples += max(1, int(math.ceil(float(seg_len) / 2.5)))
        samples += lift_samples  # Lift 8 mm
        cur = xy_mm[-1]
    samples += max(1, int(math.ceil(float(math.hypot(cur[0], cur[1])) / 2.5)))
    return float(samples * 0.135 / 60.0)


def _join_detail_lines(black_polys, gray_polys, size_mm):
    """Bridge submillimetre gaps between adjacent, aligned contour fragments."""
    if len(black_polys) < 2:
        return black_polys
    box = resolve_size(size_mm)
    xy = np.concatenate([*black_polys, *gray_polys])
    span = np.maximum(np.ptp(xy, axis=0), 1e-6)
    mm_per_unit = float(np.min((box - np.minimum(10.0, box * .10)) / span))
    weighted = [(np.asarray(points) * mm_per_unit, 1.0) for points in black_polys]
    joined = _join_nearby_endpoints(weighted, max_gap=0.65, min_cos=0.80, collinear_gap=1.0)
    return [(points / mm_per_unit).round(5).tolist() for points, _ in joined]


def _zhang_suen_thin(binary: np.ndarray) -> np.ndarray:
    """Vectorized Zhang-Suen topological thinning to a 1-pixel 8-connected skeleton."""
    img = (binary > 0).astype(np.uint8)
    if img.shape[0] < 3 or img.shape[1] < 3:
        return img * 255
    # Pad border with zeros so edge pixels thin cleanly
    img[0, :] = 0
    img[-1, :] = 0
    img[:, 0] = 0
    img[:, -1] = 0

    for _ in range(48):
        changed = False
        for step in (0, 1):
            p2 = img[:-2, 1:-1]
            p3 = img[:-2, 2:]
            p4 = img[1:-1, 2:]
            p5 = img[2:, 2:]
            p6 = img[2:, 1:-1]
            p7 = img[2:, :-2]
            p8 = img[1:-1, :-2]
            p9 = img[:-2, :-2]
            center = img[1:-1, 1:-1] > 0

            b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            # 0 -> 1 transitions in clockwise order p2..p9..p2
            a = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            if step == 0:
                cond = center & (b >= 2) & (b <= 6) & (a == 1) & ((p2 * p4 * p6) == 0) & ((p4 * p6 * p8) == 0)
            else:
                cond = center & (b >= 2) & (b <= 6) & (a == 1) & ((p2 * p4 * p8) == 0) & ((p2 * p6 * p8) == 0)
            if np.any(cond):
                img[1:-1, 1:-1][cond] = 0
                changed = True
        if not changed:
            break
    return img * 255


def _prune_skeleton_spurs(skel: np.ndarray, max_spur_px: float) -> np.ndarray:
    """Remove short degree-1 branches ending at junctions from a 1-px skeleton."""
    m = (skel > 0).copy()
    h, w = m.shape
    ys, xs = np.where(m)
    if len(xs) == 0:
        return skel
    offsets = ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))
    for _ in range(4):
        ys, xs = np.where(m)
        pixels = set(zip(xs.tolist(), ys.tolist()))
        nbrs = {
            pt: [(pt[0] + dx, pt[1] + dy) for dx, dy in offsets if (pt[0] + dx, pt[1] + dy) in pixels]
            for pt in pixels
        }
        endpoints = [p for p, adj in nbrs.items() if len(adj) == 1]
        if not endpoints:
            break
        removed = False
        for ep in endpoints:
            if not m[ep[1], ep[0]]:
                continue
            branch = [ep]
            prev = None
            cur = ep
            length = 0.0
            hit_junction = False
            while True:
                cands = [nb for nb in nbrs[cur] if nb != prev]
                if not cands:
                    break
                if len(nbrs[cur]) >= 3 and cur != ep:
                    hit_junction = True
                    break
                nxt = cands[0]
                length += math.hypot(nxt[0] - cur[0], nxt[1] - cur[1])
                if length > max_spur_px:
                    break
                if len(nbrs[nxt]) >= 3:
                    hit_junction = True
                    break
                branch.append(nxt)
                prev, cur = cur, nxt
                if len(nbrs[cur]) == 1:
                    break
            if hit_junction and length <= max_spur_px:
                for bx, by in branch:
                    m[by, bx] = False
                removed = True
        if not removed:
            break
    return m.astype(np.uint8) * 255


def _chaikin_smooth(pts: np.ndarray, iterations: int = 2) -> np.ndarray:
    """Smooth a polyline with Chaikin corner cutting, keeping endpoints fixed for open paths."""
    if len(pts) < 3:
        return pts
    closed = float(np.hypot(*(pts[0] - pts[-1]))) < 1.5
    cur = pts.astype(np.float64)
    for _ in range(iterations):
        if len(cur) < 3:
            break
        if closed:
            base = cur[:-1] if float(np.hypot(*(cur[0] - cur[-1]))) < 1e-6 else cur
            m = len(base)
            if m < 3:
                break
            nxt_pts = []
            for i in range(m):
                a = base[i]
                b = base[(i + 1) % m]
                nxt_pts.append(0.75 * a + 0.25 * b)
                nxt_pts.append(0.25 * a + 0.75 * b)
            nxt_pts.append(nxt_pts[0])
            cur = np.asarray(nxt_pts, dtype=np.float64)
        else:
            nxt_pts = [cur[0]]
            for i in range(len(cur) - 1):
                a, b = cur[i], cur[i + 1]
                nxt_pts.append(0.75 * a + 0.25 * b)
                nxt_pts.append(0.25 * a + 0.75 * b)
            nxt_pts.append(cur[-1])
            cur = np.asarray(nxt_pts, dtype=np.float64)
    return cur


def _resample_smooth(pts: np.ndarray, step: float = 0.5, sigma: float = 1.2) -> np.ndarray:
    """Resample a mm polyline every `step` mm and Gaussian-smooth it, pinning open endpoints.

    Chaikin only rounds corners; skeleton traces keep pixel-sized stair steps that read as jagged
    pencil lines, so they are averaged over about 2*sigma mm of arc instead.
    """
    if len(pts) < 3:
        return pts
    seg = np.hypot(*np.diff(pts, axis=0).T)
    arc = np.r_[0.0, np.cumsum(seg)]
    if arc[-1] < 3 * step:
        return pts
    n = int(np.ceil(arc[-1] / step)) + 1
    s = np.linspace(0.0, arc[-1], n)
    res = np.c_[np.interp(s, arc, pts[:, 0]), np.interp(s, arc, pts[:, 1])]
    half = max(1, int(round(3 * sigma / step)))
    if len(res) <= half + 1:
        return res  # too short to reflect or wrap a full kernel; convolving would drop points
    kernel = np.exp(-0.5 * (np.arange(-half, half + 1) * step / sigma) ** 2)
    kernel /= kernel.sum()
    closed = float(np.hypot(*(pts[0] - pts[-1]))) < 1.5
    if closed:
        body = res[:-1]
        wrapped = np.r_[body[-half:], body, body[:half]]
        out = np.c_[np.convolve(wrapped[:, 0], kernel, 'valid'), np.convolve(wrapped[:, 1], kernel, 'valid')]
        return np.r_[out, out[:1]]
    # Reflect about each endpoint so the ends stay put instead of shrinking toward the middle.
    head = 2 * res[0] - res[half:0:-1]
    tail = 2 * res[-1] - res[-2:-half - 2:-1]
    padded = np.r_[head, res, tail]
    out = np.c_[np.convolve(padded[:, 0], kernel, 'valid'), np.convolve(padded[:, 1], kernel, 'valid')]
    out[0], out[-1] = res[0], res[-1]
    return out


def _rdp_simplify(pts: np.ndarray, epsilon: float) -> np.ndarray:
    """Simplify a float polyline with Ramer-Douglas-Peucker via OpenCV approxPolyDP."""
    if len(pts) <= 2:
        return pts
    cv2 = _cv2()
    arr = pts.astype(np.float32).reshape(-1, 1, 2)
    approx = cv2.approxPolyDP(arr, epsilon=float(epsilon), closed=False).reshape(-1, 2)
    if len(approx) < 2:
        return pts[[0, -1]]
    return approx.astype(np.float64)


def _poly_arc_mm(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    d = np.diff(pts, axis=0)
    return float(np.hypot(d[:, 0], d[:, 1]).sum())


def _end_tangent(pts: np.ndarray, at_end: bool, lookback_mm: float = 3.0) -> np.ndarray:
    """Outward unit tangent at the start (at_end=False) or end (at_end=True) of a polyline."""
    if len(pts) < 2:
        return np.array([1.0, 0.0])
    if not at_end:
        origin = pts[0]
        acc = 0.0
        target = pts[1]
        for i in range(1, len(pts)):
            acc += float(math.hypot(*(pts[i] - pts[i - 1])))
            target = pts[i]
            if acc >= lookback_mm:
                break
        vec = origin - target
    else:
        origin = pts[-1]
        acc = 0.0
        target = pts[-2]
        for i in range(len(pts) - 2, -1, -1):
            acc += float(math.hypot(*(pts[i + 1] - pts[i])))
            target = pts[i]
            if acc >= lookback_mm:
                break
        vec = origin - target
    nrm = float(math.hypot(vec[0], vec[1]))
    return vec / nrm if nrm > 1e-6 else np.array([1.0, 0.0])


def _join_nearby_endpoints(
    polys: list[tuple[np.ndarray, float]],
    max_gap: float,
    min_cos: float = 0.25,
    collinear_gap: float | None = None,
) -> list[tuple[np.ndarray, float]]:
    """Greedily join open endpoints closer than max_gap when directions are compatible."""
    items = [(p.copy(), w) for p, w in polys if len(p) >= 2]
    n = len(items)
    if n < 2:
        return items

    search_gap = max(max_gap, collinear_gap or max_gap)

    def ep_info(pts: np.ndarray):
        closed = float(math.hypot(*(pts[0] - pts[-1]))) < max_gap * 0.5 and len(pts) >= 5
        return (
            pts[0], pts[-1],
            _end_tangent(pts, False), _end_tangent(pts, True),
            closed,
        )

    info = [ep_info(p) for p, _ in items]
    alive = [True] * n
    ep_pts = np.zeros((2 * n, 2), dtype=np.float64)
    for i, inf in enumerate(info):
        ep_pts[2 * i] = inf[0]
        ep_pts[2 * i + 1] = inf[1]

    diff = ep_pts[:, None, :] - ep_pts[None, :, :]
    dmat = np.hypot(diff[:, :, 0], diff[:, :, 1])
    # Mask self-pairs and already-closed loops
    poly_id = np.arange(2 * n) // 2
    dmat[poly_id[:, None] == poly_id[None, :]] = np.inf
    for i, inf in enumerate(info):
        if inf[4]:
            dmat[2 * i : 2 * i + 2, :] = np.inf
            dmat[:, 2 * i : 2 * i + 2] = np.inf

    while True:
        # Find candidate pairs sorted by gap distance (only upper triangle)
        cand_r, cand_c = np.where(np.triu(dmat <= search_gap, k=1))
        if len(cand_r) == 0:
            break
        gaps = dmat[cand_r, cand_c]
        order_idx = np.argsort(gaps)
        chosen_merge = None
        for k in order_idx.tolist():
            r, c = int(cand_r[k]), int(cand_c[k])
            gap = float(gaps[k])
            i, ei = r // 2, bool(r % 2)
            j, ej = c // 2, bool(c % 2)
            if not alive[i] or not alive[j] or info[i][4] or info[j][4]:
                continue
            if gap > max_gap * 0.35:
                pt_i = ep_pts[r]
                pt_j = ep_pts[c]
                tan_i = info[i][3 if ei else 2]
                tan_j = info[j][3 if ej else 2]
                dir_ij = (pt_j - pt_i) / max(gap, 1e-6)
                req_cos = 0.78 if gap > max_gap else min_cos
                if float(np.dot(tan_i, dir_ij)) < req_cos or float(np.dot(tan_j, -dir_ij)) < req_cos:
                    dmat[r, c] = np.inf
                    dmat[c, r] = np.inf
                    continue
            chosen_merge = (i, ei, j, ej)
            break
        if chosen_merge is None:
            break
        i, end_i, j, end_j = chosen_merge
        pi, wi = items[i]
        pj, wj = items[j]
        a = pi if end_i else pi[::-1]
        b = pj[::-1] if end_j else pj
        merged = np.vstack([a, b[1:]]) if float(math.hypot(*(a[-1] - b[0]))) < 0.25 else np.vstack([a, b])
        items[i] = (merged, max(wi, wj))
        info[i] = ep_info(merged)
        alive[j] = False
        # Invalidate j in dmat and update i's two endpoints
        dmat[2 * j : 2 * j + 2, :] = np.inf
        dmat[:, 2 * j : 2 * j + 2] = np.inf
        if info[i][4]:
            dmat[2 * i : 2 * i + 2, :] = np.inf
            dmat[:, 2 * i : 2 * i + 2] = np.inf
        else:
            ep_pts[2 * i] = info[i][0]
            ep_pts[2 * i + 1] = info[i][1]
            for slot in (2 * i, 2 * i + 1):
                dists = np.hypot(ep_pts[:, 0] - ep_pts[slot, 0], ep_pts[:, 1] - ep_pts[slot, 1])
                dists[2 * i : 2 * i + 2] = np.inf
                for dead_k in range(n):
                    if not alive[dead_k] or info[dead_k][4]:
                        dists[2 * dead_k : 2 * dead_k + 2] = np.inf
                dmat[slot, :] = dists
                dmat[:, slot] = dists

    return [items[i] for i in range(n) if alive[i]]


def _sample_polyline_with_tangents(pts: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Uniformly sample points and unit tangents along a polyline."""
    if len(pts) < 2:
        return pts[:0], pts[:0]
    samples = []
    tangents = []
    for k in range(len(pts) - 1):
        p0, p1 = pts[k], pts[k + 1]
        vec = p1 - p0
        seg_len = float(math.hypot(vec[0], vec[1]))
        if seg_len < 1e-6:
            continue
        tan = vec / seg_len
        n_sub = max(1, int(math.ceil(seg_len / step)))
        for s in range(n_sub):
            t = (s + 0.5) / n_sub
            samples.append(p0 + t * vec)
            tangents.append(tan)
    if not samples:
        return np.empty((0, 2)), np.empty((0, 2))
    return np.asarray(samples, dtype=np.float64), np.asarray(tangents, dtype=np.float64)


def _dedup_parallel_strokes(
    polys: list[tuple[np.ndarray, float]],
    dup_dist: float,
    min_keep_len: float,
    *,
    eye_dup_dist: float | None = None,
) -> list[tuple[np.ndarray, float]]:
    """Remove duplicate or parallel double-edge strokes within dup_dist of stronger strokes."""
    ranked = sorted(polys, key=lambda pw: pw[1] * math.sqrt(max(_poly_arc_mm(pw[0]), 0.1)), reverse=True)
    cell_size = max(dup_dist, 0.5)
    grid: dict[tuple[int, int], list[tuple[np.ndarray, np.ndarray]]] = {}
    kept: list[tuple[np.ndarray, float]] = []
    sample_step = max(0.5, dup_dist * 0.45)

    for pts, weight in ranked:
        if _poly_arc_mm(pts) < min_keep_len:
            continue
        sp, st = _sample_polyline_with_tangents(pts, sample_step)
        if len(sp) == 0:
            continue
        local_dist = eye_dup_dist if (eye_dup_dist is not None and weight >= 2.5) else dup_dist
        d2_lim = local_dist * local_dist

        if grid:
            covered_cnt = 0
            for p_pt, p_tan in zip(sp, st):
                gx = int(math.floor(p_pt[0] / cell_size))
                gy = int(math.floor(p_pt[1] / cell_size))
                hit = False
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        bucket = grid.get((gx + dx, gy + dy))
                        if not bucket:
                            continue
                        for q_pt, q_tan in bucket:
                            ddx = p_pt[0] - q_pt[0]
                            ddy = p_pt[1] - q_pt[1]
                            if ddx * ddx + ddy * ddy <= d2_lim:
                                if abs(p_tan[0] * q_tan[0] + p_tan[1] * q_tan[1]) >= 0.72:
                                    hit = True
                                    break
                        if hit:
                            break
                    if hit:
                        break
                if hit:
                    covered_cnt += 1
            if covered_cnt > 0.60 * len(sp):
                continue

        kept.append((pts, weight))
        for p_pt, p_tan in zip(sp, st):
            key = (int(math.floor(p_pt[0] / cell_size)), int(math.floor(p_pt[1] / cell_size)))
            grid.setdefault(key, []).append((p_pt, p_tan))
    return kept


def _pro_foreground_and_regions(bgr: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int] | None, dict[str, np.ndarray]]:
    """Segment the main portrait subject cleanly (no background clutter) and locate facial ROIs."""
    cv2 = _cv2()
    h, w = bgr.shape[:2]
    lab = colour_features(bgr).astype(np.float32)
    gray = brightness(bgr)

    # Fit a smooth linear background plane to top and upper-side margins (ignores chest/jacket at bottom)
    upper_h = max(20, int(h * 0.60))
    yy_idx, xx_idx = np.mgrid[0:h, 0:w].astype(np.float32)
    top_m = np.zeros((h, w), dtype=bool)
    top_m[:10, :] = True
    top_m[:upper_h, :10] = True
    top_m[:upper_h, -10:] = True
    by, bx = np.where(top_m)
    A = np.column_stack([bx / max(w, 1), by / max(h, 1), np.ones(len(bx), dtype=np.float32)])
    bg_plane = np.empty_like(lab)
    residuals = []
    for ch in range(3):
        coef, _, _, _ = np.linalg.lstsq(A, lab[by, bx, ch], rcond=None)
        plane = coef[0] * (xx_idx / max(w, 1)) + coef[1] * (yy_idx / max(h, 1)) + coef[2]
        bg_plane[:, :, ch] = plane
        residuals.append(lab[by, bx, ch] - plane[by, bx])
    border_std = float(np.mean([np.std(r) for r in residuals]))

    if border_std <= 12.0:
        # Clean or smoothly lit background: distance from fitted background plane + gradient
        dist = np.linalg.norm(lab - bg_plane, axis=2)
        grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
        raw_fg = ((dist > 22.0) | (grad > 24.0)).astype(np.uint8) * 255
        grouped = cv2.morphologyEx(raw_fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
        grouped = cv2.morphologyEx(grouped, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        num, labels, stats, _ = cv2.connectedComponentsWithStats(grouped)
        fg = np.zeros_like(raw_fg)
        if num > 1:
            # Keep all substantial central subject components (handles portraits where head and torso have a white collar gap)
            keep_ids = [
                i for i in range(1, num)
                if stats[i, cv2.CC_STAT_AREA] >= w * h * 0.018
                and (stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH]) > w * 0.22
                and stats[i, cv2.CC_STAT_LEFT] < w * 0.78
                and not (stats[i, cv2.CC_STAT_LEFT] >= w - 12 and stats[i, cv2.CC_STAT_WIDTH] < w * 0.15)
                and not (stats[i, cv2.CC_STAT_LEFT] <= 2 and stats[i, cv2.CC_STAT_WIDTH] < w * 0.15)
            ]
            if not keep_ids:
                keep_ids = [1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))]
            for cid in keep_ids:
                fg[labels == cid] = 255
            ext, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(fg, ext, -1, 255, cv2.FILLED)
            near_subject = cv2.dilate(fg, np.ones((5, 5), np.uint8))
            fg = cv2.bitwise_or(fg, cv2.bitwise_and(raw_fg, near_subject))
            ext2, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(fg, ext2, -1, 255, cv2.FILLED)
    else:
        # Cluttered/gradient background: run fast GrabCut at half resolution with portrait prior
        sh, sw = max(64, h // 2), max(64, w // 2)
        small_bgr = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        gc_mask = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)
        mx, my = max(4, int(sw * 0.06)), max(4, int(sh * 0.04))
        gc_mask[:my, :] = cv2.GC_BGD
        gc_mask[: int(sh * 0.7), :mx] = cv2.GC_BGD
        gc_mask[: int(sh * 0.7), -mx:] = cv2.GC_BGD
        # Probable foreground portrait zone + tight center core
        cv2.ellipse(gc_mask, (sw // 2, int(sh * 0.56)), (int(sw * 0.34), int(sh * 0.46)), 0, 0, 360, int(cv2.GC_PR_FGD), -1)
        cv2.ellipse(gc_mask, (sw // 2, int(sh * 0.52)), (int(sw * 0.14), int(sh * 0.30)), 0, 0, 360, int(cv2.GC_FGD), -1)
        bg_model = np.zeros((1, 65), np.float64)
        fg_model = np.zeros((1, 65), np.float64)
        fg = _foreground_mask(bgr, keep_top_title=False)
        try:
            cv2.grabCut(small_bgr, gc_mask, None, bg_model, fg_model, 4, cv2.GC_INIT_WITH_MASK)
            gc_fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
            gc_fg = cv2.morphologyEx(gc_fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            gc_fg = cv2.morphologyEx(gc_fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            num, labels, stats, _ = cv2.connectedComponentsWithStats(gc_fg)
            if num > 1:
                best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                if stats[best, cv2.CC_STAT_AREA] > sw * sh * 0.08:
                    fg_small = np.where(labels == best, 255, 0).astype(np.uint8)
                    ext, _ = cv2.findContours(fg_small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(fg_small, ext, -1, 255, cv2.FILLED)
                    fg = cv2.resize(fg_small, (w, h), interpolation=cv2.INTER_NEAREST)
        except cv2.error:
            pass

    fg[0, :] = 0
    fg[-1, :] = 0
    fg[:, 0] = 0
    fg[:, -1] = 0

    face_box, face_skin = _detect_face_region(bgr, fg)
    if face_box is not None:
        # GrabCut can drop a face whose skin tone matches the background, leaving only hair and jacket.
        # A detected face is always subject, so fill it back in before the region masks are built.
        dx, dy, dw, dh = face_box
        cv2.ellipse(fg, (int(dx + dw / 2), int(dy + dh / 2)), (int(dw * 0.52), int(dh * 0.56)), 0, 0, 360, 255, -1)
    fg_rows = np.where(fg.any(axis=1))[0]
    top_fg_y = int(fg_rows[0]) if len(fg_rows) else 0
    bot_fg_y = int(fg_rows[-1]) if len(fg_rows) else h - 1

    if face_box is None:
        fg_cols = np.where(fg.any(axis=0))[0]
        cx = int(0.5 * (fg_cols[0] + fg_cols[-1])) if len(fg_cols) else w // 2
        fw = max(40, int((fg_cols[-1] - fg_cols[0]) * 0.42)) if len(fg_cols) else w // 3
        fh = max(50, int((bot_fg_y - top_fg_y) * 0.42))
        face_box = (max(0, cx - fw // 2), min(h - fh - 1, top_fg_y + int(fh * 0.2)), fw, fh)

    fx, fy, fw, fh = face_box
    chin_y = min(h - 1, fy + fh)

    face_roi = np.zeros_like(fg)
    if face_skin is not None and np.any(face_skin > 0):
        face_roi = cv2.bitwise_and(cv2.dilate(face_skin, np.ones((15, 15), np.uint8)), fg)
    else:
        cv2.ellipse(face_roi, (fx + fw // 2, fy + fh // 2), (max(12, fw // 2), max(12, fh // 2)), 0, 0, 360, 255, -1)
        face_roi = cv2.bitwise_and(face_roi, fg)

    eye_glasses_roi = np.zeros_like(fg)
    ey0, ey1 = max(0, int(fy + 0.16 * fh)), min(h, int(fy + 0.58 * fh))
    ex0, ex1 = max(0, int(fx - 0.06 * fw)), min(w, int(fx + 1.06 * fw))
    eye_glasses_roi[ey0:ey1, ex0:ex1] = fg[ey0:ey1, ex0:ex1]

    mouth_roi = np.zeros_like(fg)
    my0, my1 = max(0, int(fy + 0.64 * fh)), min(h, int(fy + 0.96 * fh))
    mx0, mx1 = max(0, int(fx + 0.14 * fw)), min(w, int(fx + 0.86 * fw))
    mouth_roi[my0:my1, mx0:mx1] = fg[my0:my1, mx0:mx1]

    hair_roi = np.zeros_like(fg)
    hair_roi[top_fg_y : min(h, int(chin_y * 0.92)), :] = fg[top_fg_y : min(h, int(chin_y * 0.92)), :]
    hair_roi = cv2.subtract(hair_roi, cv2.erode(face_roi, np.ones((9, 9), np.uint8)))
    inner_eyes = np.zeros_like(fg)
    inner_eyes[ey0:ey1, max(0, int(fx + 0.06 * fw)) : min(w, int(fx + 0.94 * fw))] = eye_glasses_roi[
        ey0:ey1, max(0, int(fx + 0.06 * fw)) : min(w, int(fx + 0.94 * fw))
    ]
    hair_roi = cv2.subtract(hair_roi, inner_eyes)

    body_roi = cv2.subtract(fg, cv2.bitwise_or(face_roi, hair_roi))
    regions = {
        'face': face_roi,
        'eye_glasses': eye_glasses_roi,
        'mouth': mouth_roi,
        'hair': hair_roi,
        'body': body_roi,
    }
    return fg, face_box, regions


def _trace_raw_skeleton_chains(
    edge_mask: np.ndarray,
    min_arc_px: float = 5.0,
    short_merge_px: float = 0.0,
    length_bias: float = 0.04,
) -> list[np.ndarray]:
    """Trace a 1-px skeleton into continuous chains, pairing collinear branches at junctions."""
    thinned = edge_mask > 0
    ys, xs = np.where(thinned)
    if len(xs) == 0:
        return []
    pixels = set(zip(xs.tolist(), ys.tolist()))
    offsets = ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))
    nbrs = {
        pt: [(pt[0] + dx, pt[1] + dy) for dx, dy in offsets if (pt[0] + dx, pt[1] + dy) in pixels]
        for pt in pixels
    }

    # Decompose skeleton into elementary segments between non-degree-2 nodes (endpoints/junctions)
    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()

    def mark_edge(a, b):
        visited_edges.add((a, b) if a < b else (b, a))

    def has_edge(a, b):
        return ((a, b) if a < b else (b, a)) in visited_edges

    segments: list[list[tuple[int, int]]] = []
    nodes = [p for p, adj in nbrs.items() if len(adj) != 2]
    for start in nodes:
        for nb in nbrs[start]:
            if has_edge(start, nb):
                continue
            seg = [start, nb]
            mark_edge(start, nb)
            prev, cur = start, nb
            while len(nbrs[cur]) == 2:
                nxt_list = [n for n in nbrs[cur] if n != prev and not has_edge(cur, n)]
                if not nxt_list:
                    break
                nxt = nxt_list[0]
                mark_edge(cur, nxt)
                seg.append(nxt)
                prev, cur = cur, nxt
            segments.append(seg)

    # Remaining isolated closed loops (all degree-2 pixels)
    for pt in pixels:
        for nb in nbrs[pt]:
            if not has_edge(pt, nb):
                seg = [pt, nb]
                mark_edge(pt, nb)
                prev, cur = pt, nb
                while True:
                    nxt_list = [n for n in nbrs[cur] if n != prev and not has_edge(cur, n)]
                    if not nxt_list:
                        break
                    nxt = nxt_list[0]
                    mark_edge(cur, nxt)
                    seg.append(nxt)
                    prev, cur = cur, nxt
                    if cur == pt:
                        break
                segments.append(seg)

    if not segments:
        return []

    # At every junction node, greedily pair the most collinear incoming/outgoing segments
    def seg_out_dir(seg: list[tuple[int, int]], at_end: bool) -> tuple[float, float]:
        k = min(len(seg) - 1, 5)
        if at_end:
            dx = seg[-1][0] - seg[-1 - k][0]
            dy = seg[-1][1] - seg[-1 - k][1]
        else:
            dx = seg[0][0] - seg[k][0]
            dy = seg[0][1] - seg[k][1]
        nrm = math.hypot(dx, dy) or 1.0
        return dx / nrm, dy / nrm

    junctions = [p for p, adj in nbrs.items() if len(adj) >= 3]
    alive = [True] * len(segments)
    # Track which junction pixels touch which alive segment IDs
    junc_map: dict[tuple[int, int], set[int]] = {}
    for sid, seg in enumerate(segments):
        if seg[0] == seg[-1]:
            continue
        if len(nbrs[seg[0]]) >= 3:
            junc_map.setdefault(seg[0], set()).add(sid)
        if len(nbrs[seg[-1]]) >= 3:
            junc_map.setdefault(seg[-1], set()).add(sid)

    for pass_idx, min_colin in enumerate((0.25, -0.65)):
        if pass_idx == 1 and short_merge_px <= 0.0:
            break
        for node in junctions:
            while True:
                active: list[tuple[int, bool]] = []
                for sid in list(junc_map.get(node, ())):
                    if not alive[sid]:
                        continue
                    seg = segments[sid]
                    if seg[0] == seg[-1]:
                        continue
                    if seg[0] == node:
                        active.append((sid, False))
                    if seg[-1] == node:
                        active.append((sid, True))
                if len(active) < 2:
                    break
                best_score = -2.0
                best_pair = None
                for a_i in range(len(active)):
                    sid_a, end_a = active[a_i]
                    da = seg_out_dir(segments[sid_a], end_a)
                    for b_i in range(a_i + 1, len(active)):
                        sid_b, end_b = active[b_i]
                        if sid_a == sid_b:
                            continue
                        if pass_idx == 1 and min(len(segments[sid_a]), len(segments[sid_b])) > short_merge_px:
                            continue
                        db = seg_out_dir(segments[sid_b], end_b)
                        colin = -(da[0] * db[0] + da[1] * db[1])
                        if colin < min_colin:
                            continue
                        score = colin + length_bias * min(len(segments[sid_a]), len(segments[sid_b]))
                        if score > best_score:
                            best_score = score
                            best_pair = (a_i, b_i)
                if best_pair is None:
                    break
                a_i, b_i = best_pair
                sid_a, end_a = active[a_i]
                sid_b, end_b = active[b_i]
                sa = segments[sid_a] if end_a else list(reversed(segments[sid_a]))
                sb = list(reversed(segments[sid_b])) if end_b else segments[sid_b]
                merged = sa + sb[1:]
                segments[sid_a] = merged
                alive[sid_b] = False
                junc_map[node].discard(sid_a)
                junc_map[node].discard(sid_b)
                for far_pt in (merged[0], merged[-1]):
                    if far_pt in junc_map and far_pt != node:
                        junc_map[far_pt].discard(sid_b)
                        junc_map[far_pt].add(sid_a)

    chains: list[np.ndarray] = []
    for sid, seg in enumerate(segments):
        if not alive[sid] or len(seg) < 2:
            continue
        arr = np.asarray(seg, dtype=np.float64)
        if _poly_arc_mm(arr) >= min_arc_px:
            chains.append(arr)
    return chains


def _pro_fdog_response(
    gray_f: np.ndarray,
    *,
    sigma_c: float,
    flow_steps: int = 4,
    step_px: float = 1.4,
) -> np.ndarray:
    """Flow-based Difference of Gaussians response along smoothed Edge Tangent Flow (zero on flat regions)."""
    cv2 = _cv2()
    h, w = gray_f.shape
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (15, 15), 0)
    jxy = cv2.GaussianBlur(gx * gy, (15, 15), 0)
    jyy = cv2.GaussianBlur(gy * gy, (15, 15), 0)
    phi = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
    tx = (-np.sin(phi)).astype(np.float32)
    ty = np.cos(phi).astype(np.float32)

    g1 = cv2.GaussianBlur(gray_f, (0, 0), sigmaX=sigma_c)
    g2 = cv2.GaussianBlur(gray_f, (0, 0), sigmaX=sigma_c * 1.75)
    dog = g2 - g1  # Zero on flat regions, positive along dark lines and dark edge boundaries

    # Flow-guided smoothing along tangent field (tx, ty) via vectorized remap
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    acc = dog.copy()
    w_sum = np.ones_like(dog)
    for sign in (1.0, -1.0):
        cx, cy = xx.copy(), yy.copy()
        prev_vx = tx * sign
        prev_vy = ty * sign
        for s in range(1, flow_steps + 1):
            vx = cv2.remap(tx, cx, cy, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
            vy = cv2.remap(ty, cx, cy, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
            flip = (vx * prev_vx + vy * prev_vy) < 0.0
            vx = np.where(flip, -vx, vx)
            vy = np.where(flip, -vy, vy)
            prev_vx, prev_vy = vx, vy
            cx = np.clip(cx + step_px * vx, 0.0, w - 1.0)
            cy = np.clip(cy + step_px * vy, 0.0, h - 1.0)
            wt = math.exp(-0.5 * (s / max(flow_steps * 0.65, 1.0)) ** 2)
            acc += wt * cv2.remap(dog, cx, cy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            w_sum += wt
    return acc / w_sum


def lineart_available() -> bool:
    """True when the line-art model is fetched and loads in this OpenCV."""
    from .models import net
    return net('lineart') is not None


def lineart_darkness(bgr: np.ndarray) -> np.ndarray | None:
    """Line-drawing darkness (0 paper .. 1 ink) from the Informative Drawings model, or None without it.

    The model redraws a photo the way an artist would: outlines and creases, no shading or texture,
    so the strokes come out clean where edge detectors trace every shadow and hair.
    """
    from .models import forward

    cv2 = _cv2()
    h, w = bgr.shape[:2]
    k = 768.0 / max(h, w)
    sh, sw = (max(8, int(round(h * k / 8)) * 8), max(8, int(round(w * k / 8)) * 8))
    rgb = cv2.cvtColor(cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    result = forward('lineart', rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0)
    if result is None:
        return None
    out = result[0, 0]
    dark = 1.0 - np.clip(cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
    return dark.astype(np.float32)


def _pro_portrait_paths(
    bgr: np.ndarray,
    *,
    max_black: int,
    max_gray: int,
    size_mm=None,
    line_threshold: float = 0.22,
    detail: bool = False,
    face=None,
) -> tuple[list[list[list[float]]], list[list[list[float]]]]:
    """Generate clean, arm-ready black contour strokes and sparse gray tonal hatching.

    With the line-art model fetched, its drawing replaces the edge detectors as the line source;
    a lower line_threshold keeps fainter lines (more detail).
    """
    cv2 = _cv2()
    h, w = bgr.shape[:2]
    norm = float(max(w, h))
    fg, face_box, regions = _pro_foreground_and_regions(bgr)
    from .cartoon import detect_face, subject_mask
    if face is None:
        face = detect_face(bgr)
    if face is not None:
        # The landmark-seeded silhouette rejects busy backgrounds the colour-based mask let in.
        person = subject_mask(bgr, face).astype(np.uint8) * 255
        fg = person
        if detail:
            from .ehsv import _face_regions
            regions = _face_regions(person, face)
            face_box, _ = _landmark_face_region(person, face)
        else:
            regions = {k: cv2.bitwise_and(v, person) for k, v in regions.items()}
    dark = lineart_darkness(bgr)

    fg_ys, fg_xs = np.where(fg > 0)
    if len(fg_xs) == 0:
        return [], []
    span_x = max(1, int(fg_xs.max() - fg_xs.min()))
    span_y = max(1, int(fg_ys.max() - fg_ys.min()))

    box = resolve_size(size_mm)
    margin = np.minimum(10.0, box * 0.10)
    drawable = box - margin
    mm_per_px = float(min(drawable[0] / span_x, drawable[1] / span_y))
    px_per_mm = 1.0 / max(mm_per_px, 1e-6)

    # Edge-preserving denoising before ridge & tone analysis
    smooth = cv2.bilateralFilter(bgr, d=7, sigmaColor=24, sigmaSpace=24)
    gray = brightness(smooth)
    gray_f = gray.astype(np.float32)

    # Local CLAHE in face & eye regions to preserve subtle features in shadowed photos
    gray_clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(gray).astype(np.float32)
    fdog_fine = _pro_fdog_response(gray_clahe, sigma_c=0.84, flow_steps=2, step_px=1.1)
    fdog_med = _pro_fdog_response(gray_f, sigma_c=max(1.0, 0.20 * px_per_mm), flow_steps=7, step_px=1.45)
    fdog_body = _pro_fdog_response(gray_f, sigma_c=max(1.2, 0.24 * px_per_mm), flow_steps=7, step_px=1.5)

    # Zone-weighted line binary mask (single ridge per stroke/edge, zero on flat regions)
    eye_mouth = cv2.bitwise_or(regions['eye_glasses'], regions['mouth'])
    face_hair = cv2.bitwise_or(regions['face'], regions['hair'])

    lines_eye_mouth = (fdog_fine > 2.15) & (eye_mouth > 0)
    # Coalesce individual eyebrow hairs into clean continuous brow arches
    if face_box is not None:
        fx, fy, fw, fh = face_box
        brow_band = np.zeros_like(fg)
        by0, by1 = max(0, int(fy + 0.24 * fh)), min(h, int(fy + 0.37 * fh))
        bx0, bx1 = max(0, int(fx + 0.12 * fw)), min(w, int(fx + 0.88 * fw))
        brow_band[by0:by1, bx0:bx1] = regions['eye_glasses'][by0:by1, bx0:bx1]
        brow_lines = ((fdog_fine > 1.75) & (brow_band > 0)).astype(np.uint8) * 255
        brow_lines = cv2.morphologyEx(brow_lines, cv2.MORPH_CLOSE, np.ones((3, 11), np.uint8))
        lines_eye_mouth = lines_eye_mouth | (brow_lines > 0)

    lines_face_hair = (fdog_med > 1.35) & (face_hair > 0) & (eye_mouth == 0)
    lines_body = (fdog_body > 1.55) & (regions['body'] > 0)

    # Catch light-vs-dark step boundaries (e.g. bright cheek vs darker bg/hair) where FDoG is negative inside
    lab_img = colour_features(smooth)
    chrom_edge = cv2.bitwise_or(
        cv2.Canny(lab_img[:, :, 1], 10, 28),
        cv2.Canny(lab_img[:, :, 2], 10, 28),
    )
    luma_step = cv2.Canny(gray, 38, 100)
    step_edges = (cv2.bitwise_or(chrom_edge, luma_step) > 0) & (fg > 0)

    # Subject outer silhouette boundary ONLY where no FDoG line is already nearby (prevents double-line bubbles)
    bot_fg_y = int(fg_ys.max())
    fg_boundary = cv2.morphologyEx(fg, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    fg_boundary[max(0, bot_fg_y - 16) :, :] = False
    fg_boundary[:6, :] = False
    fg_boundary[:, :6] = False
    fg_boundary[:, -6:] = False
    fdog_union = lines_eye_mouth | lines_face_hair | lines_body
    has_edge_near = cv2.dilate(fdog_union.astype(np.uint8) * 255, np.ones((9, 9), np.uint8)) > 0
    fg_boundary = (fg_boundary | step_edges) & (~has_edge_near)

    # Close only face/hair gaps (not body zipper teeth) before merging with eye/mouth and body lines
    face_hair_u8 = ((lines_face_hair | (fg_boundary & (face_hair > 0))) & (eye_mouth == 0)).astype(np.uint8) * 255
    face_hair_u8 = cv2.morphologyEx(face_hair_u8, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    body_u8 = ((lines_body | (fg_boundary & (regions['body'] > 0))) & (eye_mouth == 0)).astype(np.uint8) * 255
    combined = cv2.bitwise_or(cv2.bitwise_or(face_hair_u8, body_u8), (lines_eye_mouth.astype(np.uint8) * 255))
    combined = cv2.bitwise_and(combined, cv2.dilate(fg, np.ones((3, 3), np.uint8)))
    if dark is not None:
        model_lines = (dark > line_threshold).astype(np.uint8) * 255
        # Specks smaller than ~1.5 mm^2 are paper texture or noise, not lines.
        n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(model_lines)
        small = np.flatnonzero(st[:, cv2.CC_STAT_AREA] < max(6.0, (1.0 if detail else 1.5) * px_per_mm ** 2))
        model_lines[np.isin(lbl, small[small > 0])] = 0
        combined = cv2.bitwise_and(model_lines, cv2.dilate(fg, np.ones((5, 5), np.uint8)))

    skel = _zhang_suen_thin(combined)
    skel = _prune_skeleton_spurs(skel, max_spur_px=max(2.5, 0.75 * px_per_mm))

    raw_chains = _trace_raw_skeleton_chains(
        skel,
        min_arc_px=max(3.5, 0.80 * px_per_mm),
        short_merge_px=max(14.0, 4.3 * px_per_mm),
    )

    def px_to_mm(pts: np.ndarray) -> np.ndarray:
        return pts * mm_per_px

    def mm_to_norm(pts: np.ndarray) -> list[list[float]]:
        arr = pts / (norm * mm_per_px)
        return [[round(float(np.clip(x, 0.0, 1.0)), 5), round(float(np.clip(y, 0.0, 1.0)), 5)] for x, y in arr]

    def priority_of(pts_mm: np.ndarray) -> float:
        pts_px = np.round(pts_mm * px_per_mm).astype(int)
        hits_eye = sum(
            1 for px, py in pts_px
            if eye_mouth[min(h - 1, max(0, py)), min(w - 1, max(0, px))] > 0
        )
        hits_face = sum(
            1 for px, py in pts_px
            if face_hair[min(h - 1, max(0, py)), min(w - 1, max(0, px))] > 0
        )
        if hits_eye * 3 >= len(pts_px):
            return 3.0
        if hits_face * 2 >= len(pts_px):
            return 1.8
        return 1.0

    # Smooth raw pixel staircases first with Chaikin, then join endpoints <= 1.55 mm (3.2 mm if collinear)
    weighted_mm = []
    for ch in raw_chains:
        pm = _chaikin_smooth(px_to_mm(ch), iterations=2)
        if _poly_arc_mm(pm) >= 0.80:
            weighted_mm.append((pm, priority_of(pm)))

    joined = _join_nearby_endpoints(weighted_mm, max_gap=1.65, min_cos=0.25, collinear_gap=3.5)
    deduped = _dedup_parallel_strokes(joined, dup_dist=0.65, min_keep_len=4.03, eye_dup_dist=0.42)

    cleaned_black: list[tuple[np.ndarray, float]] = []
    for pts_mm, wt in deduped:
        sm = _resample_smooth(pts_mm, step=0.5, sigma=1.2)
        simp = _rdp_simplify(sm, epsilon=0.09 if detail else 0.12)
        if len(simp) >= 2 and _poly_arc_mm(simp) >= 4.03:
            cleaned_black.append((simp, wt))

    # Keep highest-priority & longest strokes within max_black
    cleaned_black.sort(key=lambda pw: pw[1] * math.sqrt(_poly_arc_mm(pw[0])), reverse=True)
    kept_black_mm = [pts for pts, _ in cleaned_black[:max_black]]
    black_polys = _order_strokes_tsp([mm_to_norm(pts) for pts in kept_black_mm])

    # --- Gray hatching: sparse, >= 2.5 mm spacing, only in clearly dark regions ---
    lab_l = colour_features(smooth)[:, :, 0]
    med_k = max(9, int(round(2.4 * px_per_mm)) | 1)
    broad_l = cv2.medianBlur(lab_l, med_k)
    soft_k = max(7, int(round(1.6 * px_per_mm)) | 1)
    soft_l = cv2.GaussianBlur(cv2.medianBlur(lab_l, soft_k), (5, 5), 0)

    erode_k = max(3, int(round(0.55 * px_per_mm)) | 1)
    erode_kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_k, erode_k))

    def keep_broad_regions(mask: np.ndarray, min_area_mm2: float = 18.0) -> np.ndarray:
        min_area_px = min_area_mm2 * (px_per_mm ** 2)
        n_cc, lbls, st, _ = cv2.connectedComponentsWithStats(mask)
        out_m = np.zeros_like(mask)
        for cid in range(1, n_cc):
            if st[cid, cv2.CC_STAT_AREA] >= min_area_px:
                out_m[lbls == cid] = 255
        return out_m

    eye_guard = cv2.dilate(eye_mouth, np.ones((9, 9), np.uint8))

    # Clearly dark regions (dark hair, dark jacket/collar, deep shadows)
    dark_region = ((broad_l < 128) & (fg > 0)).astype(np.uint8) * 255
    dark_region = cv2.subtract(dark_region, eye_guard)
    dark_region = keep_broad_regions(cv2.erode(dark_region, erode_kern), min_area_mm2=14.0)

    # Only jet-black regions get sparse cross-hatching (strictly inside dark_region)
    darkest_region = ((broad_l < 36) & (dark_region > 0)).astype(np.uint8) * 255
    darkest_k = max(3, int(round(0.8 * px_per_mm)) | 1)
    darkest_region = keep_broad_regions(
        cv2.erode(darkest_region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (darkest_k, darkest_k))),
        min_area_mm2=16.0,
    )

    # Broad shaded tone pockets in hair, cheek/jaw/neck & shaded jacket pockets (relative to skin highlight)
    face_vals = broad_l[regions['face'] > 0]
    skin_hi = float(np.percentile(face_vals, 85)) if len(face_vals) > 50 else 220.0

    hair_erode_kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    hair_shadow = ((soft_l < min(244.0, skin_hi - 8.0)) & (regions['hair'] > 0) & (dark_region == 0)).astype(np.uint8) * 255
    hair_shadow = cv2.morphologyEx(hair_shadow, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    hair_shadow = keep_broad_regions(hair_shadow, min_area_mm2=8.0)

    neck_zone = regions['face'].copy()
    if face_box is not None:
        fx, fy, fw, fh = face_box
        chin_y = min(h, fy + fh)
        neck_zone[max(0, int(chin_y - 0.28 * fh)) : min(h, int(chin_y + 0.45 * fh)), max(0, int(fx)) : min(w, int(fx + fw))] = 255
    neck_shadow = ((soft_l < min(238.0, skin_hi - 14.0)) & (neck_zone > 0) & (fg > 0) & (dark_region == 0)).astype(np.uint8) * 255
    neck_shadow = cv2.subtract(neck_shadow, eye_guard)
    neck_shadow = cv2.morphologyEx(neck_shadow, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    neck_shadow = keep_broad_regions(cv2.erode(neck_shadow, hair_erode_kern), min_area_mm2=10.0)

    body_shadow = ((soft_l < min(230.0, skin_hi - 22.0)) & (regions['body'] > 0) & (dark_region == 0)).astype(np.uint8) * 255
    body_shadow = cv2.morphologyEx(body_shadow, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    body_shadow = keep_broad_regions(cv2.erode(body_shadow, erode_kern), min_area_mm2=16.0)

    hatch_spacing_px = max(8, int(math.ceil((2.10 if detail else 2.55) * px_per_mm)))
    sparse_spacing_px = max(9, int(math.ceil(2.60 * px_per_mm)))
    cross_spacing_px = max(9, int(math.ceil(2.70 * px_per_mm)))
    min_hatch_px = max(12.0, 4.10 * px_per_mm)

    def hatch_norm(mask: np.ndarray, angle_deg: float, spacing: int) -> list[list[list[float]]]:
        raw_h = _hatch_mask(mask, angle_deg=angle_deg, spacing=spacing, min_run_px=min_hatch_px)
        out_h: list[list[list[float]]] = []
        for seg in raw_h:
            p0 = [round(float(seg[0][0] * w / norm), 5), round(float(seg[0][1] * h / norm), 5)]
            p1 = [round(float(seg[1][0] * w / norm), 5), round(float(seg[1][1] * h / norm), 5)]
            if _poly_arc_mm(np.asarray([p0, p1], dtype=np.float64) * (norm * mm_per_px)) >= 4.15:
                out_h.append([p0, p1])
        return out_h

    gray_cands: list[list[list[float]]] = []
    gray_cands.extend(hatch_norm(cv2.bitwise_and(dark_region, regions['hair']), angle_deg=26.0, spacing=hatch_spacing_px))
    gray_cands.extend(hatch_norm(hair_shadow, angle_deg=26.0, spacing=sparse_spacing_px))
    gray_cands.extend(hatch_norm(cv2.bitwise_and(dark_region, regions['face']), angle_deg=-42.0, spacing=hatch_spacing_px))
    gray_cands.extend(hatch_norm(neck_shadow, angle_deg=-42.0, spacing=sparse_spacing_px))
    gray_cands.extend(hatch_norm(cv2.bitwise_and(dark_region, regions['body']), angle_deg=-38.0, spacing=hatch_spacing_px))
    gray_cands.extend(hatch_norm(body_shadow, angle_deg=-38.0, spacing=sparse_spacing_px))
    # Cross-hatching ONLY in the darkest regions
    gray_cands.extend(hatch_norm(darkest_region, angle_deg=52.0, spacing=cross_spacing_px))

    gray_cands.sort(key=_poly_len, reverse=True)
    gray_polys = _order_strokes_tsp(gray_cands[:max_gray])
    return black_polys, gray_polys


def render_strokes_preview(strokes_path: str | Path, out_png: str | Path, *, nib_width: int = 2, size_mm=None) -> Path:
    """Render a strokes JSON file directly onto the virtual paper preview."""
    box = resolve_size(size_mm)
    plan = strokes(str(strokes_path), size_mm=box)  # [] for a picture with nothing to draw: blank sheet
    scale, pad = 7, 18
    im = Image.new('RGB', tuple((box * scale + 2 * pad).astype(int)), '#faf9f5')
    draw = ImageDraw.Draw(im)
    for color, _, xy in plan:
        pts = [tuple((p * box * scale + pad).round().astype(int)) for p in xy]
        if len(pts) >= 2:
            draw.line(pts, INK.get(color, '#242423'), width=nib_width)
    dest = Path(out_png)
    dest.parent.mkdir(parents=True, exist_ok=True)
    im.save(dest)
    return dest


def convert_portrait(
    image_path: str | Path,
    out_path: str | Path,
    *,
    style: str = 'sketch',
    max_black: int | None = None,
    max_gray: int | None = None,
    keep_top_title: bool = True,
    preview_path: str | Path | None = None,
    size_mm=None,
    pixel_grid: int | None = None,
    pixel_mode: str | None = None,
    pixel_minutes: float | None = None,
    quality: str = 'high',
) -> dict[str, int | float]:
    """Convert an input photo into stroke JSON for the SO-Paints planner."""
    if style not in STYLES:
        raise ValueError(f'unknown style {style!r}; expected one of {STYLES}')
    if quality not in QUALITIES:
        raise ValueError(f'unknown quality {quality!r}; expected one of {QUALITIES}')
    if quality == 'claude':
        # Claude draws the strokes itself from the photo (portrait/claude_art.py); the style is not used.
        from .claude_art import claude_portrait_items
        items = claude_portrait_items(image_path, size_mm=size_mm)
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(items, indent=1) + '\n')
        if preview_path is not None:
            render_strokes_preview(out, preview_path, nib_width=2, size_mm=size_mm)
        counts = {c: sum(1 for i in items if i['color'] == c) for c in ('black', 'gray', 'green', 'orange')}
        est = round(estimate_minutes(items, size_mm=(136, 108) if size_mm is None else size_mm), 2)
        return {**{c: n for c, n in counts.items() if n or c == 'black'}, 'total': len(items),
                'estimated_minutes': est, 'artist': 'claude'}
    detail = quality == 'high' and style != 'vectorpd'
    if style == 'pixel':
        from .pixel import DEFAULT_MINUTES, WHOLE_GRID, validate_pixel_grid
        if pixel_grid is None:
            pixel_grid = (64 if detail else WHOLE_GRID) if pixel_mode == 'whole' else (40 if detail else None)
        pixel_grid = validate_pixel_grid(pixel_grid)
        if pixel_minutes is None:
            pixel_minutes = 45.0 if detail else DEFAULT_MINUTES
    elif any(value is not None for value in (pixel_grid, pixel_mode, pixel_minutes)):
        raise ValueError('--pixel-grid requires --style pixel; --pixel-mode and --pixel-minutes also apply only to pixel')
    if style in ('gemini', 'remote'):
        # Cloud or remote-GPU ink server redraws the photo as an ink illustration (saved next to the
        # strokes so it can be checked), then the illustration is traced like any pen drawing.
        from .gemini import DETAIL_PROMPT
        if style == 'gemini':
            from .gemini import stylize
        else:
            from .remote import stylize
        out_file = Path(out_path)
        out_ink = out_file.with_name(f'{out_file.stem}_{style}.png')
        image_path = stylize(image_path, out_ink, prompt=DETAIL_PROMPT) if detail else stylize(image_path, out_ink)
        style = 'trace'
    cv2 = _cv2()
    if style == 'pixel' or detail:
        bgr = load_picture(image_path)
    else:
        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f'Could not read image: {image_path}')

    defaults = {'sketch': (420, 360), 'fine': (380, 120), 'marker': (240, 75), 'pro': (260, 140), 'cartoon': (260, 0), 'jensen': (260, 80), 'vectorpd': (160, 0), 'ehsv': (240, 0), 'trace': (320, 160), 'pixel': (180, 120)}
    if lineart_available():
        # Model lines carry the drawing; heavy hatching would bury them.
        defaults.update(pro=(300, 60), sketch=(420, 0))
    if detail:
        defaults.update(_HIGH_CAPS)
    def_b, def_g = defaults[style]
    n_black = max_black if max_black is not None else def_b
    n_gray = max_gray if max_gray is not None else def_g

    notes: dict = {}
    cropped = False
    face = None
    portrait_styles = ('sketch', 'fine', 'marker', 'pro', 'cartoon', 'jensen', 'ehsv')
    legacy_crop = style in ('cartoon', 'jensen', 'ehsv') or (style in ('pro', 'sketch') and lineart_available())
    if (detail and style in portrait_styles) or legacy_crop:
        from .cartoon import crop_to_bust, detect_face_any_size, find_portrait, lift_portrait_shadows
        if detail:
            bgr, face = find_portrait(bgr)
            notes['face'] = 'detected' if face is not None else 'source contours'
        else:
            face = detect_face_any_size(bgr)
        if face is not None:
            if style == 'jensen':
                bgr, face = crop_to_bust(bgr, face, below=1.65, side=3.3, top=-3.15, pad_bg=True)
            else:
                below, side = (1.25, 2.9) if style == 'cartoon' else (1.5, 3.0)
                bgr, face = crop_to_bust(bgr, face, below=below, side=side)
            cropped = True
            if detail:
                bgr = lift_portrait_shadows(bgr)
    if not cropped and style != 'pixel':
        # 760 px wide as before, but never taller than 1600 px (a 100x2000 strip became 760x15200), and
        # with the exact aspect ratio (the old 64 px floor squashed very wide pictures).
        # Trace style keeps up to 1200 px wide so tightly spaced pen hatching stays separated.
        h0, w0 = bgr.shape[:2]
        max_w = (1600.0 if detail else 1200.0) if style == 'trace' else 760.0
        k = min(max_w / w0, 1600.0 / h0)
        if detail and style == 'trace':
            k = min(k, 1.0)
        bgr = cv2.resize(bgr, (max(16, int(round(w0 * k))), max(16, int(round(h0 * k)))),
                         interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)

    green_polys: list = []
    orange_polys: list = []
    if style == 'vectorpd':
        from .cartoon import detect_face
        from .vectorpd import vectorpd_strokes
        # The whole picture, no crop; max_black sets the stroke count (at least 150).
        curves = vectorpd_strokes(bgr, detect_face(bgr), n_strokes=max(150, n_black))
        norm = float(max(bgr.shape[:2]))
        black_polys = _order_strokes_tsp([(np.asarray(c) / norm).round(5).tolist() for c in curves])
        gray_polys = []
    elif style == 'cartoon':
        from .cartoon import cartoon_portrait_paths
        black_polys, gray_polys = cartoon_portrait_paths(bgr, max_black=n_black, size_mm=size_mm, notes=notes,
                                                         face=face, crop=not cropped, detail=detail)
    elif style == 'jensen':
        from .cartoon import jensen_portrait_paths
        black_polys, gray_polys, green_polys = jensen_portrait_paths(
            bgr, max_black=n_black, max_gray=n_gray, size_mm=size_mm, notes=notes, face=face,
            crop=not cropped, detail=detail,
        )
    elif style == 'pro':
        black_polys, gray_polys = _pro_portrait_paths(bgr, max_black=n_black, max_gray=n_gray, size_mm=size_mm,
                                                     line_threshold=0.18 if detail else 0.22, detail=detail,
                                                     face=face if detail else None)
    elif style == 'ehsv':
        from .ehsv import ehsv_portrait_paths
        black_polys, gray_polys = ehsv_portrait_paths(bgr, max_black=n_black, size_mm=size_mm, face=face, detail=detail)
    elif style == 'trace':
        from .trace import trace_inks
        layers = trace_inks(bgr, max_black=n_black, max_accent=n_gray, size_mm=size_mm, detail=detail)
        black_polys, gray_polys = layers['black'], layers['gray']
        green_polys, orange_polys = layers['green'], layers['orange']
    elif style == 'pixel':
        from .pixel import pixel_portrait_paths
        pixel_by_color = pixel_portrait_paths(
            bgr,
            pixel_grid=pixel_grid,
            mode=pixel_mode or 'portrait',
            max_black=max_black,
            max_gray=max_gray,
            max_minutes=pixel_minutes,
            size_mm=size_mm,
            detail=detail,
        )
        black_polys = pixel_by_color['black']
        gray_polys = pixel_by_color['gray']
        green_polys = pixel_by_color['green']
        orange_polys = pixel_by_color['orange']
    else:
        smooth = cv2.bilateralFilter(bgr, d=7, sigmaColor=40, sigmaSpace=40)
        gray = brightness(smooth)
        if detail and face is not None:
            from .cartoon import subject_mask
            fg = subject_mask(bgr, face).astype(np.uint8) * 255
            face_box, face_skin = _landmark_face_region(fg, face)
        else:
            fg = _foreground_mask(bgr, keep_top_title=keep_top_title)
            face_box, face_skin = _detect_face_region(bgr, fg)
        hair_top_v, hair_bot_v, chin_v = _detect_face_ratios(gray, face_box=face_box)

        if style == 'sketch' and lineart_available():
            black_polys, gray_polys = _pro_portrait_paths(
                bgr, max_black=n_black, max_gray=min(105, n_gray) if detail else 0, size_mm=size_mm,
                line_threshold=0.12 if detail else 0.15, detail=detail,
                face=face if detail else None,
            )
        elif style == 'sketch':
            black_polys, gray_polys = _sketch_portrait_paths(bgr, fg, face_box, face_skin, max_black=n_black,
                                                           max_gray=n_gray, detail=detail)
        elif style == 'fine':
            black_polys, gray_polys = _fine_pen_paths(bgr, fg, face_box, face_skin, chin_v, max_black=n_black,
                                                     max_gray=n_gray, detail=detail)
        else:
            black_polys, gray_polys = _marker_paths(smooth, gray, fg, hair_top_v, hair_bot_v, chin_v, max_black=n_black,
                                                   max_gray=n_gray, detail=detail)

    if style in ('fine', 'marker'):
        # These styles work in fractions of the image width and height; the sheet layout scales both
        # axes alike, so convert to fractions of the longer side or non-square photos get stretched.
        h1, w1 = bgr.shape[:2]
        fx, fy = w1 / max(w1, h1), h1 / max(w1, h1)
        black_polys = [[[x * fx, y * fy] for x, y in p] for p in black_polys]
        gray_polys = [[[x * fx, y * fy] for x, y in p] for p in gray_polys]
    # Several styles keep a minimum number of strokes per region; an explicit limit still wins.
    # (Not for vectorpd: its strokes are already in drawing order, and cutting that tour would keep
    # only the top of the picture; it draws at least 150 strokes by design.)
    if max_black is not None and style != 'vectorpd':
        black_polys = black_polys[:max(0, max_black)]
    if max_gray is not None:
        gray_polys = gray_polys[:max(0, max_gray)]
    if detail and face is not None and style in ('sketch', 'fine', 'marker', 'pro', 'ehsv'):
        accents = _eye_accents(bgr, face, black_polys + gray_polys, size_mm)
        if accents:
            cap = n_black if max_black is not None else len(black_polys) + len(accents)
            black_polys = _order_strokes_tsp((accents + black_polys)[:max(0, cap)])
    if detail and style in ('sketch', 'fine', 'marker'):
        if style in ('fine', 'marker'):
            black_polys = _join_detail_lines(black_polys, gray_polys, size_mm)
        black_polys = _order_strokes_tsp(black_polys)
        gray_polys = _order_strokes_tsp(gray_polys)

    items: list[dict] = []
    for color_name, polys in (('black', black_polys), ('gray', gray_polys), ('green', green_polys), ('orange', orange_polys)):
        for idx, poly in enumerate(polys):
            items.append({'color': color_name, 'label': f'{color_name}-{idx:03d}', 'points': poly})

    est_box = (136, 108) if size_mm is None else size_mm
    est_min = round(estimate_minutes(items, size_mm=est_box), 2)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(items, indent=1) + '\n')
    if preview_path is not None:
        if style == 'pixel':
            nib_w = 10 if pixel_mode == 'whole' else max(6, min(14, int(round(12.0 * 28.0 / pixel_grid))))
        else:
            nib_w = 2 if style in ('sketch', 'fine', 'pro', 'vectorpd', 'ehsv', 'trace') else 3 if style in ('cartoon', 'jensen') else 5
        render_strokes_preview(out, preview_path, nib_width=nib_w, size_mm=size_mm)
    stats: dict[str, int | float | str] = {'black': len(black_polys)}
    if style == 'jensen':
        stats['gray'] = len(gray_polys)
        stats['green'] = len(green_polys)
    elif style == 'trace':
        stats['green'] = len(green_polys)
        if detail:
            stats.update(gray=len(gray_polys), orange=len(orange_polys))
    elif style == 'pixel':
        stats['gray'] = len(gray_polys)
        stats['green'] = len(green_polys)
        stats['orange'] = len(orange_polys)
    else:
        stats['gray'] = len(gray_polys)
    stats.update({'total': len(items), 'estimated_minutes': est_min})
    if 'face' in notes:
        stats['face'] = notes['face']
    return stats
