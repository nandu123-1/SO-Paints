"""Convert portrait photos into two-pen (`black` + `gray`) stroke JSON and previews."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .path import resolve_size, strokes

INK = {'black': '#242423', 'green': '#45a35a', 'gray': '#888885', 'orange': '#de752a'}
STYLES = ('sketch', 'fine', 'marker')


def _cv2():
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "Image conversion requires OpenCV (cv2). Install opencv-python-headless or run with lelab."
        ) from exc
    return cv2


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
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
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
        out = np.where(labels == best, 255, 0).astype(np.uint8)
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
) -> tuple[list[list[list[float]]], list[list[list[float]]]]:
    cv2 = _cv2()
    h, w = bgr.shape[:2]
    norm = float(max(w, h))
    smooth = cv2.bilateralFilter(bgr, d=9, sigmaColor=24, sigmaSpace=24)
    lum = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)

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
        step_px=2.8, max_steps=16, ink_drop=0.42, ink_radius=4, angle_bias_deg=(0.0 if is_light_hair else 25.0),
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

    gray_sharp = cv2.cvtColor(cv2.bilateralFilter(bgr, d=5, sigmaColor=14, sigmaSpace=14), cv2.COLOR_BGR2GRAY)
    gray_u8 = np.clip(lum, 0, 255).astype(np.uint8)
    edges_body = cv2.bitwise_and(cv2.Canny(gray_u8, 52, 132), cv2.subtract(fg, face_zone))
    edges_face_clean = cv2.bitwise_and(cv2.Canny(gray_sharp, 42, 112), face_zone)
    fg_outline = cv2.Canny(cv2.morphologyEx(fg, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)), 80, 160)
    fg_outline[:6, :] = 0
    fg_outline[-4:, :] = 0
    fg_outline[:, :4] = 0
    fg_outline[:, -4:] = 0

    anchor_edges = cv2.bitwise_or(cv2.bitwise_or(edges_body, edges_face_clean), fg_outline)
    anchor_polys = _trace_skeleton_paths(anchor_edges, int(norm), int(norm), eps=0.90, min_arc=8.0)
    face_anch = [p for p in anchor_polys if any(pt[1] * norm < chin_y + 18 for pt in p)]
    body_anch = sorted([p for p in anchor_polys if all(pt[1] * norm >= chin_y + 18 for pt in p) and _poly_len(p) >= 0.015], key=_poly_len, reverse=True)
    anchor_keep = sorted(face_anch, key=_poly_len, reverse=True)[:115] + body_anch[:45]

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
) -> tuple[list[list[list[float]]], list[list[list[float]]]]:
    cv2 = _cv2()
    h, w = bgr.shape[:2]
    smooth = cv2.bilateralFilter(bgr, d=9, sigmaColor=24, sigmaSpace=24)
    gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)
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

    gray_soft = cv2.cvtColor(cv2.bilateralFilter(bgr, d=5, sigmaColor=16, sigmaSpace=16), cv2.COLOR_BGR2GRAY)
    gray_soft_clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8)).apply(gray_soft)
    edges_face = cv2.bitwise_and(cv2.Canny(gray, 48, 125), face_mask)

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
        w, h, eps=1.0, min_arc=11.0,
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
    hair_out = sorted(hair_polys, key=_poly_len, reverse=True)[: min(len(hair_polys), 36)]
    body_keep = sorted(body_polys, key=_poly_len, reverse=True)[: max(70, rem - len(hair_out) - 65)]
    rem2 = max(0, rem - len(hair_out) - len(body_keep))
    black_polys = _order_nearest_neighbor(primary_face + hair_out + body_keep + hair_hatch[:rem2])

    hair_mid = ((((gray >= 48) & (gray < 115)) | ((gray > 105) & (hsv[:, :, 1] < 40))) & (hair_zone > 0)).astype(np.uint8) * 255
    blazer_mid = ((gray >= 35) & (gray < 95) & (fg > 0)).astype(np.uint8) * 255
    blazer_mid[: int(h * min(0.95, chin_v + 0.05)), :] = 0
    blazer_mid = cv2.morphologyEx(blazer_mid, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    gray_polys = _hatch_mask(hair_mid, angle_deg=32.0, spacing=8, min_run_px=8.0)
    gray_polys.extend(_hatch_mask(blazer_mid, angle_deg=42.0, spacing=13, min_run_px=15.0))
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
    gray_polys.extend(_hatch_mask(jacket_mid, angle_deg=45.0, spacing=15, min_run_px=16.0))
    gray_polys = _order_nearest_neighbor(sorted(gray_polys, key=_poly_len, reverse=True)[:max_gray])
    return black_polys, gray_polys


def render_strokes_preview(strokes_path: str | Path, out_png: str | Path, *, nib_width: int = 2, size_mm=None) -> Path:
    """Render a strokes JSON file directly onto the virtual paper preview."""
    box = resolve_size(size_mm)
    plan = strokes(str(strokes_path), size_mm=box)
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
) -> dict[str, int]:
    """Convert an input photo into claude-paints-jensen compatible strokes JSON."""
    if style not in STYLES:
        raise ValueError(f'unknown style {style!r}; expected one of {STYLES}')
    cv2 = _cv2()
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f'Could not read image: {image_path}')

    defaults = {'sketch': (420, 360), 'fine': (380, 120), 'marker': (240, 75)}
    def_b, def_g = defaults[style]
    n_black = max_black if max_black is not None else def_b
    n_gray = max_gray if max_gray is not None else def_g

    target_w = 760
    h0, w0 = bgr.shape[:2]
    target_h = max(64, int(round(target_w * (h0 / w0))))
    bgr = cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)

    fg = _foreground_mask(bgr, keep_top_title=keep_top_title)
    smooth = cv2.bilateralFilter(bgr, d=7, sigmaColor=40, sigmaSpace=40)
    gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)
    face_box, face_skin = _detect_face_region(bgr, fg)
    hair_top_v, hair_bot_v, chin_v = _detect_face_ratios(gray, face_box=face_box)

    if style == 'sketch':
        black_polys, gray_polys = _sketch_portrait_paths(bgr, fg, face_box, face_skin, max_black=n_black, max_gray=n_gray)
    elif style == 'fine':
        black_polys, gray_polys = _fine_pen_paths(bgr, fg, face_box, face_skin, chin_v, max_black=n_black, max_gray=n_gray)
    else:
        black_polys, gray_polys = _marker_paths(smooth, gray, fg, hair_top_v, hair_bot_v, chin_v, max_black=n_black, max_gray=n_gray)

    items: list[dict] = []
    for idx, poly in enumerate(black_polys):
        items.append({'color': 'black', 'label': f'black-{idx:03d}', 'points': poly})
    for idx, poly in enumerate(gray_polys):
        items.append({'color': 'gray', 'label': f'gray-{idx:03d}', 'points': poly})

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(items, indent=1) + '\n')
    if preview_path is not None:
        render_strokes_preview(out, preview_path, nib_width=(2 if style in ('sketch', 'fine') else 5), size_mm=size_mm)
    return {'black': len(black_polys), 'gray': len(gray_polys), 'total': len(items)}
