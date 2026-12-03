"""Pixel art conversion style: quantize a photo into a 4-marker + paper grid with serpentine fills."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .cartoon import Face, _glasses, detect_face_any_size, find_portrait, lift_portrait_shadows, subject_mask
from .convert import INK, _cv2, _order_strokes_tsp, _poly_len, colour_features, estimate_minutes
from .ehsv import _face_regions
from .path import COLORS, resolve_size

DEFAULT_GRID = 28
MIN_GRID = 8
MAX_GRID = 72
WHOLE_GRID = 48
MODES = ('portrait', 'whole')
DEFAULT_MINUTES = 35.0

# Minimum physical spacing between parallel serpentine passes on the sheet (mm).
_MIN_SPACING_MM = 2.55


def _hex_to_rgb(hex_code: str) -> tuple[int, int, int]:
    h = hex_code.lstrip('#')
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


PALETTE_RGB: dict[str, tuple[int, int, int]] = {
    **{c: _hex_to_rgb(INK[c]) for c in COLORS},
    'paper': (250, 249, 245),
}


def validate_pixel_grid(pixel_grid: int | None) -> int:
    """Validate the requested number of cells along the longer side."""
    if pixel_grid is None:
        return DEFAULT_GRID
    if isinstance(pixel_grid, bool) or not isinstance(pixel_grid, (int, np.integer)):
        raise ValueError(f'pixel_grid must be an integer between {MIN_GRID} and {MAX_GRID} (got {pixel_grid!r})')
    value = int(pixel_grid)
    if value < MIN_GRID or value > MAX_GRID:
        raise ValueError(f'pixel_grid must be between {MIN_GRID} and {MAX_GRID} (got {value})')
    return value


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB image (..., 3) to float32 CIE Lab (L* in 0..100, a*/b* centered at 0)."""
    cv2 = _cv2()
    bgr = np.ascontiguousarray(rgb[..., ::-1], dtype=np.uint8)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
    return np.stack([lab[..., 0] * (100.0 / 255.0), lab[..., 1] - 128.0, lab[..., 2] - 128.0], axis=-1)


def _palette_lab() -> dict[str, np.ndarray]:
    return {k: _rgb_to_lab(np.array([[rgb]], dtype=np.uint8))[0, 0] for k, rgb in PALETTE_RGB.items()}


def _whole_image_cells(bgr, rows, cols, palette):
    """Vote for an ink when it covers a visible part of a cell, including thin lines."""
    cv2 = _cv2()
    # Bound the palette pass on large photos while keeping plenty of samples per output cell.
    h, w = bgr.shape[:2]
    if max(h, w) > 1200:
        scale = 1200 / max(h, w)
        bgr = cv2.resize(bgr, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    lab = _rgb_to_lab(bgr[..., ::-1])
    weights = np.array([0.85, 1, 1], dtype=np.float32)
    distances = [(np.square(lab - palette[color]) * weights).sum(axis=-1) for color in (*COLORS, 'paper')]
    index = np.argmin(distances, axis=0)
    coverage = np.stack([
        cv2.resize((index == i).astype(np.float32), (cols, rows), interpolation=cv2.INTER_AREA)
        for i in range(len(COLORS))
    ], axis=-1)
    # Neutral midtones need more coverage than the dark outlines and saturated accents.
    minimum = np.array([0.14, 0.12, 0.15, 0.18])
    support = coverage / minimum
    return [
        [COLORS[int(cell.argmax())] if cell.max() >= 1 else None for cell in row]
        for row in support
    ]


def _bust_crop_sym(
    bgr: np.ndarray,
    face: Face,
    *,
    width: int = 760,
    below: float = 1.45,
    side: float = 2.9,
    top: float = -2.5,
) -> tuple[np.ndarray, Face]:
    """Crop symmetrically around the detected face so both shoulders and full hair fit."""
    cv2 = _cv2()
    h, w = bgr.shape[:2]
    chin_v = float((face.uv(face.mouth_a)[1] + face.uv(face.mouth_b)[1]) / 2.0) + 0.62
    corners = face.img(np.array([[-side, top], [side, top], [-side, chin_v + below], [side, chin_v + below]]))
    x0 = max(0, int(np.floor(corners[:, 0].min())))
    y0 = max(0, int(np.floor(corners[:, 1].min())))
    x1 = min(w, int(np.ceil(corners[:, 0].max())))
    y1 = min(h, int(np.ceil(corners[:, 1].max())))
    if x1 - x0 < 32 or y1 - y0 < 32:
        return bgr, face
    patch = bgr[y0:y1, x0:x1]
    ph, pw = patch.shape[:2]
    k = width / float(pw)
    crop = cv2.resize(
        patch,
        (width, max(32, int(round(ph * k)))),
        interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC,
    )
    move = lambda p: (p - [x0, y0]) * k
    return crop, Face(
        move(face.eye_a),
        move(face.eye_b),
        move(face.nose),
        move(face.mouth_a),
        move(face.mouth_b),
        face.detected,
    )


def _portrait_foreground(crop: np.ndarray, face: Face) -> np.ndarray:
    """Segment the portrait subject cleanly, recovering split blazer shoulders around light shirts."""
    cv2 = _cv2()
    h, w = crop.shape[:2]
    fg = subject_mask(crop, face).astype(np.uint8) * 255

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    uv = face.uv(np.stack([xx, yy], axis=-1))
    u, v = uv[..., 0], uv[..., 1]
    chin_v = float((face.uv(face.mouth_a)[1] + face.uv(face.mouth_b)[1]) / 2.0) + 0.62

    feat = colour_features(cv2.bilateralFilter(crop, d=7, sigmaColor=30, sigmaSpace=30)).astype(np.float32)
    torso_cone = (v > chin_v + 0.15) & (np.abs(u) < 3.4)
    fg_torso = (fg > 0) & torso_cone & (v > chin_v + 0.35)
    if np.count_nonzero(fg_torso) >= 150:
        torso_feats = feat[fg_torso]
        dark_cut = np.percentile(torso_feats[:, 0], 25)
        garment = torso_feats[torso_feats[:, 0] <= dark_cut + 14.0]
        if len(garment) >= 40:
            proto = np.median(garment, axis=0)
            dist = np.linalg.norm(feat - proto, axis=2)
            cand = (torso_cone & (dist < 28.0) & (fg == 0)).astype(np.uint8) * 255
            cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
            cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
            num, labels, stats, _ = cv2.connectedComponentsWithStats(cand)
            for cid in range(1, num):
                if stats[cid, cv2.CC_STAT_AREA] >= w * h * 0.012:
                    fg[labels == cid] = 255

    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(fg, cnts, -1, 255, cv2.FILLED)
    return fg > 0


def quantize_pixel_grid(
    bgr: np.ndarray,
    *,
    pixel_grid: int | None = None,
    mode: str = 'portrait',
    detail: bool = False,
) -> tuple[list[list[str | None]], int, int, float]:
    """Quantize an image into square cells assigned to COLORS or None (blank paper).

    Returns ``(grid_colors, rows, cols, norm)`` where ``norm = float(max(cols, rows))``.
    """
    cv2 = _cv2()
    grid = validate_pixel_grid(pixel_grid)
    if mode not in MODES:
        raise ValueError(f'unknown pixel mode: {mode!r}')
    pal_lab = _palette_lab()

    if mode == 'whole':
        h, w = bgr.shape[:2]
        norm = max(h, w)
        rows, cols = max(1, round(grid * h / norm)), max(1, round(grid * w / norm))
        return _whole_image_cells(bgr, rows, cols, pal_lab), rows, cols, float(grid)

    if detail:
        bgr, face = find_portrait(bgr)
    else:
        face = detect_face_any_size(bgr)
    if face is not None:
        crop, cf = _bust_crop_sym(bgr, face)
        if detail:
            crop = lift_portrait_shadows(crop)
        fg = _portrait_foreground(crop, cf)
        regions = _face_regions(fg.astype(np.uint8) * 255, cf)
        glasses = _glasses(cf, cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
    else:
        crop = bgr
        cf = None
        fg = np.ones(crop.shape[:2], dtype=bool)
        regions = {}
        glasses = None

    h, w = crop.shape[:2]
    if h >= w:
        rows = grid
        cols = max(1, int(round(grid * w / float(h))))
    else:
        cols = grid
        rows = max(1, int(round(grid * h / float(w))))
    norm = float(max(cols, rows))

    full_lab = _rgb_to_lab(crop[..., ::-1])
    small_lab = np.zeros((rows, cols, 3), dtype=np.float32)
    small_fg = np.zeros((rows, cols), dtype=bool)
    cell_p10_l = np.zeros((rows, cols), dtype=np.float32)

    for r in range(rows):
        y0 = int(r * h / rows)
        y1 = max(y0 + 1, int((r + 1) * h / rows))
        for c in range(cols):
            x0 = int(c * w / cols)
            x1 = max(x0 + 1, int((c + 1) * w / cols))
            patch_fg = fg[y0:y1, x0:x1]
            small_fg[r, c] = float(patch_fg.mean()) >= 0.45
            patch_lab = full_lab[y0:y1, x0:x1]
            # Use median over foreground pixels so cell borders do not anti-alias black/white edges into gray.
            vals = patch_lab[patch_fg] if (small_fg[r, c] and np.any(patch_fg)) else patch_lab.reshape(-1, 3)
            small_lab[r, c] = np.median(vals, axis=0)
            cell_p10_l[r, c] = float(np.percentile(vals[:, 0], 10))

    eye_cells: set[tuple[int, int]] = set()
    glasses_cells: set[tuple[int, int]] = set()
    mouth_cells: set[tuple[int, int]] = set()
    face_mask_s = np.zeros((rows, cols), dtype=bool)
    hair_s = np.zeros((rows, cols), dtype=bool)
    l_skin = 55.0

    if cf is not None:
        face_mask_s = cv2.resize((regions['face'] > 0).astype(np.uint8) * 255, (cols, rows), interpolation=cv2.INTER_AREA) >= 128
        hair_s = cv2.resize((regions['hair'] > 0).astype(np.uint8) * 255, (cols, rows), interpolation=cv2.INTER_AREA) >= 128

        # Snap nearly level eyes onto the same pixel row for crisp pixel-art symmetry.
        er_a = int(np.clip(round(cf.eye_a[1] * rows / h - 0.5), 0, rows - 1))
        er_b = int(np.clip(round(cf.eye_b[1] * rows / h - 0.5), 0, rows - 1))
        ec_a = int(np.clip(round(cf.eye_a[0] * cols / w - 0.5), 0, cols - 1))
        ec_b = int(np.clip(round(cf.eye_b[0] * cols / w - 0.5), 0, cols - 1))
        if abs(er_a - er_b) == 1 and abs(cf.eye_a[1] - cf.eye_b[1]) < 0.45 * (h / float(rows)):
            er_mid = int(np.clip(round(0.5 * (cf.eye_a[1] + cf.eye_b[1]) * rows / h - 0.5), 0, rows - 1))
            er_a = er_b = er_mid
        eye_cells.add((er_a, ec_a))
        eye_cells.add((er_b, ec_b))
        if grid >= 38:
            if ec_a + 1 < cols:
                eye_cells.add((er_a, ec_a + 1))
            if ec_b + 1 < cols:
                eye_cells.add((er_b, ec_b + 1))

        if glasses is not None and grid >= 34:
            v_top = 0.5 * (glasses.top[0] + glasses.top[1])
            for u in np.linspace(glasses.outer[0] * 0.82, glasses.outer[1] * 0.82, 16):
                gp = cf.img(np.array([u, v_top]))
                gc = int(np.clip(round(gp[0] * cols / w - 0.5), 0, cols - 1))
                gr = int(np.clip(round(gp[1] * rows / h - 0.5), 0, rows - 1))
                glasses_cells.add((gr, gc))

        for t in (0.25, 0.5, 0.75):
            mp = (1.0 - t) * cf.mouth_a + t * cf.mouth_b
            mc = int(np.clip(round(mp[0] * cols / w - 0.5), 0, cols - 1))
            mr = int(np.clip(round(mp[1] * rows / h - 0.5), 0, rows - 1))
            mouth_cells.add((mr, mc))

        skin_cands = face_mask_s & (small_lab[:, :, 1] > 4.0) & (small_lab[:, :, 2] > 4.0)
        for rr, cc in eye_cells | mouth_cells | glasses_cells:
            skin_cands[rr, cc] = False
        if np.any(skin_cands):
            l_skin = float(np.median(small_lab[skin_cands, 0]))

    grid_c: list[list[str | None]] = [[None] * cols for _ in range(rows)]
    for r in range(rows):
        for c in range(cols):
            if not small_fg[r, c]:
                continue
            l_val, a_val, b_val = float(small_lab[r, c, 0]), float(small_lab[r, c, 1]), float(small_lab[r, c, 2])
            chroma = math.hypot(a_val, b_val)

            if (r, c) in eye_cells and cell_p10_l[r, c] < l_skin - 6.0:
                grid_c[r][c] = 'black'
                continue
            if (r, c) in glasses_cells:
                grid_c[r][c] = 'black'
                continue
            if (r, c) in mouth_cells and (cell_p10_l[r, c] < l_skin - 12.0 or l_val < l_skin - 6.0):
                grid_c[r][c] = 'black'
                continue

            # Blank (paper) threshold: hair keeps silver highlights up to L* = 86; light paper/shirts clear earlier.
            if hair_s[r, c]:
                if l_val >= 86.0:
                    continue
            else:
                if l_val >= 90.0 or (l_val >= 80.0 and chroma < 24.0) or (l_val >= 68.0 and chroma < 15.0):
                    continue

            # Portrait skin handling: keep warm skin orange (or paper on bright specular highlights), never dull gray.
            if cf is not None and (face_mask_s[r, c] or (a_val > 8.0 and b_val > 10.0 and not hair_s[r, c])):
                if l_val < 15.5:
                    grid_c[r][c] = 'black'
                    continue
                if l_val >= max(77.0, l_skin + 20.0):
                    continue
                if a_val > 5.0 and b_val > 6.0:
                    grid_c[r][c] = 'orange'
                    continue

            best_k = 'paper'
            best_d = float('inf')
            cell_vec = np.array([l_val, a_val, b_val], dtype=np.float32)
            for k, plab in pal_lab.items():
                dl = float(cell_vec[0] - plab[0])
                da = float(cell_vec[1] - plab[1])
                db = float(cell_vec[2] - plab[2])
                d = math.sqrt(0.85 * dl * dl + da * da + db * db)
                # Penalize mapping chromatic colours onto neutral gray.
                if k == 'gray' and chroma > 14.0:
                    d += (chroma - 14.0) * 1.15
                if k == 'paper' and hair_s[r, c]:
                    d += 12.0
                if d < best_d:
                    best_d = d
                    best_k = k
            grid_c[r][c] = None if best_k == 'paper' else best_k

    # Clean isolated 1-cell specks on portraits while preserving eyes, glasses, and mouth.
    if cf is not None:
        cleaned = [row[:] for row in grid_c]
        protected = eye_cells | mouth_cells | glasses_cells
        for r in range(rows):
            for c in range(cols):
                if (r, c) in protected or grid_c[r][c] is None:
                    continue
                cur = grid_c[r][c]
                nbrs = [
                    grid_c[r + dr][c + dc]
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                    if 0 <= r + dr < rows and 0 <= c + dc < cols
                ]
                if cur not in nbrs:
                    non_none = [n for n in nbrs if n is not None]
                    if len(non_none) >= 3:
                        cleaned[r][c] = max(set(non_none), key=non_none.count)
                    elif nbrs.count(None) >= 3:
                        cleaned[r][c] = None
        grid_c = cleaned

    return grid_c, rows, cols, norm


def _inset_region_outlines(
    grid_c: list[list[str | None]],
    rows: int,
    cols: int,
    norm: float,
    color_name: str,
    inset: float = 0.14,
) -> list[list[list[float]]]:
    """Trace orthogonal region boundaries for `color_name`, offset slightly inward to avoid overlap."""
    adj: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    for r in range(rows):
        for c in range(cols):
            if grid_c[r][c] != color_name:
                continue
            if r == 0 or grid_c[r - 1][c] != color_name:
                adj[(c, r)].append((c + 1, r))
            if c == cols - 1 or grid_c[r][c + 1] != color_name:
                adj[(c + 1, r)].append((c + 1, r + 1))
            if r == rows - 1 or grid_c[r + 1][c] != color_name:
                adj[(c + 1, r + 1)].append((c, r + 1))
            if c == 0 or grid_c[r][c - 1] != color_name:
                adj[(c, r + 1)].append((c, r))

    loops: list[list[list[float]]] = []
    while any(adj.values()):
        start = next(u for u, vs in adj.items() if vs)
        nxt0 = adj[start].pop(0)
        verts = [start, nxt0]
        cur = nxt0
        while cur != start:
            dx = cur[0] - verts[-2][0]
            dy = cur[1] - verts[-2][1]
            cands = adj[cur]
            if not cands:
                break
            # Turn toward region interior first at pinch corners so diagonal cells stay decoupled.
            chosen = None
            for pdx, pdy in ((-dy, dx), (dx, dy), (dy, -dx)):
                cand = (cur[0] + pdx, cur[1] + pdy)
                if cand in cands:
                    chosen = cand
                    break
            if chosen is None:
                chosen = cands[0]
            cands.remove(chosen)
            verts.append(chosen)
            cur = chosen

        if len(verts) < 4 or verts[-1] != start:
            continue
        ring = verts[:-1]
        simp = []
        n = len(ring)
        for i in range(n):
            p_prev = ring[(i - 1) % n]
            p_cur = ring[i]
            p_next = ring[(i + 1) % n]
            if (p_cur[0] - p_prev[0]) * (p_next[1] - p_cur[1]) == (p_cur[1] - p_prev[1]) * (p_next[0] - p_cur[0]):
                continue
            simp.append(p_cur)
        if len(simp) < 4:
            continue

        m = len(simp)
        out_pts: list[list[float]] = []
        for i in range(m):
            p_prev = simp[(i - 1) % m]
            p_cur = simp[i]
            p_next = simp[(i + 1) % m]
            dx1, dy1 = p_cur[0] - p_prev[0], p_cur[1] - p_prev[1]
            l1 = math.hypot(dx1, dy1)
            n1 = (-dy1 / l1, dx1 / l1)
            dx2, dy2 = p_next[0] - p_cur[0], p_next[1] - p_cur[1]
            l2 = math.hypot(dx2, dy2)
            n2 = (-dy2 / l2, dx2 / l2)
            ox = p_cur[0] + inset * (n1[0] + n2[0])
            oy = p_cur[1] + inset * (n1[1] + n2[1])
            out_pts.append([round(ox / norm, 5), round(oy / norm, 5)])
        out_pts.append(out_pts[0])
        loops.append(out_pts)
    return loops


def _fill_run_serpentine(
    r: int,
    c_start: int,
    c_end: int,
    cell_mm: float,
    scale_mm: float,
    *,
    outline: bool = True,
    spacing_mm: float = _MIN_SPACING_MM,
) -> list[list[float]] | None:
    """Fill a merged horizontal run [c_start..c_end] in row `r` with a continuous serpentine stroke."""
    pad_mm = min(0.35, 0.14 * cell_mm)
    x0_mm = c_start * cell_mm + pad_mm
    x1_mm = (c_end + 1) * cell_mm - pad_mm
    y0_mm = r * cell_mm + pad_mm
    y1_mm = (r + 1) * cell_mm - pad_mm
    uw = x1_mm - x0_mm
    uh = y1_mm - y0_mm

    if uh >= spacing_mm:
        n_pass = 1 + int(math.floor(uh / spacing_mm))
        ys = np.linspace(y0_mm, y1_mm, n_pass)
        pts: list[list[float]] = []
        for i, ym in enumerate(ys):
            yn = ym / scale_mm
            xa, xb = (x0_mm / scale_mm, x1_mm / scale_mm) if i % 2 == 0 else (x1_mm / scale_mm, x0_mm / scale_mm)
            pts.extend([[round(float(xa), 5), round(float(yn), 5)], [round(float(xb), 5), round(float(yn), 5)]])
        return pts

    if c_start == c_end and outline:
        # Single-cell dot (e.g., an eye): inset outline covers the rim, diagonal pass fills the center.
        if cell_mm < 2.6:
            return None
        return [
            [round(float((c_start + 0.16) * cell_mm / scale_mm), 5), round(float((r + 0.16) * cell_mm / scale_mm), 5)],
            [round(float((c_end + 0.84) * cell_mm / scale_mm), 5), round(float((r + 0.84) * cell_mm / scale_mm), 5)],
        ]

    if uw >= spacing_mm:
        n_pass = 1 + int(math.floor(uw / spacing_mm))
        xs = np.linspace(x0_mm, x1_mm, n_pass)
        pts = []
        for i, xm in enumerate(xs):
            xn = xm / scale_mm
            ya, yb = (y0_mm / scale_mm, y1_mm / scale_mm) if i % 2 == 0 else (y1_mm / scale_mm, y0_mm / scale_mm)
            pts.extend([[round(float(xn), 5), round(float(ya), 5)], [round(float(xn), 5), round(float(yb), 5)]])
        return pts

    if not outline:
        ym = 0.5 * (y0_mm + y1_mm) / scale_mm
        return [
            [round(float(x0_mm / scale_mm), 5), round(float(ym), 5)],
            [round(float(x1_mm / scale_mm), 5), round(float(ym), 5)],
        ]
    return None


def _cap_to_budget(
    by_color: dict[str, list[list[list[float]]]],
    caps: dict[str, int | None],
    *,
    size_mm,
    max_minutes: float | None,
) -> dict[str, list[list[list[float]]]]:
    """Apply per-colour stroke limits and, if needed, trim shortest strokes to fit max_minutes."""
    capped: dict[str, list[list[list[float]]]] = {}
    for col in COLORS:
        polys = sorted(by_color.get(col, []), key=_poly_len, reverse=True)
        cap = caps.get(col)
        lim = len(polys) if cap is None else max(0, int(cap))
        capped[col] = polys[:lim]

    if max_minutes is None:
        return capped

    def all_items(pools: dict[str, list[list[list[float]]]]) -> list[dict]:
        items: list[dict] = []
        for col in COLORS:
            for i, poly in enumerate(pools[col]):
                items.append({'color': col, 'label': f'{col}-{i:03d}', 'points': poly})
        return items

    while (minutes := estimate_minutes(all_items(capped), size_mm=size_mm)) > max_minutes:
        # Drop the shortest stroke from the colour that currently has the most strokes (keep >=1 if others exist).
        non_empty = [c for c in COLORS if len(capped[c]) > 1]
        if not non_empty:
            non_empty = [c for c in COLORS if len(capped[c]) > 0]
        if not non_empty:
            break
        victim_col = max(non_empty, key=lambda c: len(capped[c]))
        count = len(capped[victim_col])
        trim = min(max(1, count - 1), max(1, int(count * min(0.1, 1 - max_minutes / minutes))))
        del capped[victim_col][-trim:]
    return capped


def pixel_portrait_paths(
    bgr: np.ndarray,
    *,
    pixel_grid: int | None = None,
    mode: str = 'portrait',
    detail: bool = False,
    max_black: int | None = None,
    max_gray: int | None = None,
    max_green: int | None = None,
    max_orange: int | None = None,
    size_mm=None,
    outline: bool = True,
    max_minutes: float | None = DEFAULT_MINUTES,
) -> dict[str, list[list[list[float]]]]:
    """Convert BGR image to per-colour normalised polylines in pixel-art style."""
    if max_minutes is not None and (not math.isfinite(max_minutes) or max_minutes <= 0):
        raise ValueError('--pixel-minutes must be positive and finite')
    grid_c, rows, cols, norm = quantize_pixel_grid(bgr, pixel_grid=pixel_grid, mode=mode, detail=detail)
    coords = [(r, c) for r in range(rows) for c in range(cols) if grid_c[r][c] is not None]
    if not coords:
        return {c: [] for c in COLORS}

    box = resolve_size(size_mm)
    drawable = box - np.minimum(10.0, box * 0.10)
    r0 = min(r for r, _ in coords)
    r1 = max(r for r, _ in coords)
    c0 = min(c for _, c in coords)
    c1 = max(c for _, c in coords)
    span_x = (c1 - c0 + 1) / norm
    span_y = (r1 - r0 + 1) / norm
    scale_mm = float(min(drawable[0] / max(span_x, 1e-6), drawable[1] / max(span_y, 1e-6)))
    cell_mm = scale_mm / norm
    spacing_mm = 1.15 if mode == 'whole' else _MIN_SPACING_MM

    by_color: dict[str, list[list[list[float]]]] = {col: [] for col in COLORS}
    for color_name in COLORS:
        polys: list[list[list[float]]] = []
        for r in range(rows):
            c = 0
            while c < cols:
                if grid_c[r][c] != color_name:
                    c += 1
                    continue
                end = c
                while end + 1 < cols and grid_c[r][end + 1] == color_name:
                    end += 1
                stroke = _fill_run_serpentine(r, c, end, cell_mm, scale_mm, outline=outline, spacing_mm=spacing_mm)
                if stroke is not None:
                    polys.append(stroke)
                c = end + 1
        if outline:
            polys.extend(_inset_region_outlines(grid_c, rows, cols, norm, color_name, inset=0.14))
        by_color[color_name] = polys

    caps = {
        'black': max_black,
        'gray': max_gray,
        'green': max_green,
        'orange': max_orange,
    }
    capped = _cap_to_budget(by_color, caps, size_mm=box, max_minutes=max_minutes)
    return {col: _order_strokes_tsp(capped[col]) for col in COLORS}
