"""Trace style: vectorise an existing pen/ink/pencil illustration into robot-arm strokes."""

from __future__ import annotations

import math

import numpy as np

from .convert import (
    _chaikin_smooth,
    _cv2,
    _dedup_parallel_strokes,
    _hatch_mask,
    _join_nearby_endpoints,
    _order_strokes_tsp,
    _poly_arc_mm,
    _prune_skeleton_spurs,
    _rdp_simplify,
    _resample_smooth,
    _trace_raw_skeleton_chains,
    _zhang_suen_thin,
)
from .path import COLORS, resolve_size


def _separate_ink_masks(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Separate an illustration into (black_mask, green_mask, val_u8).

    Paper (including warm cream paper and faint watermarks) is rejected via high V and
    low saturation.  Green ink is isolated by HSV hue/saturation/value bands.  Black ink
    combines dark core ink with local dark-ridge detection so pencil-grain hatching stays
    crisp without bridging adjacent parallel hatch strokes.
    """
    cv2 = _cv2()
    # Mild edge-preserving filter calms JPEG/pencil grain without bridging 2-px hatch gaps.
    smooth = cv2.bilateralFilter(bgr, d=5, sigmaColor=16, sigmaSpace=16)
    hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV)
    h_u8, s_u8, v_u8 = cv2.split(hsv)

    # Estimate paper brightness from low-saturation bright pixels (works for white & cream).
    paper_cand = (s_u8 < 60) & (v_u8 > 180)
    if int(np.count_nonzero(paper_cand)) > max(64, int(0.02 * v_u8.size)):
        v_paper = float(np.percentile(v_u8[paper_cand], 80))
    else:
        v_paper = 250.0

    # Green ink: green hue band, enough saturation to reject cream/gray, not near-black.
    green_core = (
        (h_u8 >= 32)
        & (h_u8 <= 92)
        & (s_u8 >= 38)
        & (v_u8 >= 42)
        & ((v_u8 <= min(232.0, v_paper - 16.0)) | (s_u8 >= 75))
    )
    green_soft = (
        (h_u8 >= 30)
        & (h_u8 <= 95)
        & (s_u8 >= 28)
        & (v_u8 >= 38)
        & (v_u8 <= min(236.0, v_paper - 12.0))
    )
    if np.any(green_core):
        dil = cv2.dilate(green_core.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        green = green_core | (green_soft & dil)
    else:
        green = green_core

    # Black ink:
    # 1) Dark core ink (crisp outlines, solid hair patches, facial details)
    black_v_hi = min(115.0, max(80.0, v_paper - 125.0))
    black_strong = (~green) & (v_u8 < black_v_hi)

    # 2) Pencil/ink hatching & lighter dark strokes: locally darker than neighborhood,
    #    rejecting faint cheek smudges, pale cream paper grain, and watermarks.
    v_f = v_u8.astype(np.float32)
    local_bg = cv2.GaussianBlur(v_f, (0, 0), sigmaX=4.0)
    ridge_drop = local_bg - v_f
    dark_enough = v_u8 < min(182.0, v_paper - 55.0)
    black_hatch = (~green) & dark_enough & (ridge_drop >= 24.0)

    black_raw = black_strong | black_hatch
    return black_raw.astype(np.uint8) * 255, green.astype(np.uint8) * 255, v_u8


def _despeckle(mask: np.ndarray, min_area_px: int) -> np.ndarray:
    """Remove isolated connected components smaller than min_area_px."""
    cv2 = _cv2()
    if min_area_px <= 1 or not np.any(mask):
        return mask
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n_cc <= 1:
        return np.zeros_like(mask)
    areas = stats[:, cv2.CC_STAT_AREA]
    keep = np.zeros(n_cc, dtype=bool)
    keep[1:] = areas[1:] >= min_area_px
    return np.where(keep[labels], np.uint8(255), np.uint8(0))


def _trace_ink_dots(mask, mm_per_px):
    """Preserve compact pupils and punctuation which thin to a point."""
    cv2 = _cv2()
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    remaining = mask.copy()
    dots = []
    theta = np.linspace(0.0, 2.5 * np.pi, 24)
    spiral = np.column_stack((np.cos(theta), np.sin(theta))) * np.minimum(theta[:, None] / (1.8 * np.pi), 1.0)
    for index in range(1, count):
        x, y, width, height, area = stats[index]
        diameter = max(width, height) * mm_per_px
        if not (1.2 <= diameter <= 3.6 and min(width, height) >= .67 * max(width, height) and area >= .56 * width * height):
            continue
        tile = remaining[y:y + height, x:x + width]
        tile[labels[y:y + height, x:x + width] == index] = 0
        dots.append(((centroids[index] + spiral * [width * .34, height * .34]) * mm_per_px, 2.8))
    return remaining, dots


def _vectorize_mask(
    mask: np.ndarray,
    val_u8: np.ndarray,
    *,
    mm_per_px: float,
    px_per_mm: float,
    min_len_mm: float = 3.5,
    dup_dist_mm: float = 2.35,
    outline_dup_dist_mm: float | None = None,
    solid_radius_mm: float = 1.9,
    hatch_spacing_mm: float = 2.75,
    hatch_angle_deg: float = -35.0,
) -> list[tuple[np.ndarray, float]]:
    """Convert an ink binary mask into cleaned, deduplicated (pts_mm, weight) polylines.

    Thin lines are traced as single centrelines. Solid regions also receive hatching
    at the requested physical spacing.
    """
    cv2 = _cv2()
    h, w = mask.shape[:2]
    if not np.any(mask):
        return []

    # 1. Identify large solid filled regions (e.g. thick hair fill) vs line/hatch strokes.
    #    Close tiny 1-px grain pinholes on a temporary copy so solid hair locks do not fracture.
    r_solid_px = max(6, int(round(solid_radius_mm * px_per_mm)))
    open_kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_solid_px + 1, 2 * r_solid_px + 1))
    solid_probe = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    eroded_core = cv2.erode(solid_probe, open_kern)

    min_core_area = max(16.0, 6.0 * (px_per_mm ** 2))
    n_cc, lbls, st, _ = cv2.connectedComponentsWithStats(eroded_core, connectivity=8)
    solid_core = np.zeros_like(mask)
    for cid in range(1, n_cc):
        if st[cid, cv2.CC_STAT_AREA] >= min_core_area:
            solid_core[lbls == cid] = 255

    solid_mask = cv2.dilate(solid_core, open_kern) if np.any(solid_core) else np.zeros_like(mask)
    solid_mask = cv2.bitwise_and(solid_mask, solid_probe)

    if np.any(solid_mask):
        inner_erode = cv2.erode(solid_mask, np.ones((5, 5), np.uint8))
        line_mask = cv2.subtract(mask, inner_erode)
    else:
        line_mask = mask.copy()

    skel = _zhang_suen_thin(line_mask)
    skel = _prune_skeleton_spurs(skel, max_spur_px=max(2.0, 0.80 * px_per_mm))

    # length_bias=0.0 ensures continuous outlines are not hijacked by crossing hatch lines;
    # a tiny short_merge_px bridges 2-5 px pixel-staircase junction steps on contours.
    raw_chains = _trace_raw_skeleton_chains(
        skel,
        min_arc_px=max(2.0, 0.30 * px_per_mm),
        short_merge_px=max(4.0, 0.70 * px_per_mm),
        length_bias=0.0,
    )

    def px_to_mm(pts: np.ndarray) -> np.ndarray:
        return pts * mm_per_px

    weighted_mm: list[tuple[np.ndarray, float]] = []
    for ch in raw_chains:
        pm = _chaikin_smooth(px_to_mm(ch), iterations=2)
        if _poly_arc_mm(pm) < 0.4:
            continue
        xs = np.clip(np.round(ch[:, 0]).astype(int), 0, w - 1)
        ys = np.clip(np.round(ch[:, 1]).astype(int), 0, h - 1)
        med_v = float(np.median(val_u8[ys, xs]))
        # Crisp dark ink strokes (V < 95) get priority weight >= 2.5 so close facial lines
        # use outline_dup_dist_mm, while lighter pencil hatching uses dup_dist_mm (>= 2.5 mm).
        # Curved contours outrank straight hatch lines when competing within dup_dist_mm.
        chord = float(math.hypot(*(pm[-1] - pm[0])))
        arc = _poly_arc_mm(pm)
        is_curved = arc >= 8.0 and (chord / max(arc, 1e-6)) < 0.90
        if outline_dup_dist_mm is not None and med_v < 95.0:
            wt = 2.8
        else:
            wt = 1.8 if is_curved else 1.1
        weighted_mm.append((pm, wt))

    # Stitch collinear breaks from pencil grain / anti-aliasing gaps before filtering length.
    joined = _join_nearby_endpoints(weighted_mm, max_gap=1.40, min_cos=0.40, collinear_gap=4.0)

    deduped = _dedup_parallel_strokes(
        joined,
        dup_dist=dup_dist_mm,
        min_keep_len=min_len_mm,
        eye_dup_dist=outline_dup_dist_mm,
    )

    cleaned: list[tuple[np.ndarray, float]] = []
    for pts_mm, wt in deduped:
        sm = _resample_smooth(pts_mm, step=0.5, sigma=0.90)
        simp = _rdp_simplify(sm, epsilon=0.13)
        if len(simp) >= 2 and _poly_arc_mm(simp) >= min_len_mm:
            cleaned.append((simp, wt))

    # 2. Fill large solid areas with parallel hatching.
    if np.any(solid_mask):
        hatch_inset = max(1, int(round(0.45 * px_per_mm)))
        inset_kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * hatch_inset + 1, 2 * hatch_inset + 1))
        hatch_zone = cv2.erode(solid_mask, inset_kern)
        spacing_px = max(6, int(math.ceil(hatch_spacing_mm * px_per_mm)))
        min_run_px = max(6.0, min_len_mm * px_per_mm)
        raw_hatch = _hatch_mask(hatch_zone, angle_deg=hatch_angle_deg, spacing=spacing_px, min_run_px=min_run_px)
        for seg in raw_hatch:
            pts_mm = np.array([[seg[0][0] * w, seg[0][1] * h], [seg[1][0] * w, seg[1][1] * h]], dtype=np.float64) * mm_per_px
            if _poly_arc_mm(pts_mm) >= min_len_mm:
                cleaned.append((pts_mm, 0.9))

    return cleaned


def trace_paths(
    bgr: np.ndarray,
    *,
    max_black: int = 320,
    max_green: int = 160,
    size_mm=None,
) -> tuple[list[list[list[float]]], list[list[list[float]]]]:
    """Trace a pen/ink illustration into normalised (black_polys, green_polys) strokes."""
    layers = trace_inks(bgr, max_black=max_black, max_accent=max_green, size_mm=size_mm)
    return layers['black'], layers['green']


def trace_inks(
    bgr: np.ndarray,
    *,
    max_black: int,
    max_accent: int,
    size_mm=None,
    detail: bool = False,
) -> dict[str, list[list[list[float]]]]:
    """Trace ink masks against one common page scale, including grey and orange in high quality."""
    layers = {color: [] for color in COLORS}
    h, w = bgr.shape[:2]
    if h < 4 or w < 4:
        return layers
    norm = float(max(w, h))

    black_mask, green_mask, val_u8 = _separate_ink_masks(bgr)
    masks = {'black': black_mask, 'green': green_mask}
    if detail:
        cv2 = _cv2()
        hue, saturation, value = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV))
        orange = (hue >= 3) & (hue <= 28) & (saturation >= 78) & (value >= 78)
        gray = (saturation <= 54) & (value >= 118) & (value <= 184) & (green_mask == 0)
        # Antialiased outlines have gray border pixels. Keep gray shading outside that fringe.
        solid_ink = (value < 115) | (green_mask != 0) | orange
        gray &= cv2.dilate(solid_ink.astype(np.uint8), np.ones((5, 5), np.uint8)) == 0
        masks['black'] = np.where(gray | orange, 0, black_mask).astype(np.uint8)
        masks['gray'] = gray.astype(np.uint8) * 255
        masks['orange'] = orange.astype(np.uint8) * 255
    min_speck = max(3, int(round((min(w, h) / 400.0) ** 2 * 3)))
    masks = {color: _despeckle(mask, min_speck) for color, mask in masks.items()}
    union = np.logical_or.reduce([mask > 0 for mask in masks.values()])
    ys, xs = np.where(union)
    if len(xs) == 0:
        return layers

    span_x = max(1, int(xs.max() - xs.min()))
    span_y = max(1, int(ys.max() - ys.min()))
    box = resolve_size(size_mm)
    margin = np.minimum(10.0, box * 0.10)
    drawable = box - margin
    mm_per_px = float(min(drawable[0] / span_x, drawable[1] / span_y))
    px_per_mm = 1.0 / max(mm_per_px, 1e-6)

    def mm_to_norm(pts: np.ndarray) -> list[list[float]]:
        arr = pts / (norm * mm_per_px)
        return [[round(float(np.clip(x, 0.0, 1.0)), 5), round(float(np.clip(y, 0.0, 1.0)), 5)] for x, y in arr]

    def rank_key(pw: tuple[np.ndarray, float]) -> float:
        return pw[1] * math.sqrt(max(_poly_arc_mm(pw[0]), 0.1))

    hatch_angles = {'black': -35.0, 'green': 42.0, 'gray': -26.0, 'orange': 48.0}
    for color, mask in masks.items():
        mask, dots = _trace_ink_dots(mask, mm_per_px) if detail else (mask, [])
        lines = _vectorize_mask(
            mask, val_u8, mm_per_px=mm_per_px, px_per_mm=px_per_mm,
            min_len_mm=2.6 if detail else 3.5,
            dup_dist_mm=1.35 if detail else 2.35,
            outline_dup_dist_mm=(0.65 if detail else 0.95) if color == 'black' else None,
            solid_radius_mm=1.9, hatch_spacing_mm=1.95 if detail else 2.7,
            hatch_angle_deg=hatch_angles[color],
        )
        lines.extend(dots)
        cap = max_black if color == 'black' else max_accent
        lines.sort(key=rank_key, reverse=True)
        layers[color] = _order_strokes_tsp([mm_to_norm(pts) for pts, _ in lines[:max(0, int(cap))]])
    return layers
