"""EHSV style: edge detection on HSV brightness and circular hue, vectorized for the arm."""

from __future__ import annotations

import math

import numpy as np

from .cartoon import detect_face_any_size, subject_mask
from .convert import (
    _chaikin_smooth,
    _cv2,
    _dedup_parallel_strokes,
    _hatch_mask,
    _join_nearby_endpoints,
    _order_strokes_tsp,
    _poly_arc_mm,
    _pro_foreground_and_regions,
    _prune_skeleton_spurs,
    _rdp_simplify,
    _resample_smooth,
    _trace_raw_skeleton_chains,
    _zhang_suen_thin,
    colour_features,
)
from .path import resolve_size


def _nms_4dir(mag: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Non-maximum suppression along the gradient normal angle `theta` (radians)."""
    h, w = mag.shape
    if h < 3 or w < 3:
        return np.zeros_like(mag)
    ang = np.degrees(theta) % 180.0
    c = mag[1:-1, 1:-1]
    a = ang[1:-1, 1:-1]

    n_e = mag[1:-1, 2:]
    n_w = mag[1:-1, :-2]
    n_n = mag[:-2, 1:-1]
    n_s = mag[2:, 1:-1]
    n_ne = mag[:-2, 2:]
    n_sw = mag[2:, :-2]
    n_nw = mag[:-2, :-2]
    n_se = mag[2:, 2:]

    dir0 = (a < 22.5) | (a >= 157.5)
    dir45 = (a >= 22.5) & (a < 67.5)
    dir90 = (a >= 67.5) & (a < 112.5)
    # 112.5-157.5 degrees (the 135 direction) is the remaining case: the last branch below.

    p1 = np.where(dir0, n_e, np.where(dir45, n_ne, np.where(dir90, n_n, n_nw)))
    p2 = np.where(dir0, n_w, np.where(dir45, n_sw, np.where(dir90, n_s, n_se)))

    keep = (c >= p1) & (c >= p2) & (c > 0.0)
    out = np.zeros_like(mag)
    out[1:-1, 1:-1] = np.where(keep, c, 0.0)
    return out


def _hysteresis(nms: np.ndarray, low: float, high: float) -> np.ndarray:
    """Keep strong edges (>= high) and weak edges (>= low) 8-connected to strong ones."""
    cv2 = _cv2()
    strong = nms >= high
    if not np.any(strong):
        return np.zeros(nms.shape, dtype=np.uint8)
    weak = (nms >= low).astype(np.uint8)
    num, labels = cv2.connectedComponents(weak, connectivity=8)
    if num <= 1:
        return np.zeros(nms.shape, dtype=np.uint8)
    strong_labels = np.unique(labels[strong])
    strong_labels = strong_labels[strong_labels > 0]
    if len(strong_labels) == 0:
        return np.zeros(nms.shape, dtype=np.uint8)
    return np.isin(labels, strong_labels).astype(np.uint8) * 255


def hsv_edge_field(
    bgr: np.ndarray,
    *,
    bilateral_d: int = 7,
    sigma_color: float = 30.0,
    sigma_space: float = 30.0,
    blur_sigma: float = 0.85,
    chroma_weight: float = 0.85,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute combined HSV edge magnitude (after NMS) and raw magnitude.

    Converts smoothed BGR to HSV, encodes hue on the unit circle scaled by saturation
    (S*cos H, S*sin H) so red hues across 0/180 stay continuous, and merges gradients
    of V and (S*cos H, S*sin H) via the Di Zenzo multi-channel structure tensor,
    followed by non-maximum suppression.
    """
    cv2 = _cv2()
    smooth = cv2.bilateralFilter(bgr, d=bilateral_d, sigmaColor=sigma_color, sigmaSpace=sigma_space)
    hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV)
    h_u8, s_u8, v_u8 = cv2.split(hsv)

    v_f = v_u8.astype(np.float32)
    angle = h_u8.astype(np.float32) * (np.pi / 90.0)
    s_f = s_u8.astype(np.float32)
    cx = s_f * np.cos(angle)
    cy = s_f * np.sin(angle)

    if blur_sigma > 0.0:
        v_f = cv2.GaussianBlur(v_f, (0, 0), sigmaX=blur_sigma)
        c_sigma = max(blur_sigma, 1.0)
        cx = cv2.GaussianBlur(cx, (0, 0), sigmaX=c_sigma)
        cy = cv2.GaussianBlur(cy, (0, 0), sigmaX=c_sigma)

    # * 0.25 scales 3x3 Sobel roughly to per-pixel step amplitude.
    gx_v = cv2.Sobel(v_f, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy_v = cv2.Sobel(v_f, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    gx_c1 = cv2.Sobel(cx, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy_c1 = cv2.Sobel(cx, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    gx_c2 = cv2.Sobel(cy, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy_c2 = cv2.Sobel(cy, cv2.CV_32F, 0, 1, ksize=3) * 0.25

    w2 = chroma_weight * chroma_weight
    gxx = gx_v * gx_v + w2 * (gx_c1 * gx_c1 + gx_c2 * gx_c2)
    gyy = gy_v * gy_v + w2 * (gy_c1 * gy_c1 + gy_c2 * gy_c2)
    gxy = gx_v * gy_v + w2 * (gx_c1 * gy_c1 + gx_c2 * gy_c2)

    diff = gxx - gyy
    disc = np.sqrt(diff * diff + 4.0 * gxy * gxy)
    mag = np.sqrt(np.maximum(0.0, 0.5 * (gxx + gyy + disc)))
    theta = 0.5 * np.arctan2(2.0 * gxy, diff)

    nms = _nms_4dir(mag, theta)
    return nms, mag


def _refine_subject_mask(bgr: np.ndarray, fg: np.ndarray, face) -> np.ndarray:
    """Recover split shoulders (e.g. open shirt dividing a blazer) and studio hair/shoulder edges."""
    cv2 = _cv2()
    h, w = fg.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    uv = face.uv(np.stack([xx, yy], axis=-1))
    u, v = uv[..., 0], uv[..., 1]
    nose_u = face.uv(face.nose)[0]
    u0 = float(np.clip(-0.9 * nose_u, -0.45, 0.45))
    chin_v = float((face.uv(face.mouth_a)[1] + face.uv(face.mouth_b)[1]) / 2.0) + 0.62

    out = fg.copy()
    feat = colour_features(cv2.bilateralFilter(bgr, d=7, sigmaColor=30, sigmaSpace=30)).astype(np.float32)

    # On uniform studio backgrounds (low border variance), _pro_foreground_and_regions captures hair & shoulders cleanly.
    upper_h = max(20, int(h * 0.60))
    top_std = float(feat[:10, :].reshape(-1, 3).std(axis=0).mean())
    side_pts = np.concatenate([feat[:upper_h, :10].reshape(-1, 3), feat[:upper_h, -10:].reshape(-1, 3)])
    side_std = float(side_pts.std(axis=0).mean())
    if top_std < 8.0 and side_std < 8.0:
        fg_pro, _, _ = _pro_foreground_and_regions(bgr)
        envelope = (
            ((((u - u0 * 0.5) / 2.1) ** 2 + ((v + 0.1) / 2.3) ** 2) < 1.0)
            | (v > chin_v)
        )
        out = cv2.bitwise_or(out, cv2.bitwise_and(fg_pro, envelope.astype(np.uint8) * 255))

    torso_cone = (v > chin_v + 0.20) & (np.abs(u - u0) < 2.8)
    fg_torso = (out > 0) & torso_cone & (v > chin_v + 0.40)
    if np.count_nonzero(fg_torso) >= 200:
        torso_feats = feat[fg_torso]
        # Darkest quartile represents the jacket/blazer rather than a lighter shirt.
        dark_cut = np.percentile(torso_feats[:, 0], 20)
        garment = torso_feats[torso_feats[:, 0] <= dark_cut + 12.0]
        if len(garment) >= 60:
            proto = np.median(garment, axis=0)
            dist = np.linalg.norm(feat - proto, axis=2)
            cand = (torso_cone & (dist < 26.0) & (out == 0)).astype(np.uint8) * 255
            cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
            cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
            num, labels, stats, _ = cv2.connectedComponentsWithStats(cand)
            for cid in range(1, num):
                if stats[cid, cv2.CC_STAT_AREA] >= w * h * 0.015:
                    out[labels == cid] = 255

    if np.any(out != fg):
        cnts, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, 255, cv2.FILLED)
    return out


def _face_regions(fg: np.ndarray, face) -> dict[str, np.ndarray]:
    """Build facial feature masks in the face-frame coordinate system."""
    h, w = fg.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    uv = face.uv(np.stack([xx, yy], axis=-1))
    u, v = uv[..., 0], uv[..., 1]
    nose_u = face.uv(face.nose)[0]
    u0 = float(np.clip(-0.9 * nose_u, -0.45, 0.45))
    mouth_v = 0.5 * float(face.uv(face.mouth_a)[1] + face.uv(face.mouth_b)[1])
    chin_v = mouth_v + 0.62

    fg_b = fg > 0
    # Tight eye/brow and lip bands so under-eye bags and chin creases use the smoother broad pass
    eye_glasses = (fg_b & (np.abs(u - u0 * 0.5) < 1.12) & (v > -0.34) & (v < 0.13)).astype(np.uint8) * 255
    mouth = (fg_b & (np.abs(u - u0) < 0.56) & (v > mouth_v - 0.16) & (v < mouth_v + 0.14)).astype(np.uint8) * 255
    nose = (fg_b & (np.abs(u - u0) < 0.36) & (v > 0.14) & (v < mouth_v - 0.16)).astype(np.uint8) * 255
    face_roi = (fg_b & ((((u - u0) / 1.18) ** 2 + ((v - 0.45) / 1.38) ** 2) < 1.0)).astype(np.uint8) * 255
    hair = (fg_b & (v < chin_v - 0.05) & (face_roi == 0)).astype(np.uint8) * 255
    body = (fg_b & (v >= chin_v - 0.05) & (face_roi == 0)).astype(np.uint8) * 255
    return {
        'eye_glasses': eye_glasses,
        'mouth': mouth,
        'nose': nose,
        'face': face_roi,
        'hair': hair,
        'body': body,
    }


def _keep_broad_regions(mask: np.ndarray, min_area_px: float) -> np.ndarray:
    cv2 = _cv2()
    n_cc, lbls, st, _ = cv2.connectedComponentsWithStats(mask)
    out = np.zeros_like(mask)
    for cid in range(1, n_cc):
        if st[cid, cv2.CC_STAT_AREA] >= min_area_px:
            out[lbls == cid] = 255
    return out


def ehsv_portrait_paths(
    bgr: np.ndarray,
    *,
    max_black: int = 240,
    size_mm=None,
    face=None,
    detail: bool = False,
) -> tuple[list[list[list[float]]], list[list[list[float]]]]:
    """Convert BGR portrait image into clean single-colour ('black') arm-ready stroke polylines."""
    cv2 = _cv2()
    h, w = bgr.shape[:2]
    norm = float(max(w, h))

    if face is None:
        face = detect_face_any_size(bgr)
    if face is not None:
        fg = subject_mask(bgr, face).astype(np.uint8) * 255
        fg = _refine_subject_mask(bgr, fg, face)
        regions = _face_regions(fg, face)
    else:
        fg, _, regions = _pro_foreground_and_regions(bgr)
        regions['nose'] = np.zeros_like(fg)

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

    nms_detail, _ = hsv_edge_field(
        bgr,
        bilateral_d=7,
        sigma_color=26.0,
        sigma_space=26.0,
        blur_sigma=max(0.68, 0.15 * px_per_mm),
        chroma_weight=0.85,
    )
    nms_broad, _ = hsv_edge_field(
        bgr,
        bilateral_d=9,
        sigma_color=44.0,
        sigma_space=44.0,
        blur_sigma=max(1.05, 0.26 * px_per_mm),
        chroma_weight=0.90,
    )

    feature_roi = cv2.bitwise_or(
        cv2.bitwise_or(regions['eye_glasses'], regions['mouth']),
        regions['nose'],
    )
    face_hair_roi = cv2.bitwise_or(regions['face'], regions['hair'])

    fg_vals = nms_broad[(fg > 0) & (nms_broad > 2.0)]
    feat_vals = nms_detail[(feature_roi > 0) & (nms_detail > 2.0)]
    if len(fg_vals) == 0 and len(feat_vals) == 0:
        return [], []

    broad_percentile = 64 if detail else 72
    broad_high = max(10.5 if detail else 12.0, min(22.0, float(np.percentile(fg_vals, broad_percentile)))) if len(fg_vals) else 15.0
    broad_low = max(6.5, 0.45 * broad_high)

    feat_percentile = 65 if detail else 74
    feat_high = max(12.5 if detail else 14.0, min(24.0, float(np.percentile(feat_vals, feat_percentile)))) if len(feat_vals) else 16.0
    feat_low = max(6.8, 0.44 * feat_high)

    # Suppress internal hair curls and dark-fabric texture while keeping outer contours crisp
    hair_eroded = cv2.erode(regions['hair'], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    body_eroded = cv2.erode(regions['body'], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    smooth_v = cv2.cvtColor(cv2.bilateralFilter(bgr, d=9, sigmaColor=44, sigmaSpace=44), cv2.COLOR_BGR2HSV)[:, :, 2]
    dark_interior = ((hair_eroded > 0) | (body_eroded > 0)) & (smooth_v < 55)

    nms_broad_clean = nms_broad.copy()
    nms_broad_clean[hair_eroded > 0] *= 0.60
    nms_broad_clean[dark_interior] *= 0.55

    edges_broad = _hysteresis(nms_broad_clean, low=broad_low, high=broad_high)
    edges_feat = _hysteresis(nms_detail, low=feat_low, high=feat_high)

    fg_dil = cv2.dilate(fg, np.ones((5, 5), np.uint8))
    lines_feat = cv2.bitwise_and(edges_feat, feature_roi)
    lines_other = cv2.bitwise_and(edges_broad, cv2.bitwise_and(fg_dil, cv2.bitwise_not(feature_roi)))

    bot_fg_y = int(fg_ys.max())
    fg_boundary = cv2.morphologyEx(fg, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    fg_boundary[max(0, bot_fg_y - 10) :, :] = 0
    fg_boundary[:4, :] = 0
    fg_boundary[:, :4] = 0
    fg_boundary[:, -4:] = 0

    existing = cv2.bitwise_or(lines_feat, lines_other)
    has_near = cv2.dilate(existing, np.ones((9, 9), np.uint8))
    silhouette = cv2.bitwise_and(fg_boundary, cv2.bitwise_not(has_near))

    combined = cv2.bitwise_or(existing, silhouette)
    non_feat = cv2.bitwise_and(combined, cv2.bitwise_not(feature_roi))
    non_feat = cv2.morphologyEx(non_feat, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    combined = cv2.bitwise_or(lines_feat, non_feat)
    combined = cv2.bitwise_and(combined, fg_dil)

    if not np.any(combined):
        return [], []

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
        hits_feat = sum(
            1 for px, py in pts_px
            if feature_roi[min(h - 1, max(0, py)), min(w - 1, max(0, px))] > 0
        )
        hits_face = sum(
            1 for px, py in pts_px
            if face_hair_roi[min(h - 1, max(0, py)), min(w - 1, max(0, px))] > 0
        )
        if hits_feat * 3 >= len(pts_px):
            return 3.0
        if hits_face * 2 >= len(pts_px):
            return 1.8
        return 1.0

    weighted_mm: list[tuple[np.ndarray, float]] = []
    for ch in raw_chains:
        pm_raw = px_to_mm(ch)
        wt = priority_of(pm_raw)
        pm = _chaikin_smooth(pm_raw, iterations=1 if wt >= 2.5 else 2)
        if _poly_arc_mm(pm) >= 0.80:
            weighted_mm.append((pm, wt))

    joined = _join_nearby_endpoints(weighted_mm, max_gap=1.65, min_cos=0.25, collinear_gap=3.5)
    deduped = _dedup_parallel_strokes(joined, dup_dist=1.05, min_keep_len=4.05, eye_dup_dist=0.55)

    cleaned_black: list[tuple[np.ndarray, float]] = []
    for pts_mm, wt in deduped:
        if wt >= 2.5:
            sm = _resample_smooth(pts_mm, step=0.35, sigma=0.45)
            simp = _rdp_simplify(sm, epsilon=0.09)
        else:
            sm = _resample_smooth(pts_mm, step=0.5, sigma=1.10)
            simp = _rdp_simplify(sm, epsilon=0.18)
        if len(simp) >= 2 and _poly_arc_mm(simp) >= 4.05:
            cleaned_black.append((simp, wt))

    # Sparse single-colour black hatching (>= 2.7 mm apart, >= 4.3 mm long) in deep dark hair/jacket zones.
    hatch_polys: list[list[list[float]]] = []
    if face is not None:
        med_k = max(9, int(round(2.4 * px_per_mm)) | 1)
        broad_v = cv2.medianBlur(smooth_v, med_k)
        erode_k = max(5, int(round(1.0 * px_per_mm)) | 1)
        erode_kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_k, erode_k))
        guard = cv2.dilate(cv2.bitwise_or(feature_roi, regions['face']), np.ones((11, 11), np.uint8))

        face_vals = broad_v[regions['face'] > 0]
        skin_hi = float(np.percentile(face_vals, 80)) if len(face_vals) > 50 else 180.0
        body_cut = min(98.0, max(78.0, skin_hi - 60.0))

        dark_hair = ((broad_v < 55) & (regions['hair'] > 0)).astype(np.uint8) * 255
        dark_hair = cv2.subtract(cv2.erode(dark_hair, erode_kern), guard)
        dark_hair = _keep_broad_regions(dark_hair, min_area_px=24.0 * (px_per_mm ** 2))

        dark_body = ((broad_v < body_cut) & (regions['body'] > 0)).astype(np.uint8) * 255
        dark_body = cv2.subtract(cv2.erode(dark_body, erode_kern), guard)
        dark_body = _keep_broad_regions(dark_body, min_area_px=28.0 * (px_per_mm ** 2))

        spacing_px = max(8, int(math.ceil((2.25 if detail else 2.75) * px_per_mm)))
        min_hatch_px = max(12.0, 4.30 * px_per_mm)

        for mask_h, angle in ((dark_hair, 32.0), (dark_body, -38.0)):
            for seg in _hatch_mask(mask_h, angle_deg=angle, spacing=spacing_px, min_run_px=min_hatch_px):
                p0 = [round(float(seg[0][0] * w / norm), 5), round(float(seg[0][1] * h / norm), 5)]
                p1 = [round(float(seg[1][0] * w / norm), 5), round(float(seg[1][1] * h / norm), 5)]
                if _poly_arc_mm(np.asarray([p0, p1], dtype=np.float64) * (norm * mm_per_px)) >= 4.20:
                    hatch_polys.append([p0, p1])

    cleaned_black.sort(key=lambda pw: pw[1] * math.sqrt(_poly_arc_mm(pw[0])), reverse=True)
    hatch_allowance = min(125 if detail else 85, len(hatch_polys))
    contour_budget = max(max_black - hatch_allowance, int(max_black * 0.65))
    kept_black_mm = [pts for pts, _ in cleaned_black[:contour_budget]]
    contour_norm = [mm_to_norm(pts) for pts in kept_black_mm]

    hatch_budget = max(0, max_black - len(contour_norm))
    hatch_polys.sort(key=lambda p: math.hypot(p[1][0] - p[0][0], p[1][1] - p[0][1]), reverse=True)
    all_polys = contour_norm + hatch_polys[:hatch_budget]

    black_polys = _order_strokes_tsp(all_polys)
    return black_polys, []
