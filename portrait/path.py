"""Map the archived plan into a locally taught 136 × 108 mm drawing rectangle."""
import json
from importlib.resources import files
from pathlib import Path
import numpy as np
from .model import LIMITS, TIP, forward, inverse, resolve_tip

COLORS = ('black','green','gray','orange')
SIZE = np.array([136.,108.])
LIFT = 8.
HOME = np.array([0.,0.,1.])


def resolve_size(size_mm=None):
    """Return validated [width_mm, height_mm] drawing area (defaults to 136 x 108 mm)."""
    if size_mm is None:
        return SIZE.copy()
    arr = np.asarray(size_mm, dtype=float)
    if arr.shape != (2,) or not np.isfinite(arr).all() or np.any(arr < 30.0):
        raise ValueError('paper_size must be 2 finite dimensions >= 30 mm (width height)')
    return arr


def infer_grid_size(grid, tip=None):
    """Measure average [width_mm, height_mm] span across a 2x3x3x5 taught joint grid."""
    xyz = forward(np.asarray(grid, dtype=float).reshape(-1, 5), tip=tip).reshape(2, 3, 3, 3)
    w_mm = float(np.linalg.norm(np.diff(xyz, axis=2), axis=-1).mean() * 2.0)
    h_mm = float(np.linalg.norm(np.diff(xyz, axis=1), axis=-1).mean() * 2.0)
    return resolve_size([w_mm, h_mm])


def _strokes_text(strokes_path=None):
    return Path(strokes_path).read_text() if strokes_path else files('portrait').joinpath('strokes.json').read_text()


def strokes_digest(strokes_path=None):
    """SHA-256 of a strokes file. Converted files reuse labels like black-000, so labels alone cannot tell them apart."""
    import hashlib
    return hashlib.sha256(_strokes_text(strokes_path).encode()).hexdigest()


def resolve_layout(scale=None, offset_mm=None):
    """Return (scale, [dx, dy] mm): drawing size as a fraction of the largest fit, and its shift from centre.

    The offset follows the page: +x toward column C3, +y toward row R3 (right and down in the GUI preview).
    """
    s = 1.0 if scale is None else float(scale)
    if not np.isfinite(s) or not 0.1 <= s <= 1.0:
        raise ValueError('scale must be 0.1..1.0 (fraction of the largest drawing that fits the sheet)')
    off = np.zeros(2) if offset_mm is None else np.asarray(offset_mm, dtype=float)
    if off.shape != (2,) or not np.isfinite(off).all():
        raise ValueError('offset must be 2 finite mm values (dx dy)')
    return s, off


def strokes(strokes_path=None, size_mm=None, scale=None, offset_mm=None):
    box = resolve_size(size_mm)
    margin = np.minimum(10.0, box * 0.10)
    raw_text = _strokes_text(strokes_path)
    # Strokes need two points; an empty file (a blank picture) places nothing instead of crashing.
    raw = [s for s in json.loads(raw_text) if len(s.get('points', [])) >= 2]
    if not raw:
        return []
    scale_xy = np.array([1., 1.]) if strokes_path else np.array([.9, 1.])
    paths = [np.array(s['points'], float) * scale_xy for s in raw]
    all_xy = np.concatenate(paths)
    lo, hi = all_xy.min(axis=0), all_xy.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)
    fraction, offset = resolve_layout(scale, offset_mm)
    scale = np.min((box - margin) / span) * fraction
    centre = box / 2 + offset
    placed = [(s['color'], s['label'], ((xy - (lo + hi) / 2) * scale + centre) / box)
              for s, xy in zip(raw, paths)]
    # The taught grid is only measured inside the sheet; extrapolating past it is unverified motion.
    half = span * scale / 2
    overflow = float(np.max(np.r_[half - centre, centre + half - box]))
    if overflow > 1e-6:
        raise ValueError(f'drawing leaves the taught sheet by {overflow:.1f} mm; reduce the scale or the offset')
    return placed


def virtual_grid(mount='gripper', pen_extension_mm=None, mount_angle=90.0, tip=None, size_mm=None):
    box = resolve_size(size_mm)
    active_tip = resolve_tip(mount, pen_extension_mm, mount_angle, tip)
    uvh = np.array([[u,v,h] for h in (0,1) for v in (0,.5,1) for u in (0,.5,1)])
    u,v,h = uvh.T
    if mount == 'gripper' and (tip is None or np.allclose(active_tip, TIP)):
        cx, cy, cz = 285.0, -18.0, -22.0
        seed = np.array([0., -22., 45., 37., 0.])
    elif mount == 'gripper-adapter':
        # Pen parallel to the roll axis: a 90 deg pitch sum stands it upright. Roll -30 at 220 mm
        # keeps >=16 deg of joint margin for 10..40 mm pen extensions.
        cx, cy, cz = 220.0, 0.0, -22.0
        seed = np.array([0., -5., 45., 50., -30.])
    else:
        cx, cy, cz = 260.0, 0.0, 0.0
        roll = ((90.0 - float(mount_angle) + 180.0) % 360.0) - 180.0 if mount == 'pen-holder' else 0.0
        seed = np.array([0., -5., 45., 0., roll])
    target = np.column_stack([cx + (0.5 - v) * box[1], cy + (0.5 - u) * box[0], cz + h * LIFT])
    return inverse(target, np.tile(seed, (18, 1)), tip=active_tip).reshape(2, 3, 3, 5)


def cross_metrics(contact_q, hover_q, tip=None):
    """Return (dz_mm, xy_drift_mm, d_roll_deg, d_pitch_deg) between contact and spacer hover."""
    c_q = np.asarray(contact_q, dtype=float)
    h_q = np.asarray(hover_q, dtype=float)
    xyz = forward(np.stack([c_q, h_q]), tip=tip)
    delta = xyz[1] - xyz[0]
    dz = float(delta[2])
    drift = float(np.linalg.norm(delta[:2]))
    d_roll = float(abs(h_q[4] - c_q[4]))
    d_pitch = float(abs(h_q[1:4].sum() - c_q[1:4].sum()))
    return dz, drift, d_roll, d_pitch


def check_grid(grid, tip=None, size_mm=None, auto_size=False):
    grid = np.asarray(grid,dtype=float)
    if grid.shape!=(2,3,3,5) or not np.isfinite(grid).all():
        raise ValueError('need both heights at all nine grid nodes, with five finite angles each')
    if np.any(grid<LIMITS[:,0]+.5) or np.any(grid>LIMITS[:,1]-.5):
        raise ValueError('taught pose is outside model limits')
    xyz = forward(grid.reshape(-1,5), tip=tip).reshape(2,3,3,3)
    travel = xyz[1]-xyz[0]
    bad_dots = []
    for r in range(3):
        for c in range(3):
            dz = float(travel[r, c, 2])
            drift = float(np.linalg.norm(travel[r, c, :2]))
            if dz < 3.0 or dz > 16.0 or drift > 9.0:
                bad_dots.append(f'R{r+1}C{c+1}(dz={dz:.1f}mm, drift={drift:.1f}mm)')
    if bad_dots:
        raise ValueError(
            f"hover should be directly above contact; re-teach the same dot at both heights [{', '.join(bad_dots)}]"
        )
    box = infer_grid_size(grid, tip=tip) if auto_size else resolve_size(size_mm)
    for axis,expected in [(2,box[0]/2),(1,box[1]/2)]:
        delta=np.diff(xyz,axis=axis)
        span=np.linalg.norm(delta,axis=-1)
        if np.any(abs(span-expected)>expected*.24) or np.max(abs(delta[...,2]))>14:
            raise ValueError('grid spacing or tilt is inconsistent with the template')
    # Reject folded, backwards or transposed grids; sheet front faces up.
    across=np.diff(xyz[0],axis=1)[:-1]
    down=np.diff(xyz[0],axis=0)[:,:-1]
    min_cross = 1000.0 if (not auto_size and np.allclose(box, SIZE)) else (box[0] / 2.0) * (box[1] / 2.0) * 0.27
    if np.any(np.cross(across,down)[...,2]>-min_cross):
        raise ValueError('grid corners out of order; follow the printed row and column labels')
    if np.ptp(grid[...,4])>32 or np.ptp(grid[...,1:4].sum(axis=-1))>40:
        raise ValueError(
            f'keep wrist roll and inclination consistent across the sheet '
            f'(roll spread={np.ptp(grid[...,4]):.1f} deg <=32, pitch spread={np.ptp(grid[...,1:4].sum(axis=-1)):.1f} deg <=40)'
        )
    return grid


def interpolate(grid, uvh):
    u,v,h = np.asarray(uvh).T
    if not np.isfinite(uvh).all() or np.any(uvh<0) or np.any(uvh>1):
        raise ValueError('path leaves the taught volume')
    sx,sy = u*2,v*2
    ix,iy = np.minimum(sx.astype(int),1),np.minimum(sy.astype(int),1)
    fu,fv = sx-ix,sy-iy
    total = np.zeros((len(uvh),grid.shape[-1]))
    for level,wz in [(0,1-h),(1,h)]:
        for row,wy in [(0,1-fv),(1,fv)]:
            for col,wx in [(0,1-fu),(1,fu)]:
                total += grid[level,iy+row,ix+col]*(wz*wy*wx)[:,None]
    return total


def trajectory(selected, grid, air=False, tip=None, size_mm=None, auto_size=False, z_offset_mm=0.0):
    box = infer_grid_size(grid, tip=tip) if auto_size else resolve_size(size_mm)
    grid = check_grid(grid, tip=tip, size_mm=box)
    xyz_grid = forward(grid.reshape(-1, 5), tip=tip).reshape(2, 3, 3, 3)
    if z_offset_mm:
        xyz_grid[..., 2] += float(z_offset_mm)
    pts = [HOME.copy()]; marks = [False]; ids = [-1]
    def segment(end, mark, i):
        start = pts[-1]
        distance = np.linalg.norm((end - start) * [*box, LIFT])
        if distance == 0:
            return  # a repeated point would only add an idle controller tick
        count = max(1, int(np.ceil(distance / 2.5)))
        pts.extend(np.linspace(start, end, count + 1)[1:]); marks.extend([mark] * count); ids.extend([i] * count)
    low = 1.0 if air else 0.
    for i, (_, _, xy) in enumerate(selected):
        segment(np.r_[xy[0], 1.], False, i)
        segment(np.r_[xy[0], low], False, i)
        for point in xy[1:]:
            segment(np.r_[point, low], not air, i)
        segment(np.r_[xy[-1], 1.], False, i)
    segment(HOME, False, -1)
    uvh = np.asarray(pts)
    q = inverse(interpolate(xyz_grid, uvh), interpolate(grid, uvh), tip=tip)
    marks = np.array(marks)
    # Pen-up: under gravity the shoulder and elbow lag about a degree while the light wrist reaches
    # its goal at once, and with the nib far below the wrist that turn alone slid the pencil 2-5 mm
    # along the page, leaving a tail at every stroke end. Keep the wrist at its contact angle until
    # the hover point, so the first motion off the paper is upward. (Solving pan/shoulder/elbow for
    # an exactly vertical lift was worse: it needs larger shoulder moves, and a lagging shoulder
    # then slides the nib before it rises.)
    h = uvh[:, 2]
    for k in np.flatnonzero(marks[:-1] & ~marks[1:]) + 1:
        j = k
        while j < len(q) and 0 < h[j] < 1 and h[j] > h[j - 1]:
            q[j, 3] = q[k - 1, 3]
            j += 1
    if len(q) > 1 and np.max(abs(np.diff(q, axis=0))) > 12:
        raise ValueError('discontinuous joint solution; re-teach the grid')
    return q, uvh, marks, np.array(ids)


def build_quick_grid(c_r1c1, h_r1c1, c_r1c3, c_r3c1, c_r3c3, *, tip=None, size_mm=None, auto_size=False, dz_mm=None):
    """Build a 2x3x3x5 calibration grid from 4 corner contacts (plus optional spacer hover or dz_mm lift)."""
    if h_r1c1 is None:
        dz = float(8.0 if dz_mm is None else dz_mm)
        if dz < 3.0 or dz > 16.0:
            raise ValueError(f'lift height must be 3..16 mm (got {dz:.1f} mm)')
    else:
        dz, drift, _, _ = cross_metrics(c_r1c1, h_r1c1, tip=tip)
        if dz < 3.0 or dz > 16.0 or drift > 9.0:
            raise ValueError(f'hover should be directly above contact; R1C1 dz={dz:.1f}mm, drift={drift:.1f}mm')
    corners_q = np.array([c_r1c1, c_r1c3, c_r3c1, c_r3c3], dtype=float)
    p00, p02, p20, p22 = forward(corners_q, tip=tip)
    targets = np.empty((2, 3, 3, 3), dtype=float)
    seeds = np.empty((2, 3, 3, 5), dtype=float)
    q00, q02, q20, q22 = corners_q
    for r, v in enumerate((0.0, 0.5, 1.0)):
        for c, u in enumerate((0.0, 0.5, 1.0)):
            w00, w02, w20, w22 = (1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v
            p_uv = w00 * p00 + w02 * p02 + w20 * p20 + w22 * p22
            q_uv = w00 * q00 + w02 * q02 + w20 * q20 + w22 * q22
            targets[0, r, c] = p_uv
            targets[1, r, c] = p_uv + np.array([0.0, 0.0, dz])
            seeds[0, r, c] = q_uv
            seeds[1, r, c] = q_uv
    grid = inverse(targets.reshape(-1, 3), seeds.reshape(-1, 5), tip=tip).reshape(2, 3, 3, 5)
    check_grid(grid, tip=tip, size_mm=size_mm, auto_size=auto_size)
    return grid


def order_robot_corners(corners_xy_mm):
    """Order 4 robot-frame XY corners as [R1C1 (far-left), R1C3 (far-right), R3C1 (near-left), R3C3 (near-right)]."""
    pts = np.asarray(corners_xy_mm, dtype=float).reshape(4, 2)
    ctr = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - ctr[1], pts[:, 0] - ctr[0])
    cyc = pts[np.argsort(ang)]
    # Pick the cyclic edge farthest in +X away from the robot base
    edge_x = [0.5 * (cyc[i, 0] + cyc[(i + 1) % 4, 0]) for i in range(4)]
    far_i = int(np.argmax(edge_x))
    a, b = cyc[far_i], cyc[(far_i + 1) % 4]
    c_adj_b, c_adj_a = cyc[(far_i + 2) % 4], cyc[(far_i + 3) % 4]
    if a[1] >= b[1]:
        r1c1, r1c3, r3c1, r3c3 = a, b, c_adj_a, c_adj_b
    else:
        r1c1, r1c3, r3c1, r3c3 = b, a, c_adj_b, c_adj_a
    across = r1c3 - r1c1
    down = r3c1 - r1c1
    if across[0] * down[1] - across[1] * down[0] > 0:
        raise ValueError('detected corners could not be ordered into a front-facing sheet')
    return np.array([r1c1, r1c3, r3c1, r3c3], dtype=float)


def corners_from_cam_to_grid(
    corners_xy_mm,
    z_plane_abc,
    dz_mm: float,
    seed_q,
    *,
    margin_mm: float = 12.0,
    tip=None,
):
    """Build a 2x3x3x5 drawing grid inset cleanly inside 4 detected robot-XY paper corners."""
    r1c1, r1c3, r3c1, r3c3 = order_robot_corners(corners_xy_mm)
    u_vec = (r1c3 - r1c1) + (r3c3 - r3c1)
    v_vec = (r3c1 - r1c1) + (r3c3 - r1c3)
    span_u = 0.5 * (np.linalg.norm(r1c3 - r1c1) + np.linalg.norm(r3c3 - r3c1))
    span_v = 0.5 * (np.linalg.norm(r3c1 - r1c1) + np.linalg.norm(r3c3 - r1c3))
    u_dir = u_vec / max(np.linalg.norm(u_vec), 1e-9)
    v_dir = v_vec / max(np.linalg.norm(v_vec), 1e-9)
    mx = min(float(margin_mm), max(0.0, (span_u - 35.0) / 2.0))
    my = min(float(margin_mm), max(0.0, (span_v - 35.0) / 2.0))

    p00 = r1c1 + mx * u_dir + my * v_dir
    p02 = r1c3 - mx * u_dir + my * v_dir
    p20 = r3c1 + mx * u_dir - my * v_dir
    p22 = r3c3 - mx * u_dir - my * v_dir

    a, b, c = [float(x) for x in z_plane_abc]
    targets = np.empty((2, 3, 3, 3), dtype=float)
    for r, v in enumerate((0.0, 0.5, 1.0)):
        for col, u in enumerate((0.0, 0.5, 1.0)):
            xy = (1 - u) * (1 - v) * p00 + u * (1 - v) * p02 + (1 - u) * v * p20 + u * v * p22
            z = a * xy[0] + b * xy[1] + c
            targets[0, r, col] = [xy[0], xy[1], z]
            targets[1, r, col] = [xy[0], xy[1], z + float(dz_mm)]
    seeds = np.tile(np.asarray(seed_q, dtype=float), (18, 1))
    grid = inverse(targets.reshape(-1, 3), seeds, tip=tip).reshape(2, 3, 3, 5)
    check_grid(grid, tip=tip, auto_size=True)
    return grid, infer_grid_size(grid, tip=tip)


def selection(color, start, count, swatch=False, strokes_path=None, size_mm=None, scale=None, offset_mm=None):
    if color not in COLORS: raise ValueError('unknown marker')
    if swatch:
        return [(color,'registration dash',np.array([[.46,.50],[.54,.50]]))]
    stage=[s for s in strokes(strokes_path, size_mm=size_mm, scale=scale, offset_mm=offset_mm) if s[0]==color]
    if start<0 or count<1 or start+count>len(stage):
        raise ValueError(f'{color} has {len(stage)} strokes; start is zero-based and count must fit')
    return stage[start:start+count]
