"""Parametric FreeCAD build for an SO-101 gripper pen/pencil adapter.

The adapter slides over the fixed jaw finger like a sock, then the moving jaw closes into a
matching pocket, so the gripper itself holds it in one repeatable pose. A side sleeve carries the
pen parallel to the fingers on the +Y side, where the gripper motor and jaws leave room for the
pen body above the adapter. An M8 thumbscrew (shared with the wrist pen holder) presses the pen
into a V-groove, which centres pencils (~7.5 mm) up to broad markers (~12 mm).

Run with FreeCAD's interpreter from the repository root:

    freecadcmd cad/build_so101_gripper_pen_adapter.py

The jaw pockets are cut from the upstream SO-101 meshes. Clone TheRobotStudio/SO-ARM100 into
out/so_arm100 or set SO101_ASSETS to its Simulation/SO101/assets folder. All coordinates are mm in
the URDF gripper_link frame, which is also the wrist_roll frame of portrait.model, so the nominal
nib position printed at the end can be passed straight to --tip.
"""

from __future__ import annotations

import math
import os
import struct
import sys
from pathlib import Path

import numpy as np

import FreeCAD as App
import MeshPart
import Part

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_so101_pen_holder import (  # noqa: E402
    FEMALE_MAJOR_DIA,
    FEMALE_MINOR_DIA,
    THREAD_PITCH,
    _make_trapezoidal_thread_cutter,
    build_thumbscrew_m8,
    write_print_plate_3mf,
)


# ---------------------------------------------------------------------------
# Parametric design constants (mm, gripper_link frame: fingers point along -Z,
# the moving jaw closes along -X, the pen sits on the +Y side)
# ---------------------------------------------------------------------------
# Jaw interface
CLAMP_ANGLE_DEG = -2.0   # Gripper joint angle the moving-jaw pocket is cut at (0 = 23.5 mm finger gap)
FIXED_CLEARANCE = 0.30   # Sock clearance around the fixed finger (slides on by hand)
MOVING_CLEARANCE = 0.15  # Pocket clearance around the moving finger (servo squeeze closes it)
SOCK_WALL = 2.4
FLOOR_THICK = 2.4        # Below the fixed finger tip; drawing force seats the tip on it
BLOCK_TOP_Z = -58.0      # Stays below the wider upper jaw (moving jaw is +/-21.5 mm wide at Z=-40)
BRIDGE_X = (-14.0, 14.5)
BRIDGE_HALF_Y = 11.5     # Moving finger is +/-9.2 mm wide here, so 2.3 mm pocket side walls
SLICE_STEP = 2.5

# Pen sleeve (axis parallel to the fingers). Y=34 leaves >=10 mm radial room past the gripper
# motor and both jaws above the adapter, i.e. ~4 mm around a 12 mm marker body.
SLEEVE_X = 0.0
SLEEVE_Y = 34.0
SLEEVE_OD = 20.0
SLEEVE_ID = 12.8
SLEEVE_TOP_Z = -55.0
VGROOVE_DEPTH = 1.8      # Self-centring notch on the inner (-Y) bore wall
ARM_HALF_X = 7.0
ARM_TOP_Z = -62.0

# Thumbscrew boss on the outer (+Y) side of the sleeve, axis along +Y
BOSS_OD = 16.0
BOSS_PROTRUDE = 5.5      # Past the sleeve outer wall
BOSS_Z = -81.0


def _assets_dir() -> Path:
    env = os.environ.get("SO101_ASSETS")
    root = Path(__file__).resolve().parents[1]
    path = Path(env) if env else root / "out/so_arm100/Simulation/SO101/assets"
    if not (path / "wrist_roll_follower_so101_v1.stl").is_file():
        raise SystemExit(
            f"SO-101 meshes not found in {path}. Clone https://github.com/TheRobotStudio/SO-ARM100 "
            "into out/so_arm100 or set SO101_ASSETS."
        )
    return path


def _read_stl(path: Path) -> np.ndarray:
    data = path.read_bytes()
    if data[:5] == b"solid" and b"facet" in data[:300]:
        verts = [
            [float(v) for v in line.split()[1:]]
            for line in data.decode().splitlines()
            if line.strip().startswith("vertex")
        ]
        return np.array(verts, float).reshape(-1, 3, 3)
    count = struct.unpack("<I", data[80:84])[0]
    rec = np.frombuffer(data[84:84 + count * 50], dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
    return rec["v"].reshape(-1, 3, 3).astype(float)


def _rot(rpy) -> np.ndarray:
    r, p, y = rpy
    rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    return rz @ ry @ rx


def _place(tris, xyz, rpy):
    return tris @ _rot(rpy).T + np.asarray(xyz)


def load_jaws(assets: Path, gripper_deg: float):
    """Fixed and moving jaw triangles in the gripper_link frame (mm), from so101_new_calib.urdf."""
    fixed = _place(_read_stl(assets / "wrist_roll_follower_so101_v1.stl"),
                   [0.0, -0.000218214, 0.000949706], [-math.pi, 0.0, 0.0])
    moving = _place(_read_stl(assets / "moving_jaw_so101_v1.stl"), [0.0, 0.0, 0.0189], [0.0, 0.0, 0.0])
    moving = moving @ _rot([0.0, 0.0, math.radians(gripper_deg)]).T
    moving = _place(moving, [0.0202, 0.0188, -0.0234], [1.5708, 0.0, 0.0])
    motor = _place(_read_stl(assets / "sts3215_03a_v1.stl"), [0.0077, 0.0001, -0.0234], [-1.5708, 0.0, 0.0])
    return fixed * 1000.0, moving * 1000.0, motor * 1000.0


def _section(tris: np.ndarray, z: float) -> np.ndarray:
    d = tris[:, :, 2] - z
    hit = (d.min(axis=1) < 0) & (d.max(axis=1) > 0)
    pts = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        da, db = d[hit, a], d[hit, b]
        cross = da * db < 0
        s = (da[cross] / (da[cross] - db[cross]))[:, None]
        pa, pb = tris[hit][cross, a], tris[hit][cross, b]
        pts.append(pa + s * (pb - pa))
    return np.concatenate(pts)[:, :2] if pts else np.empty((0, 2))


def _hull(pts: np.ndarray) -> np.ndarray:
    pts = sorted(map(tuple, np.round(pts, 4)))
    if len(pts) < 3:
        raise ValueError("degenerate jaw section")

    def half(seq):
        out = []
        for p in seq:
            while len(out) >= 2 and (out[-1][0] - out[-2][0]) * (p[1] - out[-2][1]) - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0]) <= 0:
                out.pop()
            out.append(p)
        return out[:-1]

    return np.array(half(pts) + half(pts[::-1]))


def _ring(pts: np.ndarray, grow: float, n: int = 240) -> np.ndarray:
    """Convex section grown by `grow` (exact Minkowski sum with a disc), resampled to n points.

    Points are spaced evenly along the perimeter from the +X axis crossing, so consecutive lofted
    rings correspond and long, thin hulls keep their short ends (fixed-angle rays clipped those).
    """
    disc = grow * np.c_[np.cos(np.linspace(0, 2 * math.pi, 24, endpoint=False)),
                        np.sin(np.linspace(0, 2 * math.pi, 24, endpoint=False))]
    hull = _hull((pts[:, None, :] + disc[None, :, :]).reshape(-1, 2) if grow > 0 else pts)
    centre = hull.mean(axis=0)
    # Rotate the vertex list to start on the edge crossed by the +X ray from the centre.
    ang = np.arctan2(hull[:, 1] - centre[1], hull[:, 0] - centre[0]) % (2 * math.pi)
    hull = np.roll(hull, -int(np.argmin(ang)), axis=0)
    closed = np.vstack([hull, hull[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cum = np.r_[0.0, np.cumsum(seg)]
    targets = np.linspace(0.0, cum[-1], n, endpoint=False)
    idx = np.clip(np.searchsorted(cum, targets, side="right") - 1, 0, len(seg) - 1)
    frac = ((targets - cum[idx]) / np.maximum(seg[idx], 1e-12))[:, None]
    ring = closed[idx] + frac * (closed[idx + 1] - closed[idx])
    # Chords between samples sit inside the hull by at most spacing^2/(8*grow); push them back out.
    spacing = cum[-1] / n
    sag = spacing ** 2 / (8.0 * grow) if grow > 0 else 0.0
    out = ring - centre
    return centre + out * (1.0 + sag / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9))


def _loft(rings_by_z) -> Part.Shape:
    wires = []
    for z, ring in rings_by_z:
        pts = [App.Vector(float(x), float(y), float(z)) for x, y in ring]
        wires.append(Part.makePolygon(pts + [pts[0]]))
    solid = Part.makeLoft(wires, True, True)
    if not solid.isValid() or solid.Volume <= 0:
        raise RuntimeError("jaw loft failed")
    return solid


def _finger_tip_z(tris: np.ndarray) -> float:
    return float(tris[:, :, 2].min())


def build_adapter(assets: Path):
    fixed, moving, _ = load_jaws(assets, CLAMP_ANGLE_DEG)
    tip_z = _finger_tip_z(fixed)
    floor_z = tip_z - FIXED_CLEARANCE - FLOOR_THICK
    core_bottom = tip_z - FIXED_CLEARANCE
    # Sections stop 1.5 mm short of the rounded tip; the last ring is carried down to the floor.
    z_levels = list(np.arange(-50.0, tip_z + 1.5, -SLICE_STEP)) + [tip_z + 1.5]

    def rings(tris, grow, levels, open_x=0.0):
        out = []
        verts = tris.reshape(-1, 3)
        for z in levels:
            # Hull everything within one slice step either side: the jaw faces carry grip ridges
            # between slices that a single section would miss and the ruled loft would cut through.
            band = verts[abs(verts[:, 2] - z) <= SLICE_STEP][:, :2]
            sec = np.vstack([_section(tris, z - SLICE_STEP), _section(tris, z), _section(tris, z + SLICE_STEP), band])
            if open_x:
                # Extend toward +X so the moving finger can swing open out of its pocket.
                sec = np.vstack([sec, sec + [open_x, 0.0]])
            out.append((z, _ring(sec, grow)))
        return out

    fixed_core_rings = rings(fixed, FIXED_CLEARANCE, z_levels)
    fixed_core_rings.append((core_bottom, fixed_core_rings[-1][1]))
    fixed_core = _loft(fixed_core_rings)

    outer_levels = [z for z in z_levels if z <= BLOCK_TOP_Z] or [BLOCK_TOP_Z]
    outer_rings = rings(fixed, FIXED_CLEARANCE + SOCK_WALL, [BLOCK_TOP_Z] + [z for z in outer_levels if z < BLOCK_TOP_Z])
    outer_rings.append((floor_z, outer_rings[-1][1]))
    sock = _loft(outer_rings)

    moving_tip = _finger_tip_z(moving)
    moving_levels = list(np.arange(-50.0, moving_tip + 1.0, -SLICE_STEP)) + [moving_tip + 1.0]
    moving_rings = rings(moving, MOVING_CLEARANCE, moving_levels, open_x=40.0)
    moving_rings.append((floor_z - 1.0, moving_rings[-1][1]))
    moving_core = _loft(moving_rings)

    height = BLOCK_TOP_Z - floor_z
    bridge = Part.makeBox(BRIDGE_X[1] - BRIDGE_X[0], 2 * BRIDGE_HALF_Y, height,
                          App.Vector(BRIDGE_X[0], -BRIDGE_HALF_Y, floor_z))
    arm = Part.makeBox(2 * ARM_HALF_X, SLEEVE_Y - BRIDGE_HALF_Y + 1.0, ARM_TOP_Z - floor_z,
                       App.Vector(SLEEVE_X - ARM_HALF_X, BRIDGE_HALF_Y - 1.0, floor_z))
    z_vec = App.Vector(0, 0, 1)
    sleeve = Part.makeCylinder(SLEEVE_OD / 2.0, SLEEVE_TOP_Z - floor_z, App.Vector(SLEEVE_X, SLEEVE_Y, floor_z), z_vec)
    boss_end_y = SLEEVE_Y + SLEEVE_OD / 2.0 + BOSS_PROTRUDE
    y_vec = App.Vector(0, 1, 0)
    boss = Part.makeCylinder(BOSS_OD / 2.0, boss_end_y - SLEEVE_Y, App.Vector(SLEEVE_X, SLEEVE_Y, BOSS_Z), y_vec)

    # Radial female M8 x 1.5 thread from the bore out through the boss (built on +Z, turned to +Y).
    # Cut into the plain sleeve + boss before fusing: on the full loft-heavy body the helical
    # cut fails silently and leaves the hole blank.
    tube = sleeve.fuse(boss)
    thread_start = SLEEVE_ID / 2.0 - 1.5
    thread_len = boss_end_y - SLEEVE_Y - thread_start + 2.0
    # The helix goes first: cut after the pilot hole, OCC returns the solid unchanged.
    female = [
        _make_trapezoidal_thread_cutter(THREAD_PITCH, thread_len, FEMALE_MAJOR_DIA, FEMALE_MINOR_DIA, internal=True)
        .translated(App.Vector(0, 0, thread_start)),
        Part.makeCylinder(FEMALE_MINOR_DIA / 2.0, thread_len, App.Vector(0, 0, thread_start), z_vec),
        Part.makeCone(FEMALE_MINOR_DIA / 2.0 - 0.2, FEMALE_MAJOR_DIA / 2.0 + 0.6, 1.4,
                      App.Vector(0, 0, boss_end_y - SLEEVE_Y - 1.3), z_vec),
    ]
    for cutter in female:
        cutter.rotate(App.Vector(0, 0, 0), App.Vector(1, 0, 0), -90.0)
        cutter.translate(App.Vector(SLEEVE_X, SLEEVE_Y, BOSS_Z))
        tube = tube.cut(cutter)

    body = sock.fuse([bridge, arm, tube])

    cuts = [fixed_core, moving_core]
    cuts.append(Part.makeCylinder(SLEEVE_ID / 2.0, SLEEVE_TOP_Z - floor_z + 2.0,
                                  App.Vector(SLEEVE_X, SLEEVE_Y, floor_z - 1.0), z_vec))
    vg_r = SLEEVE_ID / 2.0 + VGROOVE_DEPTH
    vg_half = 3.6
    y_in = SLEEVE_Y - SLEEVE_ID / 2.0 + 1.0
    vg = Part.makePolygon([
        App.Vector(SLEEVE_X - vg_half, y_in, floor_z - 1.0),
        App.Vector(SLEEVE_X, SLEEVE_Y - vg_r, floor_z - 1.0),
        App.Vector(SLEEVE_X + vg_half, y_in, floor_z - 1.0),
        App.Vector(SLEEVE_X - vg_half, y_in, floor_z - 1.0),
    ])
    cuts.append(Part.Face(vg).extrude(App.Vector(0, 0, SLEEVE_TOP_Z - floor_z + 2.0)))

    for cutter in cuts:
        body = body.cut(cutter)
    # removeSplitter() leaves this loft-heavy solid unorientable; a tolerance fix repairs the
    # occasional bad shell the ruled lofts produce.
    if not body.isValid():
        body = body.copy()
        body.fix(1e-4, 1e-4, 1e-3)
    return body, floor_z


def check_fit(body: Part.Shape, assets: Path) -> dict:
    """Count jaw and motor vertices inside the adapter at the clamp pose and while opening."""
    report = {}
    fixed, _, motor = load_jaws(assets, CLAMP_ANGLE_DEG)
    bb = body.BoundBox
    # Shape.isInside per vertex takes tens of minutes on this solid; ray parity on its mesh takes seconds.
    mesh = MeshPart.meshFromShape(Shape=body, LinearDeflection=0.1, AngularDeflection=0.2, Relative=False)
    points, facets = mesh.Topology
    v = np.array([[p.x, p.y, p.z] for p in points])[np.array(facets)]
    e1, e2 = v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]

    def inside(tris):
        pts = np.unique(tris.reshape(-1, 3).round(3), axis=0)
        near = pts[(pts[:, 0] > bb.XMin - 1) & (pts[:, 0] < bb.XMax + 1) & (pts[:, 1] > bb.YMin - 1)
                   & (pts[:, 1] < bb.YMax + 1) & (pts[:, 2] > bb.ZMin - 1) & (pts[:, 2] < bb.ZMax + 1)]
        # Count crossings of a slightly skewed ray from each point (Moller-Trumbore); odd means inside.
        ray = np.array([1.0, 1e-3, 2e-3])
        h = np.cross(ray, e2)
        a = np.einsum("ij,ij->i", e1, h)
        ok = abs(a) > 1e-12
        f = np.where(ok, 1.0 / np.where(ok, a, 1.0), 0.0)
        count = 0
        for chunk in np.array_split(near, max(1, len(near) // 256)):
            s = chunk[:, None, :] - v[None, :, 0]
            u = f * np.einsum("pij,ij->pi", s, h)
            q = np.cross(s, e1[None])
            w = f * (q @ ray)
            t = f * np.einsum("ij,pij->pi", e2, q)
            hits = ok & (u >= 0) & (w >= 0) & (u + w <= 1) & (t > 1e-6)
            count += int((hits.sum(axis=1) % 2 == 1).sum())
        return count

    report["fixed_jaw"] = inside(fixed)
    report["motor"] = inside(motor)
    for deg in (CLAMP_ANGLE_DEG, 0.0, 10.0, 30.0, 60.0, 100.0):
        report[f"moving_jaw_{deg:+.0f}deg"] = inside(load_jaws(assets, deg)[1])
    return report


def main() -> None:
    assets = _assets_dir()
    out_dir = Path(__file__).resolve().parent
    body, floor_z = build_adapter(assets)
    if not body.isValid() or len(body.Solids) != 1:
        raise RuntimeError(f"adapter invalid: valid={body.isValid()} solids={len(body.Solids)}")
    bb = body.BoundBox
    print(f"SO101_GripperPenAdapter: volume={body.Volume:.0f} mm^3, bbox=({bb.XLength:.1f}x{bb.YLength:.1f}x{bb.ZLength:.1f} mm)")

    fit = check_fit(body, assets)
    print("Jaw interference (vertices inside adapter, want 0):", fit)
    if any(fit.values()):
        raise RuntimeError("adapter intersects the gripper; adjust the clamp parameters")

    screw = build_thumbscrew_m8()
    doc = App.newDocument("SO101_GripperPenAdapter")
    doc.addObject("Part::Feature", "SO101_GripperPenAdapter").Shape = body
    screw_assembled = screw.copy()
    screw_assembled.rotate(App.Vector(0, 0, 0), App.Vector(1, 0, 0), 90.0)  # bolt tip now points -Y into the bore
    screw_assembled.translate(App.Vector(SLEEVE_X, SLEEVE_Y + SLEEVE_OD / 2.0 + BOSS_PROTRUDE + 12.0, BOSS_Z))
    doc.addObject("Part::Feature", "SO101_Thumbscrew_M8").Shape = screw_assembled
    doc.recompute()
    doc.saveAs(str(out_dir / "SO101_GripperPenAdapter.FCStd"))

    body.exportStep(str(out_dir / "SO101_GripperPenAdapter.step"))
    Part.Compound([body, screw_assembled]).exportStep(str(out_dir / "SO101_GripperPenAdapter_Assembly.step"))

    # Print upright: the closed sock floor lies on the bed and every cavity opens upward or sideways.
    printed = body.copy()
    printed.translate(App.Vector(-0.5 * (bb.XMin + bb.XMax), -0.5 * (bb.YMin + bb.YMax), -bb.ZMin))
    mesh = MeshPart.meshFromShape(Shape=printed, LinearDeflection=0.05, AngularDeflection=0.12, Relative=False)
    mesh.write(str(out_dir / "SO101_GripperPenAdapter.stl"))
    print(f"Wrote SO101_GripperPenAdapter.stl: facets={mesh.CountFacets}, watertight={mesh.isSolid()}")

    plate_screw = screw.copy()
    sb = plate_screw.BoundBox
    plate_screw.translate(App.Vector(-0.5 * (sb.XMin + sb.XMax), -0.5 * (sb.YMin + sb.YMax), -sb.ZMin))
    screw_mesh = MeshPart.meshFromShape(Shape=plate_screw, LinearDeflection=0.05, AngularDeflection=0.12, Relative=False)
    write_print_plate_3mf(
        out_dir / "SO101_GripperPenAdapter_PrintPlate.3mf",
        [("SO101_GripperPenAdapter", mesh, (0.0, 0.0, 0.0)),
         ("SO101_Thumbscrew_M8", screw_mesh, (0.5 * printed.BoundBox.XLength + 16.0, 0.0, 0.0))],
    )
    print("Wrote SO101_GripperPenAdapter_PrintPlate.3mf")
    print(f"Nominal nib for a pen sticking E mm out of the sleeve: --tip {SLEEVE_X:g} {SLEEVE_Y:g} {floor_z:.1f}-E "
          "(gripper_link frame; confirm with calibrate-tip)")


if __name__ == "__main__":
    main()
