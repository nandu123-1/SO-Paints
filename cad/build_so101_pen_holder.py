"""Parametric FreeCAD build for SO-101 wrist-roll quick-swap pen holder & printable M8 thumbscrew."""

from __future__ import annotations

from datetime import date
import math
from pathlib import Path
import zipfile

import FreeCAD as App
import Mesh
import MeshPart
import Part


# ---------------------------------------------------------------------------
# Parametric Design Constants (mm) — verified against SO-101 USD wrist geometry
# ---------------------------------------------------------------------------
# Wrist-roll horn interface (STS3215 20 mm circular horn, 4x M3 on 14 mm BCD)
HORN_RECESS_DIA = 20.6
HORN_RECESS_DEPTH = 1.4
HORN_CENTER_HOLE_DIA = 6.5
HORN_BOLT_OFFSET = 4.95  # +/-4.95 mm -> 14.0 mm BCD
HORN_BOLT_HOLE_DIA = 3.2
HORN_CBORE_DIA = 6.0
HORN_FLANGE_THICK = 3.4  # Solid clamping web above horn pocket (Z = 1.4..4.8 mm)
NECK_DIA = 24.4          # Clears wrist_roll_pitch min radius (12.93 / 14.33 / 15.08 mm)
NECK_HEIGHT = 6.5

# U-saddle bracket with open tool bay for straight-on hex key access to all 4 horn screws
CHEEK_THICK = 4.4
INNER_BAY_HALF_W = 9.8   # 19.6 mm clear window tangent to Ø19.6 mm internal collar bore
OUTER_HALF_W = INNER_BAY_HALF_W + CHEEK_THICK  # 14.2 mm -> 28.4 mm width
BODY_HEIGHT = 28.0       # Y in [-14.0, +14.0] mm
BODY_CORNER_R = 2.2
FLARE_Z0 = 6.2
FLARE_Z1 = 13.0
CHEEK_Z1 = 34.0          # Sleeve centerline height (gives 18.6 mm Z headroom above screw seats)

# Vertical pen/marker sleeve (axis along Y, center at X=0, Z=34.0 mm)
SLEEVE_CENTER_Z = 34.0
SLEEVE_OD = 22.0
SLEEVE_ID = 12.8         # Accepts pencils (~7.5 mm), fineliners (8-10.5 mm), markers (~12 mm)
SLEEVE_HEIGHT = 30.0     # Y in [-15.0, +15.0] mm
VGROOVE_DEPTH = 1.8      # Self-centering rear V-notch at -Z inner bore wall

# Front thumbscrew boss + coarse printable ISO M8 x 1.5 mm thread
BOSS_OD = 16.0
BOSS_END_Z = 50.5        # Protrudes 5.5 mm past front wall of Ø22 mm sleeve (Z=45.0)
THREAD_PITCH = 1.5
FEMALE_MAJOR_DIA = 8.45  # +0.55 mm total clearance over 7.90 mm printed bolt
FEMALE_MINOR_DIA = 6.85
MALE_MAJOR_DIA = 7.90
MALE_MINOR_DIA = 6.30
BOLT_THREAD_LEN = 16.5
KNOB_DIA = 20.0
KNOB_HEIGHT = 7.5


def _make_trapezoidal_thread_cutter(
    pitch: float,
    length: float,
    d_major: float,
    d_minor: float,
    *,
    internal: bool,
) -> Part.Shape:
    """Build a swept solid helical thread prism (no self-intersecting edges)."""
    r_maj = d_major / 2.0
    r_min = d_minor / 2.0
    # Keep profile axial base strictly < pitch so adjacent helix loops never collide
    half_base = pitch * 0.43
    half_crest = pitch * 0.14
    if internal:
        # Profile protrudes outward into female wall to be boolean-cut from boss cylinder
        r_in = r_min - 0.35
        r_out = r_maj
        pts = [
            App.Vector(r_in, 0.0, -half_base),
            App.Vector(r_out, 0.0, -half_crest),
            App.Vector(r_out, 0.0, half_crest),
            App.Vector(r_in, 0.0, half_base),
            App.Vector(r_in, 0.0, -half_base),
        ]
    else:
        # Profile protrudes outward from minor-diameter core cylinder
        r_in = r_min - 0.30
        r_out = r_maj
        pts = [
            App.Vector(r_in, 0.0, -half_base),
            App.Vector(r_out, 0.0, -half_crest),
            App.Vector(r_out, 0.0, half_crest),
            App.Vector(r_in, 0.0, half_base),
            App.Vector(r_in, 0.0, -half_base),
        ]
    wire = Part.makePolygon(pts)
    helix = Part.makeHelix(pitch, length, r_min)
    pipe = helix.makePipeShell([wire], True, True)
    return pipe


def _make_8seg_rounded_rect_wire(hw: float, hh: float, r: float, z: float) -> Part.Wire:
    """Create an 8-edge CCW rounded-rectangle wire in the XY plane at height z."""
    s = math.sqrt(0.5)
    pts = [
        App.Vector(hw, -(hh - r), z),
        App.Vector(hw, hh - r, z),
        App.Vector(hw - r + r * s, hh - r + r * s, z),
        App.Vector(hw - r, hh, z),
        App.Vector(-(hw - r), hh, z),
        App.Vector(-(hw - r + r * s), hh - r + r * s, z),
        App.Vector(-hw, hh - r, z),
        App.Vector(-hw, -(hh - r), z),
        App.Vector(-(hw - r + r * s), -(hh - r + r * s), z),
        App.Vector(-(hw - r), -hh, z),
        App.Vector(hw - r, -hh, z),
        App.Vector(hw - r + r * s, -(hh - r + r * s), z),
    ]
    edges = [
        Part.makeLine(pts[0], pts[1]),
        Part.Arc(pts[1], pts[2], pts[3]).toShape(),
        Part.makeLine(pts[3], pts[4]),
        Part.Arc(pts[4], pts[5], pts[6]).toShape(),
        Part.makeLine(pts[6], pts[7]),
        Part.Arc(pts[7], pts[8], pts[9]).toShape(),
        Part.makeLine(pts[9], pts[10]),
        Part.Arc(pts[10], pts[11], pts[0]).toShape(),
    ]
    return Part.Wire(edges)


def _make_8seg_circle_wire(radius: float, z: float) -> Part.Wire:
    """Create an 8-arc CCW circle wire in the XY plane aligned 1-to-1 with _make_8seg_rounded_rect_wire."""
    edges = []
    for k in range(8):
        a0 = math.radians(-22.5 + 45.0 * k)
        a1 = math.radians(-22.5 + 45.0 * (k + 1))
        am = 0.5 * (a0 + a1)
        p0 = App.Vector(radius * math.cos(a0), radius * math.sin(a0), z)
        pm = App.Vector(radius * math.cos(am), radius * math.sin(am), z)
        p1 = App.Vector(radius * math.cos(a1), radius * math.sin(a1), z)
        edges.append(Part.Arc(p0, pm, p1).toShape())
    return Part.Wire(edges)


def build_pen_holder_body() -> Part.Shape:
    """Build main SO-101 wrist-roll horn pen/marker holder with U-saddle and threaded boss."""
    z_vec = App.Vector(0, 0, 1)
    y_vec = App.Vector(0, 1, 0)
    origin = App.Vector(0, 0, 0)

    # 1. Clearance neck cylinder sitting flush on wrist_roll horn (Z=0..6.5 mm strictly within r=12.2 mm)
    neck = Part.makeCylinder(NECK_DIA / 2.0, NECK_HEIGHT, origin, z_vec)

    # 2. Smooth 8-segment loft flare from Ø24.4 mm neck (Z=6.2) to 28.4x28.0 mm U-saddle footprint (Z=13.0)
    w_bot = _make_8seg_circle_wire(NECK_DIA / 2.0, FLARE_Z0)
    w_top = _make_8seg_rounded_rect_wire(OUTER_HALF_W, BODY_HEIGHT / 2.0, BODY_CORNER_R, FLARE_Z1)
    neck_flare = Part.makeLoft([w_bot, w_top], True, True)

    # 3. Upper U-saddle solid extruded from the exact same rounded stadium wire up to SLEEVE_CENTER_Z
    upper_face = Part.Face(_make_8seg_rounded_rect_wire(OUTER_HALF_W, BODY_HEIGHT / 2.0, BODY_CORNER_R, FLARE_Z1))
    upper_block = upper_face.extrude(App.Vector(0.0, 0.0, CHEEK_Z1 - FLARE_Z1))
    upper_top_edges = [
        e for e in upper_block.Edges
        if abs(e.CenterOfMass.z - CHEEK_Z1) < 1e-4
    ]
    if upper_top_edges:
        upper_block = upper_block.makeChamfer(1.4, upper_top_edges)

    # 4. Vertical Pen/Marker Sleeve along Y axis centered at (0, Y, SLEEVE_CENTER_Z)
    sleeve_base = Part.makeCylinder(
        SLEEVE_OD / 2.0, SLEEVE_HEIGHT, App.Vector(0.0, -SLEEVE_HEIGHT / 2.0, SLEEVE_CENTER_Z), y_vec
    )
    sleeve_rims = [
        e for e in sleeve_base.Edges
        if abs(abs(e.CenterOfMass.y) - SLEEVE_HEIGHT / 2.0) < 1e-4
    ]
    if sleeve_rims:
        sleeve_base = sleeve_base.makeChamfer(0.9, sleeve_rims)

    # 5. Front Threaded Boss extending along +Z from sleeve face
    boss = Part.makeCylinder(
        BOSS_OD / 2.0,
        BOSS_END_Z - SLEEVE_CENTER_Z,
        App.Vector(0.0, 0.0, SLEEVE_CENTER_Z),
        z_vec,
    )
    boss_front_edges = [
        e for e in boss.Edges
        if abs(e.CenterOfMass.z - BOSS_END_Z) < 1e-4
    ]
    if boss_front_edges:
        boss = boss.makeChamfer(0.9, boss_front_edges)

    # Fuse positive structural shells together cleanly
    body = neck.multiFuse([neck_flare, upper_block, sleeve_base, boss]).removeSplitter()

    # Cutouts:
    # A) Unbroken Ø19.6 mm internal collar pocket (Z = 4.4..14.0) keeps 2.4 mm 360-deg hoop in clearance neck
    collar_pocket = Part.makeCylinder(
        INNER_BAY_HALF_W, 10.0, App.Vector(0.0, 0.0, 4.4), z_vec
    )
    # B) Open Y-axis tool access window above the clearance collar (Z = 7.2 mm up into sleeve wall)
    tool_clear_box = Part.makeBox(
        INNER_BAY_HALF_W * 2.0,
        BODY_HEIGHT + 4.0,
        SLEEVE_CENTER_Z - SLEEVE_OD / 2.0 + 0.5 - 7.2,
        App.Vector(-INNER_BAY_HALF_W, -(BODY_HEIGHT + 4.0) / 2.0, 7.2),
    )

    # C) Horn locating pocket on Z=0 face (Ø20.6 x 1.4 mm) + center boss bore (Ø6.5 mm)
    horn_pocket = Part.makeCylinder(HORN_RECESS_DIA / 2.0, HORN_RECESS_DEPTH + 0.5, App.Vector(0, 0, -0.5), z_vec)
    center_hole = Part.makeCylinder(HORN_CENTER_HOLE_DIA / 2.0, NECK_HEIGHT + 2.0, App.Vector(0, 0, -0.5), z_vec)
    cuts = [collar_pocket, tool_clear_box, horn_pocket, center_hole]

    # D) 4 x Horn Bolt Holes on 14 mm BCD (+/-4.95, +/-4.95) through Z = 1.4..4.4 mm web
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            hx, hy = sx * HORN_BOLT_OFFSET, sy * HORN_BOLT_OFFSET
            cuts.append(Part.makeCylinder(HORN_BOLT_HOLE_DIA / 2.0, NECK_HEIGHT + 2.0, App.Vector(hx, hy, -0.5), z_vec))

    # D) Vertical Pen Bore (Ø12.8 mm) + Rear 90-deg Self-Centering V-Groove
    pen_bore = Part.makeCylinder(
        SLEEVE_ID / 2.0,
        SLEEVE_HEIGHT + 2.0,
        App.Vector(0.0, -(SLEEVE_HEIGHT + 2.0) / 2.0, SLEEVE_CENTER_Z),
        y_vec,
    )
    cuts.append(pen_bore)

    # V-groove back apex sits at Z = SLEEVE_CENTER_Z - SLEEVE_ID/2 - VGROOVE_DEPTH
    vg_r = SLEEVE_ID / 2.0 + VGROOVE_DEPTH
    vg_half = 3.6  # 90 deg corner spanning X in [-3.6, 3.6] into sleeve bore
    vg_wire = Part.makePolygon([
        App.Vector(-vg_half, -(SLEEVE_HEIGHT + 2.0) / 2.0, SLEEVE_CENTER_Z - SLEEVE_ID / 2.0 + 1.0),
        App.Vector(0.0, -(SLEEVE_HEIGHT + 2.0) / 2.0, SLEEVE_CENTER_Z - vg_r),
        App.Vector(vg_half, -(SLEEVE_HEIGHT + 2.0) / 2.0, SLEEVE_CENTER_Z - SLEEVE_ID / 2.0 + 1.0),
        App.Vector(-vg_half, -(SLEEVE_HEIGHT + 2.0) / 2.0, SLEEVE_CENTER_Z - SLEEVE_ID / 2.0 + 1.0),
    ])
    v_groove = Part.Face(vg_wire).extrude(App.Vector(0.0, SLEEVE_HEIGHT + 2.0, 0.0))
    cuts.append(v_groove)

    # E) Radial Female M8 x 1.5 Thread through Boss into Pen Bore
    thread_start_z = SLEEVE_CENTER_Z + SLEEVE_ID / 2.0 - 1.5
    thread_len = BOSS_END_Z - thread_start_z + 2.0
    boss_pilot = Part.makeCylinder(
        FEMALE_MINOR_DIA / 2.0,
        thread_len,
        App.Vector(0.0, 0.0, thread_start_z),
        z_vec,
    )

    thread_coil = _make_trapezoidal_thread_cutter(
        THREAD_PITCH, thread_len, FEMALE_MAJOR_DIA, FEMALE_MINOR_DIA, internal=True
    )
    thread_coil.translate(App.Vector(0.0, 0.0, thread_start_z))
    # The helix goes first: cut after the pilot hole, OCC returns the solid unchanged.
    cuts.append(thread_coil)
    cuts.append(boss_pilot)

    # Lead-in countersink chamfer cone at outer mouth of M8 boss
    lead_cone = Part.makeCone(
        FEMALE_MINOR_DIA / 2.0 - 0.2,
        FEMALE_MAJOR_DIA / 2.0 + 0.6,
        1.4,
        App.Vector(0.0, 0.0, BOSS_END_Z - 1.3),
        z_vec,
    )
    cuts.append(lead_cone)

    for c in cuts:
        body = body.cut(c)

    return body.removeSplitter()


def build_thumbscrew_m8() -> Part.Shape:
    """Build printable M8 x 1.5 knurled thumbscrew bolt matching the screenshot knob."""
    z_vec = App.Vector(0, 0, 1)
    knob = Part.makeCylinder(KNOB_DIA / 2.0, KNOB_HEIGHT, App.Vector(0, 0, 0), z_vec)
    knob_edges = [e for e in knob.Edges if abs(e.CenterOfMass.z) < 1e-4 or abs(e.CenterOfMass.z - KNOB_HEIGHT) < 1e-4]
    if knob_edges:
        knob = knob.makeChamfer(0.8, knob_edges)

    # Offset start angle by 15 deg so flute boolean never hits cylinder seam at 0 deg
    for k in range(12):
        ang = 2.0 * math.pi * (k + 0.5) / 12.0
        fx = (KNOB_DIA / 2.0 + 0.6) * math.cos(ang)
        fy = (KNOB_DIA / 2.0 + 0.6) * math.sin(ang)
        knob = knob.cut(Part.makeCylinder(1.75, KNOB_HEIGHT + 2.0, App.Vector(fx, fy, -1.0), z_vec))

    collar_len = 2.0
    z_thread0 = KNOB_HEIGHT + collar_len
    z_tip = z_thread0 + BOLT_THREAD_LEN
    r_min = MALE_MINOR_DIA / 2.0

    # Primitive core assembly avoids revolve axial degeneracy and seam conflicts
    collar = Part.makeCylinder(5.0, collar_len + 0.5, App.Vector(0, 0, KNOB_HEIGHT - 0.5), z_vec)
    shaft_core = Part.makeCylinder(r_min, BOLT_THREAD_LEN + 0.5, App.Vector(0, 0, z_thread0 - 0.5), z_vec)
    nose_taper = Part.makeCone(r_min, 2.7, 0.8, App.Vector(0, 0, z_tip), z_vec)
    nose_cyl = Part.makeCylinder(2.7, 1.8, App.Vector(0, 0, z_tip + 0.8), z_vec)
    nose_chamfer = Part.makeCone(2.7, 1.5, 1.0, App.Vector(0, 0, z_tip + 2.6), z_vec)
    core = collar.multiFuse([shaft_core, nose_taper, nose_cyl, nose_chamfer])

    thread = _make_trapezoidal_thread_cutter(
        THREAD_PITCH, BOLT_THREAD_LEN - 2.2, MALE_MAJOR_DIA, MALE_MINOR_DIA, internal=False
    )
    thread.rotate(App.Vector(0, 0, 0), z_vec, 17.0)
    thread.translate(App.Vector(0.0, 0.0, z_thread0 + 0.5))

    bolt = knob.fuse(core).fuse(thread)
    return bolt


def _mesh_object_xml(object_id: int, name: str, mesh: Mesh.Mesh) -> str:
    """Format a FreeCAD Mesh.Mesh as a 3MF Core <object> element."""
    pts, tris = mesh.Topology
    v_lines = [f'     <vertex x="{p.x:.6f}" y="{p.y:.6f}" z="{p.z:.6f}" />' for p in pts]
    t_lines = [f'     <triangle v1="{a}" v2="{b}" v3="{c}" />' for a, b, c in tris]
    return "\n".join([
        f'  <object id="{object_id}" name="{name}" type="model">',
        "   <mesh>",
        "    <vertices>",
        *v_lines,
        "    </vertices>",
        "    <triangles>",
        *t_lines,
        "    </triangles>",
        "   </mesh>",
        "  </object>",
    ])


def write_print_plate_3mf(
    out_path: Path,
    items: list[tuple[str, Mesh.Mesh, tuple[float, float, float]]],
    thumbnail_path: Path | None = None,
) -> None:
    """Write a universal 3MF Core print plate containing distinct named objects flat on Z=0."""
    obj_xml = []
    build_xml = []
    for idx, (name, mesh, (tx, ty, tz)) in enumerate(items, start=1):
        obj_xml.append(_mesh_object_xml(idx, name, mesh))
        build_xml.append(f'  <item objectid="{idx}" transform="1 0 0 0 1 0 0 0 1 {tx:.3f} {ty:.3f} {tz:.3f}" />')

    model_xml = "\n".join([
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">',
        ' <metadata name="Title">SO-101 Quick-Swap Pen Holder Print Plate</metadata>',
        ' <metadata name="Designer">FreeCAD (SO101_PenHolder)</metadata>',
        f' <metadata name="CreationDate">{date.today().isoformat()}</metadata>',
        ' <metadata name="Description">SO-101 wrist_roll pen holder body (upright sleeve, touch-bed supports under horn neck) + printable M8x1.5 thumbscrew (no supports).</metadata>',
        " <resources>",
        *obj_xml,
        " </resources>",
        " <build>",
        *build_xml,
        " </build>",
        "</model>",
    ])

    has_thumb = thumbnail_path is not None and thumbnail_path.is_file()
    rels_lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">',
        ' <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel" />',
    ]
    ct_lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">',
        ' <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
        ' <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>',
    ]
    if has_thumb:
        rels_lines.append(' <Relationship Target="/Metadata/thumbnail.png" Id="rel1" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/thumbnail" />')
        ct_lines.append(' <Default Extension="png" ContentType="image/png"/>')
    rels_lines.append("</Relationships>")
    ct_lines.append("</Types>")

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "\n".join(ct_lines))
        zf.writestr("_rels/.rels", "\n".join(rels_lines))
        zf.writestr("3D/3dmodel.model", model_xml)
        if has_thumb:
            zf.write(thumbnail_path, "Metadata/thumbnail.png")


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)

    doc = App.newDocument("SO101_PenHolder")
    holder_shape = build_pen_holder_body()
    screw_shape = build_thumbscrew_m8()

    for name, shp in [("SO101_PenHolder_Body", holder_shape), ("SO101_Thumbscrew_M8", screw_shape)]:
        if not shp.isValid() or len(shp.Solids) != 1:
            raise RuntimeError(f"{name} invalid B-Rep solid: valid={shp.isValid()} solids={len(shp.Solids)}")
        print(f"{name}: valid={shp.isValid()}, solids={len(shp.Solids)}, volume={shp.Volume:.1f} mm^3, bbox=({shp.BoundBox.XLength:.1f}x{shp.BoundBox.YLength:.1f}x{shp.BoundBox.ZLength:.1f} mm)")

    holder_obj = doc.addObject("Part::Feature", "SO101_PenHolder_Body")
    holder_obj.Shape = holder_shape

    # Position thumbscrew threaded partially into front boss for assembled preview in document
    screw_assembled = screw_shape.copy()
    # Rotate bolt (+Z pointing inward along -Z toward pen center from Z=59 mm)
    screw_assembled.rotate(App.Vector(0, 0, 0), App.Vector(0, 1, 0), 180.0)
    screw_assembled.translate(App.Vector(0.0, 0.0, BOSS_END_Z + 12.0))

    screw_obj = doc.addObject("Part::Feature", "SO101_Thumbscrew_M8")
    screw_obj.Shape = screw_assembled
    doc.recompute()

    fcstd_path = out_dir / "SO101_PenHolder.FCStd"
    doc.saveAs(str(fcstd_path))

    # Export individual STEP & high-res watertight STL files for printing and inspection
    holder_shape.exportStep(str(out_dir / "SO101_PenHolder_Body.step"))
    screw_shape.exportStep(str(out_dir / "SO101_Thumbscrew_M8.step"))
    Part.Compound([holder_shape, screw_assembled]).exportStep(str(out_dir / "SO101_PenHolder_Assembly.step"))

    # Orient holder STL in ideal zero-support FDM print posture: Pen Sleeve Axis vertical (+Z up on bed!)
    # That puts flat Y=-15mm sleeve face on Z=0 build plate? No, keep original coords OR provide BOTH print-oriented STLs?
    # Let's export Body with sleeve flat end down cleanly rotated so Z=0 is build plate! Wait: let's check both!
    for fname, shp in [
        ("SO101_PenHolder_Body.stl", holder_shape),
        ("SO101_Thumbscrew_M8.stl", screw_shape),
        ("SO101_PenHolder_Assembled.stl", Part.Compound([holder_shape, screw_assembled])),
    ]:
        mesh = MeshPart.meshFromShape(Shape=shp, LinearDeflection=0.05, AngularDeflection=0.12, Relative=False)
        mesh.write(str(out_dir / fname))
        print(f"Wrote {fname}: facets={mesh.CountFacets}, watertight={mesh.isSolid()}")

    # Orient Body STL flat on build plate (sleeve vertical, Z=0 rim down) for minimal overhang
    holder_print = holder_shape.copy()
    holder_print.rotate(App.Vector(0, 0, 0), App.Vector(1, 0, 0), -90.0)
    holder_print.translate(App.Vector(0, 0, -holder_print.BoundBox.ZMin))
    mesh_p = MeshPart.meshFromShape(Shape=holder_print, LinearDeflection=0.05, AngularDeflection=0.12, Relative=False)
    mesh_p.write(str(out_dir / "SO101_PenHolder_Body_PrintOrientation.stl"))
    print(f"Wrote SO101_PenHolder_Body_PrintOrientation.stl: facets={mesh_p.CountFacets}, watertight={mesh_p.isSolid()}")

    # Export print-ready 3MF build plate with both parts flat on Z=0 and spaced 13.8 mm apart
    holder_plate = holder_print.copy()
    hb = holder_plate.BoundBox
    holder_plate.translate(App.Vector(-0.5 * (hb.XMin + hb.XMax), -0.5 * (hb.YMin + hb.YMax), -hb.ZMin))
    mesh_holder_plate = MeshPart.meshFromShape(
        Shape=holder_plate, LinearDeflection=0.05, AngularDeflection=0.12, Relative=False
    )

    screw_plate = screw_shape.copy()
    sb = screw_plate.BoundBox
    screw_plate.translate(App.Vector(-0.5 * (sb.XMin + sb.XMax), -0.5 * (sb.YMin + sb.YMax), -sb.ZMin))
    mesh_screw_plate = MeshPart.meshFromShape(
        Shape=screw_plate, LinearDeflection=0.05, AngularDeflection=0.12, Relative=False
    )

    threemf_path = out_dir / "SO101_PenHolder_PrintPlate.3mf"
    write_print_plate_3mf(
        threemf_path,
        [
            ("SO101_PenHolder_Body", mesh_holder_plate, (-17.0, 0.0, 0.0)),
            ("SO101_Thumbscrew_M8", mesh_screw_plate, (21.0, 0.0, 0.0)),
        ],
        thumbnail_path=out_dir / "pen_holder_preview.png",
    )
    print(
        f"Wrote {threemf_path.name}: body_solid={mesh_holder_plate.isSolid()}, "
        f"screw_solid={mesh_screw_plate.isSolid()}, size={threemf_path.stat().st_size} bytes"
    )
    print("Saved FreeCAD document:", fcstd_path)


if __name__ == "__main__":
    main()
