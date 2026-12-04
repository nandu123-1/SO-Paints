"""Run with Isaac Sim 5.x's python.sh from the portrait checkout.

Keep the pinned SO-101 URDF beside its original assets/ directory.
The report and its per-sample measurements are written under out/isaac.
"""

import argparse
import json
from math import ceil, isfinite
from pathlib import Path
import sys

import numpy as np


JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
# Independent NumPy URDF FK at SO-ARM100 a758567c3978dfeefe282ede0500085a48fe8f78
# agreed with portrait.model.forward to 0.002955 mm (20 random LIMITS poses plus zero).
# URDF degrees = portrait degrees * sign + offset, in JOINTS order.
JOINT_SIGN = np.array([1, 1, 1, 1, 1])
JOINT_OFFSET_DEG = np.zeros(5)
NIB_RADIUS_M = 0.0008  # Matches the MuJoCo sphere.
PAPER_THICKNESS_M = 0.001


def urdf_radians(degrees):
    return np.deg2rad(degrees * JOINT_SIGN + JOINT_OFFSET_DEG)


class IsaacBus:
    """The bus registers used by portrait.hardware.follow, in portrait degrees."""

    def __init__(self, arm, step, stiffness, damping, action_cls=None):
        self._arm = arm
        self._step = step
        self._indices = np.array([arm.get_dof_index(name) for name in JOINTS])
        self._controller = arm.get_articulation_controller()
        self._stiffness = stiffness
        self._damping = damping
        self._action_cls = action_cls

    def read(self, register, motor, normalize=True):
        if motor not in JOINTS:
            raise KeyError(motor)
        if register == "Operating_Mode":
            return 0  # SO-101 position mode.
        if register == "Torque_Enable":
            stiffness, _ = self._controller.get_gains()
            return int(stiffness[self._arm.get_dof_index(motor)] > 0)
        if register == "Present_Position":
            return self.sync_read(register, [motor], normalize)[motor]
        raise KeyError(register)

    def sync_read(self, register, motors, normalize=True, num_retry=0):
        if register != "Present_Position":
            raise KeyError(register)
        # Raw hold() reads and writes use degrees too, with no encoder counts.
        radians = self._arm.get_joint_positions(joint_indices=self._indices)
        degrees = (np.rad2deg(radians) - JOINT_OFFSET_DEG) / JOINT_SIGN
        positions = dict(zip(JOINTS, degrees.tolist()))
        return {motor: positions[motor] for motor in motors}

    def sync_write(self, register, values, normalize=True, num_retry=0):
        if register != "Goal_Position":
            raise KeyError(register)
        slots = [JOINTS.index(motor) for motor in values]
        degrees = np.array(list(values.values()), dtype=float)
        radians = np.deg2rad(degrees * JOINT_SIGN[slots] + JOINT_OFFSET_DEG[slots])
        if hasattr(self._arm, "set_joint_position_targets"):
            self._arm.set_joint_position_targets(radians, joint_indices=self._indices[slots])
        else:
            self._arm.apply_action(self._action_cls(joint_positions=radians, joint_indices=self._indices[slots]))
        self._step()

    def enable_torque(self, motors):
        stiffness, damping = self._controller.get_gains()
        for motor in motors:
            index = self._arm.get_dof_index(motor)
            stiffness[index], damping[index] = self._stiffness, self._damping
        self._controller.set_gains(kps=stiffness, kds=damping)


def load_plan(args):
    report = json.loads(args.report.read_text())
    tip_m = np.asarray(report["tip_mm"], dtype=float) / 1000
    width, depth = np.asarray(report["paper_mm"], dtype=float) / 1000
    with np.load(args.traj) as traj:
        q = traj["joint_degrees"]
        drawing = traj["drawing"].astype(bool)
        stroke = traj["stroke"]
        on_paper = drawing & traj["contact"].astype(bool)
        if not np.any(on_paper):
            raise ValueError("Trajectory has no drawing contacts to locate the paper")
        xyz = traj["tip_mm"][on_paper] / 1000
        uv = traj["paper_mm"][on_paper] / 1000
    # portrait.sim uses a horizontal page. Its page u/v coordinates run along
    # world -Y/-X. Contact samples give the original top plane and page center.
    center_x = float(np.median(xyz[:, 0] + uv[:, 1] - depth / 2))
    center_y = float(np.median(xyz[:, 1] + uv[:, 0] - width / 2))
    top_z = float(np.median(xyz[:, 2]))
    return q, drawing, stroke, tip_m, (center_x, center_y, top_z), (depth, width)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, required=True, help="Pinned so101_new_calib.urdf")
    parser.add_argument("--traj", type=Path, default=Path("out/sim/trajectory.npz"))
    parser.add_argument("--report", type=Path, default=Path("out/sim/report.json"))
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--rate", type=int, default=30, help="Control frequency in Hz")
    parser.add_argument("--mode", choices=("replay", "follow"), default="replay")
    parser.add_argument("--stiffness", type=float, default=80, help="Joint drive Nm/rad")
    parser.add_argument("--damping", type=float, default=1.5, help="Joint drive Nm·s/rad")
    parser.add_argument("--max-force", type=float, default=1.0,
                        help="Joint torque limit in Nm (approx. STS3215 at 5 V, same as portrait simbus)")
    args = parser.parse_args()
    for name in ("rate", "stiffness", "damping", "max_force"):
        value = getattr(args, name)
        if not isfinite(value) or value <= 0:
            parser.error(f"--{name} must be finite and positive")
    if not args.urdf.is_file():
        parser.error(f"URDF not found: {args.urdf}")
    q, drawing, stroke, tip_m, paper_top, paper_size = load_plan(args)
    cx, cy, top_z = paper_top

    # Bootstrap Kit before importing any of its extensions.
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": args.headless})
    try:
        import omni.kit.commands
        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.prims import SingleArticulation, SingleRigidPrim
        from isaacsim.core.utils.extensions import enable_extension
        from isaacsim.core.utils.types import ArticulationAction
        from isaacsim.core.utils.viewports import set_camera_view
        from omni.physx import get_physx_simulation_interface
        from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

        if args.mode == "follow":
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from types import SimpleNamespace
            from unittest.mock import patch
            from portrait import hardware
            from portrait.hardware import follow

        # Match each motor tick exactly, using physics substeps for the nib spring.
        substeps = max(1, ceil(240 / args.rate))
        physics_hz = args.rate * substeps
        dt = 1 / physics_hz
        world = World(stage_units_in_meters=1.0, physics_dt=dt, rendering_dt=1 / args.rate)
        stage = omni.usd.get_context().get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
        physics = world.get_physics_context()
        physics.set_gravity(-9.81)
        # Avoid rounding down when Isaac converts a floating point dt back to Hz.
        scene = PhysxSchema.PhysxSceneAPI.Get(stage, physics.prim_path)
        scene.GetTimeStepsPerSecondAttr().Set(physics_hz)

        enable_extension("isaacsim.asset.importer.urdf")
        app.update()
        try:
            enable_extension("omni.scene.optimizer.core")
            enable_extension("isaacsim.robot.schema")
            app.update()
            from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
            from isaacsim.core.utils.stage import add_reference_to_stage

            usd_dir = Path("out/isaac/urdf_usd")
            usd_dir.mkdir(parents=True, exist_ok=True)
            cfg = URDFImporterConfig()
            cfg.urdf_path = str(args.urdf.resolve())
            cfg.usd_path = str((usd_dir / f"{args.urdf.stem}.usd").resolve())
            cfg.fix_base = True
            cfg.merge_fixed_joints = False
            cfg.allow_self_collision = False
            output_usd = URDFImporter(cfg).import_urdf()
            if not output_usd:
                raise RuntimeError(f"Could not import {args.urdf}; check its relative mesh paths")
            robot_prim = add_reference_to_stage(usd_path=str(output_usd), prim_path="/World/so101")
            vsets = robot_prim.GetVariantSets()
            if vsets.HasVariantSet("Physics"):
                vset = vsets.GetVariantSet("Physics")
                if "physx" in vset.GetVariantNames():
                    vset.SetVariantSelection("physx")
                elif "physics" in vset.GetVariantNames():
                    vset.SetVariantSelection("physics")
            robot_path = str(robot_prim.GetPath())
        except ImportError:
            ok, config = omni.kit.commands.execute("URDFCreateImportConfig")
            if not ok:
                raise RuntimeError("Could not create URDF import config")
            config.fix_base = True
            config.merge_fixed_joints = False
            config.import_inertia_tensor = True
            config.self_collision = False
            config.distance_scale = 1.0
            config.create_physics_scene = False
            ok, robot_path = omni.kit.commands.execute(
                "URDFParseAndImportFile", urdf_path=str(args.urdf.resolve()), import_config=config
            )
            if not ok or not robot_path or not stage.GetPrimAtPath(robot_path):
                raise RuntimeError(f"Could not import {args.urdf}; check its relative mesh paths")
        prims = list(Usd.PrimRange(stage.GetPrimAtPath(robot_path), Usd.TraverseInstanceProxies()))
        roots = [prim for prim in prims if prim.HasAPI(UsdPhysics.ArticulationRootAPI)]
        joints = {prim.GetName(): prim for prim in prims if prim.IsA(UsdPhysics.RevoluteJoint)}
        if len(roots) != 1 or not set((*JOINTS, "gripper")).issubset(joints):
            raise RuntimeError(
                f"Expected one SO-101 articulation and all six revolute joints "
                f"(roots={[str(r.GetPath()) for r in roots]}, joints={sorted(joints)})"
            )
        gripper_path, = UsdPhysics.RevoluteJoint(joints["wrist_roll"]).GetBody1Rel().GetTargets()
        gripper_prim = stage.GetPrimAtPath(gripper_path)
        for name in (*JOINTS, "gripper"):
            drive = UsdPhysics.DriveAPI.Apply(joints[name], "angular")
            drive.CreateTypeAttr("force")
            # USD angular drives use degrees. The articulation API uses radians.
            drive.CreateStiffnessAttr(args.stiffness * np.pi / 180)
            drive.CreateDampingAttr(args.damping * np.pi / 180)
            # Without a torque ceiling the drive never saturates, unlike a real servo.
            drive.CreateMaxForceAttr(args.max_force)
            drive.CreateTargetVelocityAttr(0.0)
            drive.CreateTargetPositionAttr(0.0)

        paper = UsdGeom.Cube.Define(stage, "/World/Paper")
        paper.CreateSizeAttr(1.0)
        paper.AddTranslateOp().Set(Gf.Vec3d(cx, cy, top_z - PAPER_THICKNESS_M / 2))
        paper.AddScaleOp().Set(Gf.Vec3d(*paper_size, PAPER_THICKNESS_M))
        paper.CreateDisplayColorAttr([(0.92, 0.90, 0.83)])
        nib = UsdGeom.Sphere.Define(stage, gripper_path.AppendChild("PortraitNib"))
        nib.CreateRadiusAttr(NIB_RADIUS_M)
        tip_local = Gf.Vec3d(*tip_m.tolist())
        nib.AddTranslateOp().Set(tip_local)
        nib.CreateDisplayColorAttr([(0.08, 0.08, 0.10)])
        # Visual-only pencil/marker gripped in the jaws (no CollisionAPI, zero physics impact)
        cone = UsdGeom.Cone.Define(stage, gripper_path.AppendChild("PencilTip"))
        cone.CreateAxisAttr("Z")
        cone.CreateRadiusAttr(0.0048)
        cone.CreateHeightAttr(0.016)
        cone.AddTranslateOp().Set(Gf.Vec3d(tip_m[0], tip_m[1], tip_m[2] + 0.008))
        cone.AddRotateXOp().Set(180.0)
        cone.CreateDisplayColorAttr([(0.14, 0.14, 0.16)])
        pencil = UsdGeom.Cylinder.Define(stage, gripper_path.AppendChild("PencilBody"))
        pencil.CreateAxisAttr("Z")
        pencil.CreateRadiusAttr(0.0052)
        pencil.CreateHeightAttr(0.135)
        pencil.AddTranslateOp().Set(Gf.Vec3d(tip_m[0], tip_m[1], tip_m[2] + 0.016 + 0.0675))
        pencil.CreateDisplayColorAttr([(0.86, 0.18, 0.20)])
        for shape in (paper, nib):
            UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
            collision = PhysxSchema.PhysxCollisionAPI.Apply(shape.GetPrim())
            collision.CreateContactOffsetAttr(0.001)
            collision.CreateRestOffsetAttr(0.0)

        # As in portrait.sim, the page interacts with the nib alone.
        mesh_colliders = [
            prim.GetPath() for prim in prims if prim.HasAPI(UsdPhysics.CollisionAPI)
        ]
        UsdPhysics.FilteredPairsAPI.Apply(paper.GetPrim()).CreateFilteredPairsRel().SetTargets(
            mesh_colliders
        )
        material = UsdShade.Material.Define(stage, "/World/PaperMaterial")
        friction = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        friction.CreateStaticFrictionAttr(0.4)
        friction.CreateDynamicFrictionAttr(0.3)
        compliant = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
        compliant.CreateCompliantContactStiffnessAttr(3000.0)  # N/m
        compliant.CreateCompliantContactDampingAttr(8.0)  # N·s/m
        UsdShade.MaterialBindingAPI.Apply(paper.GetPrim()).Bind(material, materialPurpose="physics")
        PhysxSchema.PhysxContactReportAPI.Apply(gripper_prim).CreateThresholdAttr(0.0)
        if not args.headless:
            UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(500.0)
            set_camera_view(eye=[0.42, 0.36, 0.34], target=[0.22, -0.02, -0.01])

        ink_curves = UsdGeom.BasisCurves.Define(stage, "/World/InkStrokes")
        ink_curves.CreateTypeAttr(UsdGeom.Tokens.linear)
        ink_curves.CreateWrapAttr(UsdGeom.Tokens.nonperiodic)
        ink_curves.CreateDisplayColorAttr([(0.05, 0.05, 0.07)])
        ink_curves.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        ink_curves.CreateWidthsAttr([0.0018])
        ink_polylines = []
        ink_last_stroke = None
        ink_last_xy = None

        arm = world.scene.add(SingleArticulation(str(roots[0].GetPath()), name="arm"))
        wrist = SingleRigidPrim(str(gripper_path), name="nib_link", reset_xform_properties=False)
        world.reset()
        wrist.initialize(world.physics_sim_view)
        arm_indices = np.array([arm.get_dof_index(name) for name in JOINTS])
        start = urdf_radians(q[0])
        # Seed at the trajectory's initial hover. The drives handle all subsequent motion.
        arm.set_joint_positions(start, joint_indices=arm_indices)
        arm.set_joint_velocities(np.zeros_like(start), joint_indices=arm_indices)
        if hasattr(arm, "set_joint_position_targets"):
            arm.set_joint_position_targets(start, joint_indices=arm_indices)
        else:
            arm.apply_action(ArticulationAction(joint_positions=start, joint_indices=arm_indices))

        pair = {nib.GetPath(), paper.GetPath()}
        impulse_z = 0.0
        peak_force = 0.0

        def on_contact(headers, contacts):
            nonlocal impulse_z
            for header in headers:
                if not header.num_contact_data:
                    continue
                colliders = {PhysicsSchemaTools.intToSdfPath(c) for c in (header.collider0, header.collider1)}
                if colliders != pair:
                    continue
                stop = header.contact_data_offset + header.num_contact_data
                for index in range(header.contact_data_offset, stop):
                    # Project the normal impulse onto the upward paper normal.
                    impulse_z += abs(contacts[index].impulse[2])

        def step_tick():
            nonlocal impulse_z, peak_force
            peak_force = 0.0
            for _ in range(substeps):
                impulse_z = 0.0
                world.step(render=False)
                peak_force = max(peak_force, impulse_z / dt)
            if not args.headless:
                world.render()

        bus = IsaacBus(arm, step_tick, args.stiffness, args.damping, action_cls=ArticulationAction)
        measured = np.empty_like(q, dtype=float)
        height = np.empty(len(q))
        force = np.empty(len(q))

        def record(point):
            nonlocal ink_last_stroke, ink_last_xy
            measured[point] = list(bus.sync_read("Present_Position", JOINTS).values())
            link_xyz, quat = wrist.get_world_pose()  # World position, scalar-first quaternion.
            w, x, y, z = quat.tolist()
            rotation = Gf.Rotation(Gf.Quatd(w, Gf.Vec3d(x, y, z)))
            nib_world = Gf.Vec3d(*link_xyz.tolist()) + rotation.TransformDir(tip_local)
            nib_z = nib_world[2]
            # Height is the signed clearance of the sphere's lowest point.
            height[point] = 1000 * (nib_z - NIB_RADIUS_M - top_z)
            force[point] = peak_force

            sid = int(stroke[point])
            if drawing[point] and peak_force > 0.0:
                p_ink = Gf.Vec3f(float(nib_world[0]), float(nib_world[1]), float(top_z + 0.0004))
                if ink_last_stroke == sid and ink_polylines:
                    if ink_last_xy is None or (abs(p_ink[0] - ink_last_xy[0]) + abs(p_ink[1] - ink_last_xy[1])) > 0.0003:
                        ink_polylines[-1].append(p_ink)
                        ink_last_xy = (p_ink[0], p_ink[1])
                else:
                    ink_polylines.append([p_ink])
                    ink_last_stroke = sid
                    ink_last_xy = (p_ink[0], p_ink[1])
                valid = [pl for pl in ink_polylines if len(pl) >= 2]
                if valid:
                    ink_curves.GetPointsAttr().Set([pt for pl in valid for pt in pl])
                    ink_curves.GetCurveVertexCountsAttr().Set([len(pl) for pl in valid])
            else:
                ink_last_stroke = None
                ink_last_xy = None

        output = Path("out/isaac")
        output.mkdir(parents=True, exist_ok=True)
        subscription = get_physx_simulation_interface().subscribe_contact_report_events(on_contact)
        try:
            if args.mode == "replay":
                for i, target in enumerate(q):
                    bus.sync_write("Goal_Position", dict(zip(JOINTS, target)))
                    record(i)
            else:
                with (output / "follow.jsonl").open("w", buffering=1) as log:
                    class FollowLog:
                        def write(self, line):
                            log.write(line)
                            # Follow logs each controller tick. Keep the final tick per point.
                            record(json.loads(line)["point"])

                    # Run the controller on simulation time: each goal write advances physics by one
                    # tick, so wall-clock sleeps and deadlines would only slow the run or time out
                    # spuriously when Isaac renders slower than real time.
                    sim_clock = SimpleNamespace(monotonic=lambda: world.current_time, sleep=lambda _: None)
                    with patch.object(hardware, "time", sim_clock):
                        follow(bus, q, drawing, stroke, FollowLog(), rate=args.rate)
        finally:
            del subscription

        contact = force > 0
        np.savez_compressed(
            output / "samples.npz", joint_names=JOINTS, target_degrees=q,
            measured_degrees=measured, nib_height_mm=height, contact_normal_force_N=force,
            contact=contact, drawing=drawing, stroke=stroke,
        )
        report = {
            "mode": args.mode,
            "rate_hz": args.rate,
            "physics_dt_s": dt,
            "paper_top_mm": top_z * 1000,
            "samples": len(q),
            "drawing_samples": int(drawing.sum()),
            "max_tracking_error_deg": float(np.abs(measured - q).max()),
            "max_penetration_mm": float(max(0.0, -height.min())),
            "max_contact_normal_force_N": float(force.max()),
            "drawing_samples_in_contact_pct": float(100 * contact[drawing].mean()),
        }
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    except Exception:
        import traceback
        traceback.print_exc(file=sys.__stderr__)
        sys.__stderr__.flush()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
