import hashlib
import json
import os
import tempfile
import unittest
from contextlib import contextmanager
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from PIL import Image, ImageDraw
from portrait import camera, convert, hardware
from portrait.model import JOINTS, TIP, fit_tip, resolve_tip
from portrait.path import (
    build_quick_grid,
    check_grid,
    corners_from_cam_to_grid,
    infer_grid_size,
    order_robot_corners,
    selection,
    trajectory,
    virtual_grid,
)
from portrait.sim import run


class RecordingBus:
    """Echo goals as measurements, or freeze to simulate a blocked joint."""
    def __init__(self,q,frozen=False):
        self.q=dict(zip(JOINTS,q));self.frozen=frozen
        self.enabled=False;self.writes=[]
    def sync_read(self,name,motors,**kwargs):
        return self.q.copy()
    def read(self,name,joint,**kwargs):
        return int(self.enabled) if name=='Torque_Enable' else 0
    def sync_write(self,name,values,**kwargs):
        self.writes.append(values.copy())
        if not self.frozen:self.q.update(values)
    def enable_torque(self,joints):
        self.enabled=True


class Reproduction(unittest.TestCase):
    def test_archive_and_full_replay(self):
        data=Path(__file__).resolve().parents[1]/'portrait/strokes.json'
        self.assertEqual(hashlib.sha256(data.read_bytes()).hexdigest(),
                         'a587394c46f1e867bdfaffb51ffd5747519973fd28331bb379ede13e264e05f0')
        with tempfile.TemporaryDirectory() as directory:
            run(directory)
            record=np.load(Path(directory)/'trajectory.npz')
            self.assertEqual(set(record['stroke'][record['drawing']]),set(range(271)))
            self.assertTrue(record['contact'][record['drawing']].all())
            self.assertFalse(record['contact'][0] or record['contact'][-1])
            np.testing.assert_allclose(record['joint_degrees'][0],record['joint_degrees'][-1])

    def test_grid_and_air(self):
        grid=virtual_grid()
        path=selection('orange',0,45)
        _,h,ink,_=trajectory(path,grid,air=True)
        self.assertGreaterEqual(h[:,2].min(),.6);self.assertFalse(ink.any())
        for wrong in [grid[::-1],grid[:,:,::-1],np.zeros_like(grid),np.full_like(grid,np.nan)]:
            with self.assertRaises(ValueError):check_grid(wrong)
        with self.assertRaises(ValueError):selection('black',152,2)
        with self.assertRaises(ValueError):selection('green',-1,1)

    def test_motor_driver(self):
        q,_,ink,ids=trajectory(selection('black',0,2),virtual_grid())
        bus=RecordingBus(q[0]);log=StringIO()
        with patch('portrait.hardware.time.sleep'):
            hardware.follow(bus,q,ink,ids,log)
        self.assertTrue(bus.enabled);self.assertIn('"stroke": 1',log.getvalue())
        self.assertTrue(all(set(goal)==set(JOINTS) for goal in bus.writes))
        np.testing.assert_allclose(list(bus.q.values()),q[-1],atol=.7)
        misplaced=RecordingBus(q[0]+6)
        with patch('portrait.hardware.time.sleep'),self.assertRaises(ValueError):
            hardware.follow(misplaced,q,ink,ids,StringIO())
        self.assertFalse(misplaced.writes)

    def test_stall_holds_measured_pose(self):
        q=virtual_grid()[1,0,0];bus=RecordingBus(q,frozen=True)
        import itertools
        clock=itertools.count(0,.2)
        with patch('portrait.hardware.time.sleep'),patch('portrait.hardware.time.monotonic',side_effect=lambda:next(clock)),self.assertRaisesRegex(RuntimeError,'timeout'):
            hardware.follow(bus,np.stack([q,q+4]),[False,True],[-1,0],StringIO())
        np.testing.assert_allclose(list(bus.writes[-1].values()),q)

    def test_pen_holder_mount_and_sim(self):
        np.testing.assert_allclose(resolve_tip('gripper'), TIP)
        pen_tip = resolve_tip('pen-holder', pen_extension_mm=70.0, mount_angle=90.0)
        np.testing.assert_allclose(pen_tip, [-85.0, -0.218214, -33.050294], atol=1e-4)
        pen_tip0 = resolve_tip('pen-holder', pen_extension_mm=70.0, mount_angle=0.0)
        np.testing.assert_allclose(pen_tip0, [0.0, 84.781786, -33.050294], atol=1e-4)

        grid = virtual_grid(mount='pen-holder', pen_extension_mm=70.0, mount_angle=90.0)
        check_grid(grid, tip=pen_tip)
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            strokes_json = d / 'mini.json'
            strokes_json.write_text(json.dumps([
                {'color': 'black', 'label': 'line', 'points': [[0.2, 0.2], [0.8, 0.8]]},
                {'color': 'gray', 'label': 'shade', 'points': [[0.3, 0.7], [0.7, 0.3]]},
            ]))
            out_dir = d / 'sim_pen'
            run(out_dir, strokes_path=strokes_json, nib_width=2, mount='pen-holder', pen_extension=70.0, mount_angle=90.0)
            report = json.loads((out_dir / 'report.json').read_text())
            self.assertEqual(report['mount'], 'pen-holder')
            self.assertLess(report['max_model_disagreement_mm'], 0.01)
            self.assertGreater(report['confirmed_ink_segments'], 0)

    def test_convert_styles_and_preview(self):
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            img = Image.new('RGB', (400, 480), '#f2ece4')
            draw = ImageDraw.Draw(img)
            # Jacket/torso, head oval, dark hair dome, eyes & mouth
            draw.polygon([(70, 479), (120, 310), (280, 310), (330, 479)], fill='#1f2937')
            draw.ellipse((145, 95, 255, 255), fill='#c68b67')
            draw.chord((135, 65, 265, 175), 180, 360, fill='#141414')
            draw.ellipse((165, 155, 182, 168), fill='#111111')
            draw.ellipse((218, 155, 235, 168), fill='#111111')
            draw.line((180, 215, 220, 215), fill='#3b2018', width=4)
            src = d / 'portrait.png'
            img.save(src)

            for style in ('sketch', 'fine', 'marker'):
                out_json = d / f'{style}.json'
                out_png = d / f'{style}.png'
                counts = convert.convert_portrait(src, out_json, style=style, max_black=60, max_gray=40, preview_path=out_png)
                self.assertGreater(counts['total'], 0)
                self.assertTrue(out_png.is_file())
                loaded = selection('black', 0, 1, strokes_path=out_json)
                self.assertGreaterEqual(len(loaded[0][2]), 2)

    def test_hardware_mount_profile_and_mismatch(self):
        pen_tip = resolve_tip('pen-holder', pen_extension_mm=70.0, mount_angle=90.0)
        grid = virtual_grid(mount='pen-holder', pen_extension_mm=70.0, mount_angle=90.0)
        bus = RecordingBus(grid[0, 0, 0])
        poses = iter(np.transpose(grid, (1, 2, 0, 3)).reshape(-1, 5))

        @contextmanager
        def fake_conn(port, robot_id):
            yield bus, 'digest-abc', np.full(5, 180.0)

        with tempfile.TemporaryDirectory() as directory:
            old_cwd = Path.cwd()
            try:
                os.chdir(directory)
                teach_args = SimpleNamespace(
                    id='aso_test', port='/dev/null', color='black',
                    mount='pen-holder', pen_extension=70.0, mount_angle=90.0, tip=None,
                )
                with patch('portrait.hardware.connection', fake_conn), \
                     patch('portrait.hardware.stationary', side_effect=lambda _b: next(poses)), \
                     patch('builtins.input', return_value=''):
                    hardware.teach(teach_args)

                saved = json.loads((Path('local/aso_test/black.json')).read_text())
                self.assertEqual(saved['mount'], 'pen-holder')
                np.testing.assert_allclose(saved['tip'], pen_tip)

                run_ok = SimpleNamespace(
                    id='aso_test', port=None, color='black', mode='swatch',
                    start=0, count=1, execute=False, strokes=None, mount=None, tip=None,
                )
                hardware.run(run_ok)

                run_bad = SimpleNamespace(
                    id='aso_test', port=None, color='black', mode='swatch',
                    start=0, count=1, execute=False, strokes=None, mount='gripper', tip=None,
                )
                with self.assertRaisesRegex(ValueError, 'was taught for mount'):
                    hardware.run(run_bad)
            finally:
                os.chdir(old_cwd)

    def test_camera_discovery_and_overlay(self):
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            sys_dir = d / 'video4linux'
            for idx, name, node in [
                (0, 'HP True Vision FHD Camera', '0'),
                (1, 'HP True Vision FHD Camera', '1'),
                (2, 'DroidCam Video', '0'),
                (4, 'USB 2.0 Camera: HD Webcam', '0'),
                (5, 'USB 2.0 Camera: HD Webcam', '1'),
            ]:
                node_dir = sys_dir / f'video{idx}'
                node_dir.mkdir(parents=True)
                (node_dir / 'name').write_text(name)
                (node_dir / 'index').write_text(node)
            prof = d / 'aso104.json'
            prof.write_text(json.dumps({
                'cameras': [{'name': 'SO-101 Attached', 'camera_index': 4, 'width': 640, 'height': 480, 'fps': 30, 'fourcc': 'MJPG'}]
            }))
            spec = camera.find_so101_camera(profile_path=prof, sys_dir=sys_dir)
            self.assertIsNotNone(spec)
            self.assertEqual((spec.index, spec.width, spec.height), (4, 640, 480))
            overlaid = camera.draw_registration_overlay(Image.new('RGB', (320, 240), '#111111'))
            self.assertEqual(overlaid.size, (320, 240))

    def test_small_custom_paper_and_auto_size_teach_run(self):
        small_size = [90.0, 70.0]
        small_grid = virtual_grid(mount='gripper', size_mm=small_size)
        check_grid(small_grid, size_mm=small_size)
        np.testing.assert_allclose(infer_grid_size(small_grid), small_size, atol=0.2)

        bus = RecordingBus(small_grid[0, 0, 0])
        poses = iter(np.transpose(small_grid, (1, 2, 0, 3)).reshape(-1, 5))

        @contextmanager
        def fake_conn(port, robot_id):
            yield bus, 'digest-small', np.full(5, 180.0)

        with tempfile.TemporaryDirectory() as directory:
            old_cwd = Path.cwd()
            try:
                os.chdir(directory)
                teach_args = SimpleNamespace(
                    id='aso_small', port='/dev/null', color='black',
                    mount='gripper', pen_extension=70.0, mount_angle=90.0, tip=None,
                    paper_size=None, auto_size=True,
                )
                with patch('portrait.hardware.connection', fake_conn), \
                     patch('portrait.hardware.stationary', side_effect=lambda _b: next(poses)), \
                     patch('builtins.input', return_value=''):
                    hardware.teach(teach_args)

                saved = json.loads((Path('local/aso_small/black.json')).read_text())
                np.testing.assert_allclose(saved['paper_mm'], small_size, atol=0.3)

                run_args = SimpleNamespace(
                    id='aso_small', port=None, color='black', mode='draw',
                    start=0, count=2, execute=False, strokes=None, mount=None, tip=None, paper_size=None,
                )
                hardware.run(run_args)

                out_sim = Path('sim_small')
                run(out_sim, nib_width=3, mount='gripper', size_mm=small_size)
                rep = json.loads((out_sim / 'report.json').read_text())
                self.assertEqual(rep['paper_mm'], small_size)
                self.assertLess(rep['max_model_disagreement_mm'], 0.01)
            finally:
                os.chdir(old_cwd)

    def test_fit_tip_and_per_cross_retry(self):
        true_tip = np.array([-18.0, -45.0, -98.0])
        dot = np.array([260.0, 0.0, 0.0])
        from portrait.model import inverse
        seeds = np.array([
            [0.0, -5.0, 45.0, 10.0, 0.0],
            [0.0, -10.0, 42.0, 22.0, -18.0],
            [0.0, 5.0, 38.0, -4.0, 18.0],
            [0.0, -15.0, 48.0, 32.0, 8.0],
        ])
        poses = inverse(np.tile(dot, (4, 1)), seeds, tip=true_tip)
        est, residual = fit_tip(poses)
        np.testing.assert_allclose(est, true_tip, atol=0.1)
        self.assertLess(residual, 0.05)

        grid = virtual_grid(tip=true_tip, size_mm=[90.0, 70.0])
        seq = list(np.transpose(grid, (1, 2, 0, 3)).reshape(-1, 5))
        # Inject one bad hover (tilted/drifted) on R1C1 followed by immediate valid retry of R1C1
        bad_hover = seq[1].copy()
        bad_hover[3] += 18.0
        with_retry = [seq[0], bad_hover, seq[0], seq[1], *seq[2:]]
        it = iter(with_retry)
        bus = RecordingBus(seq[0])

        @contextmanager
        def fake_conn(port, robot_id):
            yield bus, 'digest-retry', np.full(5, 180.0)

        with tempfile.TemporaryDirectory() as directory:
            old_cwd = Path.cwd()
            try:
                os.chdir(directory)
                args = SimpleNamespace(
                    id='aso_retry', port='/dev/null', color='black',
                    mount='gripper', pen_extension=70.0, mount_angle=90.0, tip=true_tip.tolist(),
                    paper_size=None, auto_size=True,
                )
                with patch('portrait.hardware.connection', fake_conn), \
                     patch('portrait.hardware.stationary', side_effect=lambda _b: next(it)), \
                     patch('builtins.input', return_value=''):
                    hardware.teach(args)
                self.assertTrue(Path('local/aso_retry/black.json').is_file())
            finally:
                os.chdir(old_cwd)

    def test_detect_paper_quad_and_phone_role(self):
        # Synthetic rotated white paper on dark desk with masking tape over two corners
        cv2 = camera._cv2()
        img = np.full((480, 640, 3), 24, dtype=np.uint8)
        true_quad = np.array([
            [290.0, 75.0],
            [470.0, 95.0],
            [420.0, 345.0],
            [220.0, 310.0],
        ], dtype=np.int32)
        cv2.fillPoly(img, [true_quad], (235, 238, 240))
        # Masking tape strips across top-right & bottom-left corners
        cv2.rectangle(img, (445, 78), (488, 118), (165, 145, 115), -1)
        cv2.rectangle(img, (202, 290), (244, 326), (165, 145, 115), -1)

        with tempfile.TemporaryDirectory() as directory:
            dbg = Path(directory) / 'dbg.png'
            detected = camera.detect_paper_quad(img, debug_out=dbg)
            self.assertEqual(detected.shape, (4, 2))
            self.assertTrue(dbg.is_file())
            ann = camera.annotate_paper_quad_rgb(img, corners=detected, active_idx=0, banner='Step 1a')
            self.assertEqual(ann.shape, img.shape)
            dark = np.zeros_like(img)
            ann_dark = camera.annotate_paper_quad_rgb(dark, banner='Waiting')
            self.assertEqual(ann_dark.shape, img.shape)
            # Every true corner should match the nearest Huber-intersected corner within 5 px
            for pt in true_quad.astype(float):
                self.assertLess(np.min(np.linalg.norm(detected - pt, axis=1)), 5.0)

            prof = Path(directory) / 'aso104.json'
            prof.write_text(json.dumps({
                'cameras': [
                    {'name': 'SO-101 Attached', 'camera_index': 4, 'width': 1280, 'height': 720, 'fps': 30, 'fourcc': 'MJPG'},
                    {'name': 'Phone Cam', 'camera_index': 6, 'width': 640, 'height': 480, 'fps': 30},
                ],
            }))
            sys_dir = Path(directory) / 'v4l'
            for idx, name in ((4, 'SO-101 Attached'), (6, 'Phone Cam')):
                d = sys_dir / f'video{idx}'
                d.mkdir(parents=True)
                (d / 'name').write_text(name)
                (d / 'index').write_text('0')

            wrist = camera.find_so101_camera(cam_role='wrist', profile_path=prof, sys_dir=sys_dir)
            phone = camera.find_so101_camera(cam_role='phone', profile_path=prof, sys_dir=sys_dir)
            self.assertIsNotNone(wrist)
            self.assertIsNotNone(phone)
            self.assertEqual((wrist.index, wrist.fourcc), (4, 'MJPG'))
            self.assertEqual((phone.index, phone.fourcc), (6, None))

    def test_quick_teach_five_poses(self):
        true_tip = np.array([-18.0, -45.0, -98.0])
        grid = virtual_grid(tip=true_tip, size_mm=[90.0, 70.0])
        # Build quick grid without physical spacer (software +8 mm lift) and verify size
        q_grid = build_quick_grid(
            grid[0, 0, 0], None,
            grid[0, 0, 2], grid[0, 2, 0], grid[0, 2, 2],
            tip=true_tip, auto_size=True, dz_mm=8.0,
        )
        np.testing.assert_allclose(infer_grid_size(q_grid, tip=true_tip), [90.0, 70.0], atol=1.5)

        seq_4 = [grid[0, 0, 0], grid[0, 0, 2], grid[0, 2, 0], grid[0, 2, 2]]
        it_4 = iter(seq_4)
        bus = RecordingBus(seq_4[0])

        @contextmanager
        def fake_conn(port, robot_id):
            yield bus, 'digest-quick', np.full(5, 180.0)

        with tempfile.TemporaryDirectory() as directory:
            old_cwd = Path.cwd()
            try:
                os.chdir(directory)
                args_4 = SimpleNamespace(
                    id='aso_quick4', port='/dev/null', color='black',
                    mount='gripper', pen_extension=70.0, mount_angle=90.0, tip=true_tip.tolist(),
                    paper_size=None, auto_size=True, quick=True, from_cam=False, lift=8.0, spacer=False,
                )
                with patch('portrait.hardware.connection', fake_conn), \
                     patch('portrait.hardware.stationary', side_effect=lambda _b: next(it_4)), \
                     patch('builtins.input', return_value=''):
                    hardware.teach(args_4)
                saved = Path('local/aso_quick4/black.json')
                self.assertTrue(saved.is_file())
                rec = json.loads(saved.read_text())
                self.assertAlmostEqual(rec['paper_mm'][0], 90.0, delta=2.0)
                self.assertAlmostEqual(rec['paper_mm'][1], 70.0, delta=2.0)

                seq_5 = [grid[0, 0, 0], grid[1, 0, 0], grid[0, 0, 2], grid[0, 2, 0], grid[0, 2, 2]]
                it_5 = iter(seq_5)
                args_5 = SimpleNamespace(
                    id='aso_quick5', port='/dev/null', color='black',
                    mount='gripper', pen_extension=70.0, mount_angle=90.0, tip=true_tip.tolist(),
                    paper_size=None, auto_size=True, quick=True, from_cam=False, lift=8.0, spacer=True,
                )
                with patch('portrait.hardware.connection', fake_conn), \
                     patch('portrait.hardware.stationary', side_effect=lambda _b: next(it_5)), \
                     patch('builtins.input', return_value=''):
                    hardware.teach(args_5)
                self.assertTrue(Path('local/aso_quick5/black.json').is_file())
            finally:
                os.chdir(old_cwd)

    def test_calibrate_cam_and_teach_from_cam(self):
        true_tip = np.array([-18.0, -45.0, -98.0])
        # Build a tilted sheet on the robot desk and check order_robot_corners + corners_from_cam_to_grid
        grid = virtual_grid(tip=true_tip, size_mm=[105.0, 80.0])
        from portrait.model import forward
        corners_xy = forward(
            np.array([grid[0, 0, 0], grid[0, 0, 2], grid[0, 2, 0], grid[0, 2, 2]]),
            tip=true_tip,
        )[:, :2]
        ordered = order_robot_corners(corners_xy[[2, 0, 3, 1]])
        np.testing.assert_allclose(ordered, corners_xy, atol=1e-6)

        # Synthetic overhead camera frame containing a bright rectangle
        px_quad = np.array([
            [290.0, 80.0],
            [470.0, 95.0],
            [435.0, 340.0],
            [225.0, 315.0],
        ], dtype=np.float32)
        frame = np.full((480, 640, 3), 22, dtype=np.uint8)
        camera._cv2().fillPoly(frame, [px_quad.astype(np.int32)], (236, 236, 236))

        detected_for_cal = camera.detect_paper_quad(frame)
        # Pick 4 robot corner joint poses ordered cyclically matching detected_for_cal -> C1..C4 (no spacer needed)
        c1_q = grid[0, 0, 2]
        c2_q, c3_q, c4_q = grid[0, 2, 2], grid[0, 2, 0], grid[0, 0, 0]
        it = iter([c1_q, c2_q, c3_q, c4_q])
        bus = RecordingBus(c1_q)

        @contextmanager
        def fake_conn(port, robot_id):
            yield bus, 'digest-cam', np.full(5, 180.0)

        fake_spec = camera.CameraSpec(index=99, name='Phone Cam', width=640, height=480, fps=30, fourcc=None)

        with tempfile.TemporaryDirectory() as directory:
            old_cwd = Path.cwd()
            try:
                os.chdir(directory)
                cal_args = SimpleNamespace(
                    id='aso_cam', port='/dev/null', color='black',
                    mount='gripper', pen_extension=70.0, mount_angle=90.0, tip=true_tip.tolist(),
                    cam='phone', index=99, margin=10.0, lift=8.0, spacer=False,
                )
                with patch('portrait.camera.find_so101_camera', return_value=fake_spec), \
                     patch('portrait.camera.capture_frame_rgb', return_value=frame), \
                     patch('portrait.hardware.connection', fake_conn), \
                     patch('portrait.hardware.stationary', side_effect=lambda _b: next(it)), \
                     patch('builtins.input', return_value=''):
                    hardware.calibrate_cam(cal_args)

                cal_file = Path('local/aso_cam/cam_calibration.json')
                self.assertTrue(cal_file.is_file())
                self.assertTrue(Path('local/aso_cam/black.json').is_file())

                # Now place a smaller white notebook page on desk and teach --from-cam (0 physical touches!)
                small_px = np.array([
                    [310.0, 120.0],
                    [440.0, 130.0],
                    [415.0, 300.0],
                    [265.0, 280.0],
                ], dtype=np.int32)
                small_frame = np.full((480, 640, 3), 22, dtype=np.uint8)
                camera._cv2().fillPoly(small_frame, [small_px], (236, 236, 236))

                Path('local/aso_cam/black.json').unlink()
                teach_args = SimpleNamespace(
                    id='aso_cam', port='/dev/null', color='black',
                    mount='gripper', pen_extension=70.0, mount_angle=90.0, tip=None,
                    paper_size=None, auto_size=True, quick=False, from_cam=True,
                    cam='phone', index=6, margin=8.0, touch_z=False,
                )
                with patch('portrait.camera.find_so101_camera', return_value=fake_spec), \
                     patch('portrait.camera.capture_frame_rgb', return_value=small_frame), \
                     patch('portrait.hardware.connection', fake_conn), \
                     patch('builtins.input', return_value=''):
                    hardware.teach(teach_args)

                taught = json.loads(Path('local/aso_cam/black.json').read_text())
                self.assertEqual(taught['source'], 'hand-taught')
                self.assertLess(taught['paper_mm'][0], 105.0)
                self.assertGreater(taught['paper_mm'][0], 30.0)

                # Dry-run portrait execution on the camera-taught profile
                run_args = SimpleNamespace(
                    id='aso_cam', port='/dev/null', color='black',
                    mount=None, tip=None, paper_size=None, strokes=None,
                    mode='swatch', start=0, count=1, execute=False,
                )
                with patch('sys.stdout', new=StringIO()) as buf:
                    hardware.run(run_args)
                self.assertIn('Starting arm angles in degrees', buf.getvalue())
            finally:
                os.chdir(old_cwd)

    def test_grip_tightens_and_releases(self):
        class GripBus(RecordingBus):
            def __init__(self, q):
                super().__init__(q)
                self.regs = {'Present_Position': {'gripper': 32.0}}
                self.motor_writes = []

            def read(self, name, joint, **kwargs):
                return self.regs.get(name, {}).get(joint, super().read(name, joint, **kwargs))

            def write(self, name, joint, value, **kwargs):
                self.motor_writes.append((name, joint, value))

        bus = GripBus(np.zeros(5))

        @contextmanager
        def fake_conn(port, robot_id):
            yield bus, 'digest-grip', np.full(5, 180.0)

        with patch('portrait.hardware.connection', fake_conn):
            hardware.grip(SimpleNamespace(id='aso104', port='/dev/null', release=False, open=False, pos=None, squeeze=8.0, torque=800))
        self.assertIn(('Max_Torque_Limit', 'gripper', 800), bus.motor_writes)
        self.assertIn(('Torque_Enable', 'gripper', 1), bus.motor_writes)
        self.assertIn(('Goal_Position', 'gripper', 24.0), bus.motor_writes)

        bus.motor_writes.clear()
        with patch('portrait.hardware.connection', fake_conn):
            hardware.grip(SimpleNamespace(id='aso104', port='/dev/null', release=True))
        self.assertEqual(bus.motor_writes, [('Torque_Enable', 'gripper', 0)])

    def test_run_go_start_slews_safely_before_follow(self):
        grid = virtual_grid(size_mm=[136.0, 108.0])
        batch = selection('black', 0, 1, swatch=True)
        q, _, _, _ = trajectory(batch, grid)
        # Start 20 degrees off q[0] so plain run refuses, while --go-start slews cleanly and finishes
        off_start = q[0].copy()
        off_start[4] += 20.0
        bus = RecordingBus(off_start)

        @contextmanager
        def fake_conn(port, robot_id):
            yield bus, 'digest-gostart', np.full(5, 180.0)

        with tempfile.TemporaryDirectory() as directory:
            old_cwd = Path.cwd()
            try:
                os.chdir(directory)
                prof = Path('local/aso_gs/black.json')
                prof.parent.mkdir(parents=True)
                prof.write_text(json.dumps({
                    'schema': 1, 'source': 'hand-taught', 'id': 'aso_gs', 'color': 'black',
                    'mount': 'gripper', 'calibration': 'digest-gostart', 'grid': grid.tolist(),
                }))
                args_no = SimpleNamespace(
                    id='aso_gs', port='/dev/null', color='black', mount=None, tip=None,
                    paper_size=None, strokes=None, mode='swatch', start=0, count=1,
                    execute=True, go_start=False,
                )
                with patch('portrait.hardware.connection', fake_conn), \
                     patch('portrait.hardware.time.sleep', return_value=None):
                    with self.assertRaises(ValueError):
                        hardware.run(args_no)

                args_yes = SimpleNamespace(**{**vars(args_no), 'go_start': True})
                with patch('portrait.hardware.connection', fake_conn), \
                     patch('portrait.hardware.time.sleep', return_value=None), \
                     patch('builtins.input', return_value=''):
                    hardware.run(args_yes)
                logs = list(Path('local/aso_gs/logs').glob('*.jsonl'))
                self.assertEqual(len(logs), 2)
                self.assertTrue(logs[-1].read_text().strip().endswith('{"completed":true}') or
                                any(p.read_text().strip().endswith('{"completed":true}') for p in logs))
            finally:
                os.chdir(old_cwd)

    def test_stiction_lead_compensation(self):
        # Simulate a 5V servo with 1.5 deg static friction deadband (ignores < 1.5 deg step, follows larger step with 0.9 deg sag)
        class StictionBus(RecordingBus):
            def sync_write(self, name, values, **kwargs):
                self.writes.append(values.copy())
                if name == 'Goal_Position':
                    for j, v in values.items():
                        diff = v - self.q[j]
                        if abs(diff) >= 1.5:
                            self.q[j] = v - np.sign(diff) * 0.9

        q = virtual_grid()[1, 0, 0]
        bus = StictionBus(q)
        log = StringIO()
        traj = np.stack([q, q + np.array([2.2, 0.0, 2.2, 0.0, 0.0])])
        with patch('portrait.hardware.time.sleep'):
            hardware.follow(bus, traj, [False, True], [-1, 0], log)
        self.assertGreater(max(abs(w['elbow_flex'] - traj[0, 2]) for w in bus.writes), 1.5)
        self.assertLess(abs(bus.q['elbow_flex'] - traj[-1, 2]), 1.45)

        # Simulate persistent 1.65 deg 5V gravity sag on shoulder_lift (only integral trim pulls past target to converge)
        class SagBus(RecordingBus):
            def sync_write(self, name, values, **kwargs):
                self.writes.append(values.copy())
                if name == 'Goal_Position':
                    for j, v in values.items():
                        self.q[j] = (v + 1.65) if j == 'shoulder_lift' else v

        q2 = virtual_grid()[1, 0, 0]
        sag_bus = SagBus(q2)
        sag_log = StringIO()
        traj2 = np.stack([q2, q2 + np.array([0.0, -2.0, 0.0, 0.0, 0.0])])
        with patch('portrait.hardware.time.sleep'):
            hardware.follow(sag_bus, traj2, [False, True], [-1, 0], sag_log)
        last_entry = json.loads(sag_log.getvalue().strip().splitlines()[-1])
        self.assertLess(abs(last_entry['measured_deg'][1] - traj2[-1, 1]), 0.95)

        # Verify air=True keeps full 1.0 hover clearance and z_offset_mm shifts Z cleanly
        from portrait.model import forward
        g = virtual_grid()
        batch = selection('black', 0, 1, swatch=True)
        q_air, uvh_air, _, _ = trajectory(batch, g, air=True)
        self.assertEqual(float(uvh_air[:, 2].min()), 1.0)
        q_draw, _, _, _ = trajectory(batch, g, air=False, z_offset_mm=0.0)
        q_lifted, _, _, _ = trajectory(batch, g, air=False, z_offset_mm=6.0)
        dz = forward(q_lifted, tip=TIP)[:, 2] - forward(q_draw, tip=TIP)[:, 2]
        np.testing.assert_allclose(dz, 6.0, atol=0.05)


class SafetyMargins(unittest.TestCase):
    def test_blocked_nib_cannot_wind_up(self):
        # The page stops shoulder_lift 1 deg past hover; the plan asks for 4 deg. Trim must not keep pushing.
        class PaperBus(RecordingBus):
            def __init__(self, q, floor):
                super().__init__(q)
                self.floor = floor
            def sync_write(self, name, values, **kwargs):
                self.writes.append(values.copy())
                if name == 'Goal_Position':
                    self.q.update(values)
                    self.q['shoulder_lift'] = min(self.q['shoulder_lift'], self.floor)

        import itertools
        q = virtual_grid()[1, 0, 0]
        bus = PaperBus(q, floor=q[1] + 1.0)
        log = StringIO()
        clock = itertools.count(0, .01)
        traj = np.stack([q, q + np.array([0.0, 4.0, 0.0, 0.0, 0.0])])
        with patch('portrait.hardware.time.sleep'), \
                patch('portrait.hardware.time.monotonic', side_effect=lambda: next(clock)), \
                self.assertRaisesRegex(RuntimeError, 'timeout'):
            hardware.follow(bus, traj, [False, True], [-1, 0], log)
        rows = [json.loads(line) for line in log.getvalue().splitlines()]
        lead = max(abs(r['goal_deg'][1] - r['measured_deg'][1]) for r in rows)
        self.assertLessEqual(lead, 4.0 + 1e-9)  # pre-fix code pushed 8 deg here

    def test_touched_sheet_must_be_flat_rectangle(self):
        # Touch order C1..C4 runs around the sheet.
        sheet = np.array([[350., 100., -20.], [350., -100., -20.], [200., -100., -20.], [200., 100., -20.]])
        np.testing.assert_allclose(hardware.check_touched_sheet(sheet), [0., 0., -20.], atol=1e-9)
        hardware.check_touched_sheet(sheet[::-1])  # either direction around the sheet
        tilted = sheet.copy()
        tilted[:, 2] += 0.02 * tilted[:, 0]
        hardware.check_touched_sheet(tilted)
        lifted = sheet.copy()
        lifted[1, 2] += 8.0
        with self.assertRaisesRegex(ValueError, 'flat sheet'):
            hardware.check_touched_sheet(lifted)
        skewed = sheet.copy()
        skewed[2, :2] += [-25.0, 0.0]
        with self.assertRaisesRegex(ValueError, 'rectangle'):
            hardware.check_touched_sheet(skewed)
        trapezoid = np.array([[350., 100., -20.], [350., -100., -20.], [200., -40., -20.], [200., 40., -20.]])
        with self.assertRaisesRegex(ValueError, 'rectangle'):
            hardware.check_touched_sheet(trapezoid)
        with self.assertRaisesRegex(ValueError, 'too close'):
            hardware.check_touched_sheet(np.array([[280., 0., -20.]] * 4))
        with self.assertRaisesRegex(ValueError, 'out of order'):
            hardware.check_touched_sheet(sheet[[0, 1, 3, 2]])


class ServoInLoop(unittest.TestCase):
    def setUp(self):
        self.grid = virtual_grid()
        batch = selection('black', 0, 1, swatch=True)
        self.q, _, self.marks, self.ids = trajectory(batch, self.grid)

    def run_swatch(self, *, board_raise_mm=0.0, no_lead_cap=False):
        from portrait.simbus import MujocoBus, follow

        bus = MujocoBus(self.q[0], grid=self.grid, board_raise_mm=board_raise_mm)
        log = StringIO()
        stats = follow(bus, self.q, self.marks, self.ids, log, no_lead_cap=no_lead_cap)
        rows = [json.loads(line) for line in log.getvalue().splitlines()]
        self.assertEqual(rows[-1]['point'], len(self.q) - 1)
        self.assertAlmostEqual(bus.data.time, len(bus.steps) / 30)
        return stats

    def test_swatch_completes_with_ink_contact(self):
        stats = self.run_swatch()
        self.assertGreater(stats['ink_contact_fraction'], 0.8)
        self.assertGreater(stats['max_tracking_error_deg'], 0)
        self.assertGreater(stats['max_contact_force_n'], 0)

    def test_lead_cap_reduces_peak_force_on_raised_board(self):
        # Board 8 mm above the taught plane: the controller stops on its tracking timeout either way,
        # but the lead cap lowers the force pressed into the page before it does (~4.5 N vs ~6.7 N).
        from portrait.simbus import MujocoBus, follow

        def peak(no_lead_cap):
            bus = MujocoBus(self.q[0], grid=self.grid, board_raise_mm=8)
            with self.assertRaisesRegex(RuntimeError, 'timeout|too far'):
                follow(bus, self.q, self.marks, self.ids, StringIO(), no_lead_cap=no_lead_cap)
            return max(step.peak_force_n for step in bus.steps)

        original_lead = hardware.MAX_LEAD
        capped, uncapped = peak(False), peak(True)
        self.assertEqual(hardware.MAX_LEAD, original_lead)
        self.assertLess(capped, 0.8 * uncapped)

    def test_lead_cap_does_not_stall_weak_servo_with_stiction(self):
        # Review regression: kp 7 + friction 0.18 (sag plus stiction > 2.5 deg) stalled a 2.5 deg cap.
        from portrait.simbus import MujocoBus, follow

        q, _, marks, ids = trajectory(selection('black', 0, 3), self.grid)
        stats = follow(MujocoBus(q[0], grid=self.grid, kp=7.0, frictionloss=0.18), q, marks, ids, StringIO())
        self.assertGreater(stats['ink_contact_fraction'], 0.8)
