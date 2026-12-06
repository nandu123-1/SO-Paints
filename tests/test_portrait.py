import hashlib
import json
import os
import tempfile
import unittest
from contextlib import contextmanager, redirect_stdout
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
    def enable_torque(self, joints, num_retry=0):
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
        with patch('portrait.hardware.time.sleep'),patch('portrait.hardware.time.monotonic',side_effect=lambda:next(clock)),\
             self.assertRaisesRegex(RuntimeError,'timeout at point 1 \\(shoulder_pan \\+4.0 deg.*lead cap'):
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
                run_bad.mount = 'pen-holder'
                run_bad.tip = (pen_tip + [0, 0, 2]).tolist()
                with self.assertRaisesRegex(ValueError, 'was taught with tip'):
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
                self.assertEqual(json.loads(cal_file.read_text())['frame_size_px'], [640, 480])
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
                moved_pen = SimpleNamespace(**{**vars(teach_args), 'tip': (true_tip + [0, 0, 2]).tolist()})
                with patch('portrait.hardware.connection', fake_conn), \
                     self.assertRaisesRegex(ValueError, 'different pen position'):
                    hardware.teach(moved_pen)
                wrong_spec = camera.CameraSpec(index=6, name='Other camera', width=640, height=480, fps=30, fourcc=None)
                with patch('portrait.camera.find_so101_camera', return_value=wrong_spec), \
                     patch('portrait.hardware.connection', fake_conn), \
                     self.assertRaisesRegex(ValueError, 'camera index changed'):
                    hardware.teach(teach_args)
                with patch('portrait.camera.find_so101_camera', return_value=fake_spec), \
                     patch('portrait.camera.capture_frame_rgb', return_value=small_frame[::2, ::2]), \
                     patch('portrait.hardware.connection', fake_conn), patch('builtins.input', return_value=''), \
                     self.assertRaisesRegex(ValueError, 'camera frame size changed'):
                    hardware.teach(teach_args)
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
        _, uvh_draw, _, _ = trajectory(batch, g, air=False)
        level = np.isin(uvh_draw[:, 2], (0.0, 1.0))  # pen-up points hold the wrist, so only levels shift rigidly
        np.testing.assert_allclose(dz[level], 6.0, atol=0.05)


class PenUp(unittest.TestCase):
    def test_lift_keeps_wrist_at_contact_until_hover_and_leaves_the_page_upward(self):
        from portrait.model import forward
        q, uvh, marks, _ = trajectory(selection('black', 0, 2), virtual_grid())
        h = uvh[:, 2]
        ends = np.flatnonzero(marks[:-1] & ~marks[1:])
        self.assertTrue(len(ends))
        for k in ends:
            lift = k + 1
            self.assertGreater(h[lift], 0.0)
            self.assertEqual(q[lift, 3], q[k, 3])
            nib = forward(q[[k, lift]], tip=TIP)
            self.assertGreater(nib[1, 2] - nib[0, 2], 1.0)

    def test_simulated_lift_does_not_drag_the_nib(self):
        import io
        import json
        from portrait import simbus
        from portrait.model import forward
        grid = virtual_grid()
        q, _, marks, ids = trajectory(selection('black', 0, 6), grid)
        bus = simbus.MujocoBus(q[0], grid=grid)
        log = io.StringIO()
        simbus.follow(bus, q, marks, ids, log)
        rows = [json.loads(line) for line in log.getvalue().splitlines()]
        M = np.array([r['measured_after_deg'] for r in rows])
        nib = forward(M)
        ink = np.array([r['ink'] for r in rows])
        force = np.array([r['normal_force_n'] for r in rows])
        stroke = np.array([r['stroke'] for r in rows])
        drags = []
        for s in range(6):
            idx = np.flatnonzero(stroke == s)
            inked = idx[ink[idx]]
            on_paper = idx[(idx > inked[-1]) & (force[idx] > 0)]
            if len(on_paper):
                drags.append(np.linalg.norm(nib[on_paper[-1], :2] - nib[inked[-1], :2]))
        # Before the wrist hold the nib slid ~5 mm on every lift in this simulation.
        self.assertLess(max(drags, default=0.0), 2.0)


class GripperAdapter(unittest.TestCase):
    def test_adapter_pen_stands_upright_and_reaches_the_page(self):
        from portrait.model import forward
        for extension in (10.0, 25.0, 40.0):
            tip = resolve_tip('gripper-adapter', pen_extension_mm=extension)
            np.testing.assert_allclose(tip, [0.0, 34.0, -107.1 - extension])
            grid = virtual_grid(mount='gripper-adapter', pen_extension_mm=extension)
            q = grid[0, 1, 1]
            nib, above = forward(q[None], tip=tip)[0], forward(q[None], tip=tip + [0, 0, 20])[0]
            # The pen axis runs along the gripper fingers, so it must point straight down at the sheet.
            np.testing.assert_allclose((above - nib) / 20.0, [0, 0, 1], atol=1e-3)
            trajectory(selection('black', 0, 3), grid, tip=tip)


class ControlPanel(unittest.TestCase):
    def test_panel_builds_the_same_cli_commands(self):
        from portrait import gui
        base={'id':'arm','port':'/dev/ttyACM0','color':'gray','strokes':'out/x.json','mode':'draw',
              'start':'7','count':'5','z_offset':'-1.5','resume':False,'go_start':True,'execute':True}
        cmd=gui.run_command(base)[3:]
        self.assertEqual(cmd,['portrait','run','--id','arm','--color','gray','--mode','draw','--count','5','--port','/dev/ttyACM0',
                              '--strokes','out/x.json','--start','7','--z-offset','-1.5','--go-start','--execute'])
        placed=gui.run_command({**base,'size_pct':'60','dx':'10','dy':'-5'})
        self.assertEqual(placed[placed.index('--scale'):placed.index('--scale')+5],['--scale','0.6','--offset','10.0','-5.0'])
        self.assertNotIn('--scale',gui.run_command({**base,'mode':'swatch','size_pct':'60'}))
        resumed=gui.run_command({**base,'resume':True,'z_offset':'0','execute':False,'go_start':False})
        self.assertIn('--resume',resumed);self.assertNotIn('--start',resumed)
        self.assertNotIn('--execute',resumed);self.assertNotIn('--z-offset',resumed)
        swatch=gui.run_command({**base,'mode':'swatch','resume':True})
        self.assertNotIn('--resume',swatch);self.assertNotIn('--start',swatch)
        # every generated command must parse with the real CLI
        from portrait import __main__ as cli
        with patch('sys.argv',['portrait',*resumed[4:]]),patch('portrait.hardware.run') as run:
            cli.main()
        self.assertTrue(run.call_args[0][0].resume)


class ReviewFindings(unittest.TestCase):
    """Regressions for the independent review of the resume, GUI and adapter work."""
    def test_adapter_needs_an_explicit_pen_extension(self):
        with self.assertRaisesRegex(ValueError,'pen-extension'):
            resolve_tip('gripper-adapter')
        np.testing.assert_allclose(resolve_tip('pen-holder'),resolve_tip('pen-holder',pen_extension_mm=70.0))

    def test_hold_survives_a_second_ctrl_c(self):
        import signal
        class InterruptingBus(RecordingBus):
            def sync_read(self,name,motors,**kwargs):
                os.kill(os.getpid(),signal.SIGINT)  # a panicked second Stop lands mid-hold
                return super().sync_read(name,motors,**kwargs)
        bus=InterruptingBus(virtual_grid()[1,0,0])
        with self.assertRaises(KeyboardInterrupt):
            hardware.hold(bus)
        self.assertEqual(len(bus.writes),1)  # the hold was written before the deferred interrupt
        self.assertIs(signal.getsignal(signal.SIGINT),signal.default_int_handler)

    def test_grip_squeeze_zero_is_respected(self):
        class GripBus(RecordingBus):
            def read(self,name,joint,**kwargs):
                return 40.0 if name=='Present_Position' else 1
            def write(self,name,joint,value,**kwargs):
                self.writes.append((name,value))
        bus=GripBus(virtual_grid()[1,0,0])
        @contextmanager
        def fake_conn(port,robot_id):
            yield bus,'d',np.full(5,180.0)
        with patch('portrait.hardware.connection',fake_conn),redirect_stdout(StringIO()):
            hardware.grip(SimpleNamespace(id='a',port='p',release=False,open=True,pos=None,squeeze=0.0,torque=750))
            hardware.grip(SimpleNamespace(id='a',port='p',release=False,open=True,pos=None,squeeze=None,torque=750))
        goals=[v for n,v in bus.writes if n=='Goal_Position']
        self.assertEqual(goals,[40.0,65.0])

    def test_legacy_logs_are_not_credited_to_converted_files(self):
        from portrait import progress
        with tempfile.TemporaryDirectory() as robot:
            path=Path(robot)/'new.json'
            path.write_text(json.dumps([{'color':'black','label':f'black-{i:03d}','points':[[.1*i,.5],[.1*i+.05,.5]]} for i in range(4)]))
            (Path(robot)/'logs').mkdir()
            rows=[{'mode':'draw','colour':'black','start':0,'labels':[f'black-{i:03d}' for i in range(4)]},  # no digest
                  {'s':9.0,'point':40,'stroke':-1,'ink':False,'goal_deg':[0]*5,'measured_deg':[0]*5}]
            (Path(robot)/'logs/1-black-draw-0.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            state=progress.status(robot,'black',str(path))
            self.assertEqual((state['done'],state['next']),([],0))
            self.assertIn('older log(s) that do not record their strokes file',progress.describe(state))
            # The same log is trusted for the packaged strokes only when its labels match them.
            info=progress.batch(Path(robot)/'logs/1-black-draw-0.jsonl')
            self.assertEqual((info['done'],info['stopped'],info['completed']),(4,None,False))
            text=progress.describe({'color':'black','total':4,'done':[0,1,2,3],'next':None,'labels':info['labels'],
                                    'last':info,'skipped':[],'legacy_skipped':[]})
            self.assertIn('every stroke finished; stopped on the return to hover',text)

    def test_panel_passes_mount_to_teach_and_sim(self):
        from portrait import gui
        s={'id':'arm','port':'/dev/ttyACM0','color':'black','strokes':'','mount':'gripper-adapter','pen_extension':'22','quick':True}
        self.assertEqual(gui.teach_command(s)[-6:],['black','--mount','gripper-adapter','--pen-extension','22.0','--quick'])
        self.assertEqual(gui.sim_command(s)[-4:],['--mount','gripper-adapter','--pen-extension','22.0'])
        self.assertEqual(gui.sim_command(s,[199.62,176.32])[-3:],['--paper-size','199.62','176.32'])

    def test_upload_picture_makes_fresh_strokes_files(self):
        from portrait import gui
        with tempfile.TemporaryDirectory() as root:
            first=gui.picture_out('/photos/My Pic (1).JPG',root)
            self.assertEqual(first,Path(root)/'My_Pic_1'/'strokes.json')
            first.parent.mkdir()
            self.assertEqual(gui.picture_out('/photos/My Pic (1).JPG',root).parent.name,'My_Pic_1-2')
            image=Path(root)/'face.png'
            img=Image.new('RGB',(200,240),'white');d=ImageDraw.Draw(img)
            d.ellipse((50,40,150,170),outline='black',width=5);d.line((70,200,130,200),fill='black',width=5)
            img.save(image)
            out=gui.picture_out(image,root)
            cmd=gui.convert_command(image,out,'marker',60,[136,108])
            with patch('sys.argv',['portrait',*cmd[4:]]),redirect_stdout(StringIO()):
                __import__('portrait.__main__',fromlist=['main']).main()
            data=json.loads(out.read_text())
            self.assertTrue(data and all(s['color'] in ('black','gray') for s in data))
            self.assertTrue(out.with_name('preview.png').is_file())


class Layout(unittest.TestCase):
    def test_scale_and_offset_place_the_drawing_inside_the_sheet(self):
        from portrait.path import strokes
        full=np.concatenate([xy for _,_,xy in strokes()])
        half=np.concatenate([xy for _,_,xy in strokes(scale=0.5,offset_mm=[20,-10])])
        size=lambda a:(a.max(0)-a.min(0))*[136,108]
        np.testing.assert_allclose(size(half),size(full)*0.5)
        np.testing.assert_allclose((half.max(0)+half.min(0))/2*[136,108],(full.max(0)+full.min(0))/2*[136,108]+[20,-10],atol=1e-9)
        with self.assertRaisesRegex(ValueError,'leaves the taught sheet'):
            strokes(offset_mm=[0,30])
        with self.assertRaisesRegex(ValueError,'scale must be'):
            strokes(scale=1.5)

    def test_resume_keeps_the_layout_of_the_last_batch(self):
        grid=virtual_grid()
        @contextmanager
        def fake_conn(port,robot_id):
            yield RecordingBus(grid[1,0,0]),'digest-abc',np.full(5,180.0)
        with tempfile.TemporaryDirectory() as directory:
            old_cwd=Path.cwd()
            try:
                os.chdir(directory)
                Path('local/arm').mkdir(parents=True)
                Path('local/arm/black.json').write_text(json.dumps({'schema':1,'source':'hand-taught','id':'arm','color':'black',
                    'mount':'gripper','tip':TIP.tolist(),'paper_mm':[136,108],'calibration':'digest-abc','grid':grid.tolist()}))
                args=lambda **kw:SimpleNamespace(**{'id':'arm','port':'/dev/null','color':'black','mode':'draw','start':None,'count':2,
                    'execute':True,'strokes':None,'mount':None,'tip':None,'resume':True,'scale':0.5,'offset':[10.0,5.0],**kw})
                with patch('portrait.hardware.connection',fake_conn),patch('portrait.hardware.time.sleep'),redirect_stdout(StringIO()):
                    hardware.run(args())
                    with self.assertRaisesRegex(ValueError,'same --scale/--offset'):
                        hardware.run(args(scale=0.6))
                    second=args();hardware.run(second)
                self.assertEqual(second.start,2)
                header=json.loads(sorted(Path('local/arm/logs').glob('*.jsonl'))[-1].read_text().splitlines()[0])
                self.assertEqual(header['layout'],{'scale':0.5,'offset_mm':[10.0,5.0]})
            finally:
                os.chdir(old_cwd)


class TeachNewSheet(unittest.TestCase):
    def test_replace_backs_up_and_restores_on_abort(self):
        grid=virtual_grid()
        corners=iter([grid[0,0,0],grid[0,0,2],grid[0,2,0],grid[0,2,2]])
        @contextmanager
        def fake_conn(port,robot_id):
            yield RecordingBus(grid[0,0,0]),'digest-abc',np.full(5,180.0)
        with tempfile.TemporaryDirectory() as directory:
            old_cwd=Path.cwd()
            try:
                os.chdir(directory)
                Path('local/arm').mkdir(parents=True)
                Path('local/arm/black.json').write_text('{"old": true}')
                args=lambda **kw:SimpleNamespace(**{'id':'arm','port':'/dev/null','color':'black','mount':'gripper','pen_extension':None,
                    'mount_angle':90.0,'tip':None,'paper_size':None,'auto_size':True,'quick':True,'lift':8.0,'spacer':False,
                    'from_cam':False,'replace':True,**kw})
                with patch('portrait.hardware.connection',fake_conn),patch('builtins.input',return_value=''),redirect_stdout(StringIO()):
                    with self.assertRaisesRegex(ValueError,'pass --replace'):
                        hardware.teach(args(replace=False))
                    with patch('portrait.hardware.stationary',side_effect=KeyboardInterrupt),self.assertRaises(KeyboardInterrupt):
                        hardware.teach(args())
                    self.assertEqual(json.loads(Path('local/arm/black.json').read_text()),{'old':True})  # restored
                    with patch('portrait.hardware.stationary',side_effect=lambda _b:next(corners)):
                        hardware.teach(args())
                saved=json.loads(Path('local/arm/black.json').read_text())
                self.assertTrue(saved['profile_id'])
                np.testing.assert_allclose(saved['paper_mm'],[136,108],atol=0.5)  # measured from the corners
                self.assertEqual(len(list(Path('local/arm').glob('black.*.bak.json'))),1)
            finally:
                os.chdir(old_cwd)

    def test_panel_paper_teach_command(self):
        from portrait import gui
        cmd=gui.paper_corners_command({'id':'arm','port':'/dev/ttyACM0','color':'black','mount':'gripper','pen_extension':''})
        self.assertEqual(cmd[3:],['portrait','teach','--id','arm','--port','/dev/ttyACM0','--color','black','--mount','gripper',
                                  '--quick','--auto-size','--replace'])


class ResumeFromLogs(unittest.TestCase):
    def test_progress_uses_the_active_profile_and_last_layout(self):
        from portrait import progress

        with tempfile.TemporaryDirectory() as directory:
            robot = Path(directory)
            profile = robot / 'black.json'
            logs = robot / 'logs'
            logs.mkdir()
            labels = [stroke[1] for stroke in selection('black', 0, 3)]

            def completed(index, profile_id, layout):
                header = {
                    'mode': 'draw', 'colour': 'black', 'start': index, 'labels': [labels[index]],
                    'profile_id': profile_id, 'layout': layout,
                }
                (logs / f'{index}-black-draw-{index}.jsonl').write_text(json.dumps(header) + '\n{"completed":true}\n')

            profile.write_text('{"profile_id":"active"}')
            completed(0, 'previous', None)
            completed(1, 'active', None)
            layout = {'scale': 0.5, 'offset_mm': [0, 0]}
            completed(2, 'active', layout)
            state = progress.status(robot, 'black')
            self.assertEqual(state['done'], [2])
            self.assertEqual(state['next'], 0)
            self.assertEqual(len(state['other_profiles']), 1)
            self.assertEqual(len(state['other_layouts']), 1)
            profile.write_text('{"profile_id":"retaught"}')
            self.assertEqual(progress.status(robot, 'black')['done'], [])

    def test_progress_counts_only_strokes_the_arm_moved_past(self):
        from portrait import progress
        labels=[s[1] for s in selection('black',0,153)]
        def log(robot,name,start,count,last=None,completed=False,mode='draw'):
            folder=Path(robot)/'logs';folder.mkdir(parents=True,exist_ok=True)
            rows=[{'mode':mode,'colour':'black','start':start,'labels':labels[start:start+count]}]
            if last is not None:
                rows.append({'s':1.0,'point':last[0],'stroke':last[1],'ink':False,'goal_deg':[0]*5,'measured_deg':[0]*5})
            text='\n'.join(json.dumps(r) for r in rows)+'\n'
            if completed:text+='{"completed":true}\n'
            (folder/f'{name}-black-{mode}-{start}.jsonl').write_text(text+'{"s": 2.0, "poi')  # cut-off final line
        with tempfile.TemporaryDirectory() as robot:
            log(robot,'1',0,1,(5,0),completed=True)  # stroke 0 finished
            log(robot,'2',1,5,(40,3))                # strokes 1..3 finished, stopped in local stroke 3
            log(robot,'3',20,2,(0,-1))               # timed out on the approach: nothing finished
            log(robot,'4',30,1,(9,-1),mode='air')    # rehearsal never counts as drawn
            state=progress.status(robot,'black')
            self.assertEqual(state['done'],[0,1,2,3])
            self.assertEqual(state['next'],4)
            self.assertEqual((state['last']['start'],state['last']['stopped']),(20,None))
            self.assertIn('4/153',progress.describe(state))
            log(robot,'5',4,149,(77,-1))             # reached the final return after every stroke
            with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError,'logged as finished'):
                progress.resume_start(robot,'black')

    def test_progress_tells_converted_files_apart_and_keeps_stop_reason(self):
        from portrait import progress
        from portrait.path import strokes_digest
        with tempfile.TemporaryDirectory() as robot:
            mine,other=Path(robot)/'mine.json',Path(robot)/'other.json'
            # convert names strokes black-000, black-001... in every file, so labels collide
            for path,y in ((mine,.2),(other,.7)):
                path.write_text(json.dumps([{'color':'black','label':f'black-{i:03d}','points':[[.1*i,y],[.1*i+.05,y]]} for i in range(4)]))
            folder=Path(robot)/'logs';folder.mkdir()
            def log(name,path,count,completed,stop=None):
                rows=[{'mode':'draw','colour':'black','start':0,'labels':[f'black-{i:03d}' for i in range(count)],
                       'strokes':str(path),'strokes_sha256':strokes_digest(path)},
                      {'s':1.0,'point':3,'stroke':count-1,'ink':True,'goal_deg':[0]*5,'measured_deg':[0]*5}]
                if stop:rows.append({'stopped':'RuntimeError','reason':stop})
                if completed:rows.append({'completed':True})
                (folder/f'{name}-black-draw-0.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            log('1',other,4,True)
            log('2',mine,2,False,stop='tracking timeout at point 3')
            state=progress.status(robot,'black',str(mine))
            self.assertEqual(state['done'],[0])
            self.assertEqual(len(state['skipped']),1)
            self.assertIn('reason: RuntimeError: tracking timeout',progress.describe(state))
            self.assertEqual(progress.describe(progress.status(robot,'green',str(mine))),'green: this strokes file has no green strokes')

    def test_run_logs_why_a_batch_stopped(self):
        grid=virtual_grid()
        @contextmanager
        def fake_conn(port,robot_id):
            yield RecordingBus(grid[1,0,0]),'digest-abc',np.full(5,180.0)
        with tempfile.TemporaryDirectory() as directory:
            old_cwd=Path.cwd()
            try:
                os.chdir(directory)
                Path('local/arm').mkdir(parents=True)
                Path('local/arm/black.json').write_text(json.dumps({'schema':1,'source':'hand-taught','id':'arm','color':'black',
                    'mount':'gripper','tip':TIP.tolist(),'paper_mm':[136,108],'calibration':'digest-abc','grid':grid.tolist()}))
                args=SimpleNamespace(id='arm',port='/dev/null',color='black',mode='draw',start=0,count=1,execute=True,
                                     strokes=None,mount=None,tip=None)
                with patch('portrait.hardware.connection',fake_conn),patch('portrait.hardware.follow',side_effect=KeyboardInterrupt),\
                     redirect_stdout(StringIO()),self.assertRaises(KeyboardInterrupt):
                    hardware.run(args)
                rows=[json.loads(l) for l in next(Path('local/arm/logs').glob('*.jsonl')).read_text().splitlines()]
                self.assertEqual(len(rows[0]['strokes_sha256']),64)
                self.assertEqual(rows[-1]['stopped'],'KeyboardInterrupt')
            finally:
                os.chdir(old_cwd)

    def test_run_resume_picks_start_and_clips_count(self):
        grid=virtual_grid()
        bus=RecordingBus(grid[1,0,0])
        @contextmanager
        def fake_conn(port,robot_id):
            yield bus,'digest-abc',np.full(5,180.0)
        with tempfile.TemporaryDirectory() as directory:
            old_cwd=Path.cwd()
            try:
                os.chdir(directory)
                Path('local/arm').mkdir(parents=True)
                Path('local/arm/gray.json').write_text(json.dumps({'schema':1,'source':'hand-taught','id':'arm','color':'gray',
                    'mount':'gripper','tip':TIP.tolist(),'paper_mm':[136,108],'calibration':'digest-abc','grid':grid.tolist()}))
                args=lambda **kw:SimpleNamespace(**{'id':'arm','port':'/dev/null','color':'gray','mode':'draw','start':None,
                    'count':30,'execute':True,'strokes':None,'mount':None,'tip':None,'resume':True,**kw})
                with patch('portrait.hardware.connection',fake_conn),patch('portrait.hardware.time.sleep'),redirect_stdout(StringIO()):
                    first=args(count=3);hardware.run(first)
                    second=args();hardware.run(second)
                    with self.assertRaisesRegex(ValueError,'either --start or --resume'):
                        hardware.run(args(start=2))
                    with self.assertRaisesRegex(ValueError,'logged as finished'):
                        hardware.run(args())
                self.assertEqual((first.start,first.count),(0,3))
                self.assertEqual((second.start,second.count),(3,25))
            finally:
                os.chdir(old_cwd)


class SafetyMargins(unittest.TestCase):
    def test_stationary_uses_fresh_individual_reads_after_group_error(self):
        pose = virtual_grid()[1, 0, 0]

        class ParsingErrorBus(RecordingBus):
            def sync_read(self, name, motors, **kwargs):
                raise ConnectionError('motor 2: Parsing error')

            def read(self, name, joint, **kwargs):
                self.assert_position_register(name)
                return self.q[joint]

            def assert_position_register(self, name):
                if name != 'Present_Position':
                    raise AssertionError(name)

        bus = ParsingErrorBus(pose)
        with patch('portrait.hardware.time.sleep'):
            np.testing.assert_allclose(hardware.stationary(bus), pose)
        with self.assertRaisesRegex(ConnectionError, 'Parsing error'):
            hardware.angles(bus)
        self.assertFalse(bus.writes)

    def test_motion_reports_failed_hold_after_bus_feedback_loss(self):
        pose = virtual_grid()[1, 0, 0]

        class LostFeedback(RecordingBus):
            def sync_read(self, name, motors, **kwargs):
                if self.enabled:
                    raise ConnectionError('group feedback lost')
                return super().sync_read(name, motors, **kwargs)

            def read(self, name, joint, **kwargs):
                if name == 'Present_Position' and self.enabled and joint == 'elbow_flex':
                    raise ConnectionError('elbow no longer responds')
                return self.q[joint] if name == 'Present_Position' else super().read(name, joint, **kwargs)

        bus = LostFeedback(pose)
        bus.enabled = False
        with patch('portrait.hardware.time.sleep'), self.assertRaisesRegex(
            ConnectionError, 'group feedback lost.*Could not verify a hold.*elbow_flex'
        ):
            hardware.follow(bus, np.stack([pose, pose + 1]), [False, False], [-1, 0], StringIO())
        self.assertEqual(len(bus.writes), 1)
        np.testing.assert_allclose(list(bus.writes[0].values()), pose)

    def test_slew_stops_before_travel_if_elbow_torque_is_unconfirmed(self):
        pose = virtual_grid()[1, 0, 0]

        class ElbowOffBus(RecordingBus):
            def read(self, name, joint, **kwargs):
                if name == 'Torque_Enable' and joint == 'elbow_flex':
                    return 0
                return super().read(name, joint, **kwargs)

        bus = ElbowOffBus(pose)
        with patch('builtins.input'), patch('portrait.hardware.time.sleep'), \
                patch.object(bus, 'enable_torque', wraps=bus.enable_torque) as enable:
            with self.assertRaisesRegex(ConnectionError, r'Could not confirm arm torque on elbow_flex \(motor ID 3\)'):
                hardware._slew_to_start(bus, pose + 2)
        enable.assert_called_once_with(hardware.ARM, num_retry=1)
        self.assertTrue(bus.writes)
        for goal in bus.writes:
            np.testing.assert_allclose(list(goal.values()), pose)

    def test_follow_leaves_already_enabled_torque_alone(self):
        pose = virtual_grid()[1, 0, 0]
        bus = RecordingBus(pose)
        bus.enabled = True
        with patch('portrait.hardware.time.sleep'), patch.object(bus, 'enable_torque') as enable:
            hardware.follow(bus, np.stack([pose, pose + 1]), [False, False], [-1, 0], StringIO())
        enable.assert_not_called()

    def test_check_bus_reports_intermittent_elbow_without_writes(self):
        joints = [*hardware.ARM, 'gripper']

        class IntermittentBus:
            is_connected = False
            motors = {joint: SimpleNamespace(id=index) for index, joint in enumerate(joints, 1)}
            elbow_reads = 0

            def connect(self, *, handshake):
                if handshake:
                    raise AssertionError('partial bus must be readable')
                self.is_connected = True

            def disconnect(self, *, disable_torque):
                if disable_torque:
                    raise AssertionError('read-only check must preserve torque')
                self.is_connected = False

            def ping(self, joint):
                return None if joint == 'elbow_flex' and self.elbow_reads == 2 else 777

            def read(self, register, joint, *, normalize):
                if register != 'Present_Position' or normalize:
                    raise AssertionError('check must read raw positions only')
                if joint == 'elbow_flex':
                    self.elbow_reads += 1
                    if self.elbow_reads in (2, 3):
                        raise ConnectionError('timeout')
                return 2048

        bus = IntermittentBus()
        output = StringIO()
        with patch('portrait.hardware._follower', return_value=SimpleNamespace(bus=bus)), redirect_stdout(output):
            with self.assertRaisesRegex(ConnectionError, r'Unreliable motor bus response from elbow_flex \(motor ID 3\)'):
                hardware.check_bus(SimpleNamespace(port='/dev/mock', id='arm'))
        self.assertIn('elbow_flex (motor ID 3): model 777 4/5, position 3/5', output.getvalue())
        self.assertIn('gripper (motor ID 6): model 777 5/5, position 5/5', output.getvalue())
        self.assertFalse(bus.is_connected)

    def test_supported_release_confirms_reachable_arm_motors_with_a_missing_elbow(self):
        from dataclasses import dataclass

        @dataclass
        class Calibration:
            id: int
            range_min: int = 100
            range_max: int = 3995
            homing_offset: int = 50

        names = [*hardware.ARM, 'gripper']
        saved = {joint: Calibration(index) for index, joint in enumerate(names, 1)}

        class PartialBus:
            is_connected = False
            motors = {joint: SimpleNamespace(id=cal.id, model='sts3215') for joint, cal in saved.items()}

            def __init__(self):
                self.released = []

            def connect(self, *, handshake):
                if handshake:
                    raise AssertionError('release must support a partial bus')
                self.is_connected = True

            def disconnect(self, *, disable_torque):
                if disable_torque:
                    raise AssertionError('disconnect must leave the gripper alone')
                self.is_connected = False

            def ping(self, joint, **kwargs):
                return None if joint == 'elbow_flex' else 777

            def read(self, register, joint, **kwargs):
                cal = saved[joint]
                return {'Min_Position_Limit': cal.range_min, 'Max_Position_Limit': cal.range_max,
                        'Homing_Offset': cal.homing_offset, 'Torque_Enable': int(joint not in self.released)}[register]

            def disable_torque(self, joint, **kwargs):
                self.released.append(joint)

        bus = PartialBus()
        with patch('portrait.hardware._follower', return_value=SimpleNamespace(bus=bus, calibration=saved)):
            with self.assertRaisesRegex(ConnectionError, 'Could not confirm release on elbow_flex \\(motor ID 3\\)'):
                hardware.release(SimpleNamespace(supported=True, port='/dev/mock', id='arm'))
        self.assertEqual(bus.released, ['shoulder_pan', 'shoulder_lift', 'wrist_flex', 'wrist_roll'])
        self.assertFalse(bus.is_connected)

    def test_run_reports_stale_calibration_and_range_failure_before_motion(self):
        grid = virtual_grid()
        with tempfile.TemporaryDirectory() as folder:
            profile = Path(folder) / 'black.json'
            profile.write_text(json.dumps({
                'schema': 1, 'source': 'hand-taught', 'id': 'arm', 'color': 'black',
                'calibration': 'saved-calibration', 'grid': grid.tolist(),
            }))
            args = SimpleNamespace(
                id='arm', color='black', mode='air', port='/dev/null', count=1, start=0,
                execute=True, go_start=True,
            )
            limits = np.full(5, 180.0)
            limits[3] = 1.0

            @contextmanager
            def connect(port, robot_id):
                yield object(), active_digest, limits

            with (
                patch('portrait.hardware.profile_path', return_value=profile),
                patch('portrait.hardware.connection', connect),
                patch('portrait.hardware.angles') as read_pose,
                patch('portrait.hardware.follow') as move,
                redirect_stdout(StringIO()),
            ):
                active_digest = 'new-calibration'
                with self.assertRaisesRegex(ValueError, 'motor calibration differs.*Re-teach'):
                    hardware.run(args)
                active_digest = 'saved-calibration'
                with self.assertRaisesRegex(ValueError, 'at R1C1 hover: wrist_flex'):
                    hardware.run(args)
            read_pose.assert_not_called()
            move.assert_not_called()
            self.assertFalse((Path(folder) / 'logs').exists())

    def test_dry_run_checks_saved_calibration_without_connecting(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            profile = root / 'black.json'
            profile.write_text(json.dumps({
                'schema': 1, 'source': 'hand-taught', 'id': 'arm', 'color': 'black',
                'calibration': 'old-calibration', 'grid': virtual_grid().tolist(),
            }))
            cache = root / 'robots' / 'so_follower'
            cache.mkdir(parents=True)
            calibration = {name: {'range_min': 0, 'range_max': 4095} for name in (*hardware.ARM, 'gripper')}
            (cache / 'arm.json').write_text(json.dumps(calibration))
            args = SimpleNamespace(id='arm', color='black', mode='air', start=0, count=1, execute=False)
            with (
                patch('portrait.hardware.profile_path', return_value=profile),
                patch.dict(os.environ, {'HF_LEROBOT_CALIBRATION': folder}),
                patch('portrait.hardware.connection') as connect,
                redirect_stdout(StringIO()) as output,
            ):
                hardware.run(args)
            connect.assert_not_called()
            self.assertIn('Offline preflight: The motor calibration differs', output.getvalue())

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
