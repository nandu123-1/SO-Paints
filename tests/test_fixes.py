"""Regressions for bugs found in the December review."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from portrait.convert import _resample_smooth, convert_portrait
from portrait.path import selection, strokes, trajectory, virtual_grid


class ConvertEdgeCases(unittest.TestCase):
    def test_non_square_photo_is_not_stretched(self):
        # A circle on a 2:1 photo stayed a circle in sketch/pro but became a 1:2 ellipse in fine/marker.
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / 'wide.png'
            img = Image.new('RGB', (800, 400), 'white')
            ImageDraw.Draw(img).ellipse((250, 50, 550, 350), outline='black', width=8)
            img.save(image)
            for style in ('fine', 'marker', 'sketch'):
                out = Path(tmp) / f'{style}.json'
                convert_portrait(image, out, style=style)
                pts = np.concatenate([np.asarray(s['points']) for s in json.loads(out.read_text())])
                span = np.ptp(pts, axis=0)
                self.assertAlmostEqual(span[0] / span[1], 1.0, delta=0.2, msg=style)

    def test_blank_picture_gives_an_empty_plan_not_a_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            image, out = Path(tmp) / 'blank.png', Path(tmp) / 'blank.json'
            Image.new('RGB', (300, 300), 'white').save(image)
            convert_portrait(image, out, style='pro', preview_path=Path(tmp) / 'blank_preview.png')
            self.assertEqual(strokes(str(out)), [])

    def test_tall_strip_is_not_blown_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            image, out = Path(tmp) / 'tall.png', Path(tmp) / 'tall.json'
            img = Image.new('RGB', (100, 2000), 'white')
            ImageDraw.Draw(img).rectangle((20, 200, 80, 1800), outline='black', width=6)
            img.save(image)
            convert_portrait(image, out, style='sketch')  # previously resized to 760 x 15200

    def test_explicit_stroke_limits_hold(self):
        with tempfile.TemporaryDirectory() as tmp:
            image, out = Path(tmp) / 'p.png', Path(tmp) / 'p.json'
            img = Image.new('RGB', (400, 480), 'white')
            d = ImageDraw.Draw(img)
            for i in range(12):
                d.ellipse((40 + 10 * i, 40 + 12 * i, 360 - 10 * i, 440 - 12 * i), outline='black', width=3)
            img.save(image)
            result = convert_portrait(image, out, style='sketch', max_black=10, max_gray=0)
            self.assertLessEqual(result['black'], 10)
            self.assertEqual(result['gray'], 0)


class PathEdgeCases(unittest.TestCase):
    def test_short_polyline_keeps_its_points(self):
        pts = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
        out = _resample_smooth(pts, step=0.5, sigma=1.2)
        np.testing.assert_allclose(out[[0, -1]], pts[[0, -1]])
        self.assertGreaterEqual(len(out), 3)

    def test_empty_selection_plans_home_only(self):
        q, _, marks, _ = trajectory([], virtual_grid())
        self.assertEqual(len(q), 1)
        self.assertFalse(marks.any())

    def test_bundled_portrait_still_plans(self):
        trajectory(selection('black', 0, 2), virtual_grid())


class PaperCorners(unittest.TestCase):
    def test_sheet_rotated_45_degrees(self):
        from portrait.camera import detect_paper_quad
        img = Image.new('RGB', (800, 600), (60, 70, 80))
        c, a, b = np.array([400.0, 300.0]), 150.0, 110.0
        r = np.radians(45)
        R = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
        corners = (np.array([[-a, -b], [a, -b], [a, b], [-a, b]]) @ R.T) + c
        ImageDraw.Draw(img).polygon([tuple(p) for p in corners], fill=(245, 245, 240))
        quad = detect_paper_quad(np.asarray(img))
        self.assertEqual(quad.shape, (4, 2))
        # Each detected corner lies on a true corner (any start, same cycle).
        for p in quad:
            self.assertLess(np.min(np.linalg.norm(corners - p, axis=1)), 8.0)


if __name__ == '__main__':
    unittest.main()


class ModelFallback(unittest.TestCase):
    def test_model_that_will_not_load_falls_back_instead_of_crashing(self):
        # OpenCV 4.13 (the LeRobot env behind the panel) raised in readNetFromONNX and every
        # pro/sketch conversion died with a traceback.
        import cv2
        from contextlib import redirect_stderr
        from io import StringIO
        from unittest.mock import patch
        from portrait import models
        from portrait.convert import lineart_darkness

        def refuse(*_a, **_k):
            raise cv2.error('Reshape parse error')

        err = StringIO()
        with patch.dict(models._NETS, clear=True), patch.object(cv2.dnn, 'readNetFromONNX', refuse), redirect_stderr(err):
            self.assertIsNone(models.net('lineart'))
            self.assertIsNone(lineart_darkness(np.zeros((64, 64, 3), np.uint8)))
            with tempfile.TemporaryDirectory() as tmp:
                image, out = Path(tmp) / 'p.png', Path(tmp) / 'p.json'
                img = Image.new('RGB', (300, 360), 'white')
                ImageDraw.Draw(img).ellipse((60, 60, 240, 300), outline='black', width=6)
                img.save(image)
                for style in ('pro', 'sketch', 'cartoon'):
                    convert_portrait(image, out, style=style)
                    self.assertTrue(json.loads(out.read_text()), style)
        if models.available('lineart'):
            self.assertIn('using the classic method', err.getvalue())

    def test_folded_lineart_copy_matches_the_original(self):
        import cv2
        from portrait import models
        if not (models.available('lineart') and models.static_path('lineart').is_file()):
            self.skipTest('run python -m portrait fetch-models with onnx installed')
        blob = np.random.default_rng(0).random((1, 3, 96, 128)).astype(np.float32)
        outs = []
        for p in (models.static_path('lineart'), models.path('lineart')):
            try:
                net = cv2.dnn.readNetFromONNX(str(p))
            except cv2.error:
                self.assertEqual(p, models.path('lineart'))  # only the original may fail (OpenCV 4)
                continue
            net.setInput(blob)
            outs.append(net.forward())
        self.assertEqual(outs[0].shape, (1, 1, 96, 128))
        if len(outs) == 2:
            np.testing.assert_allclose(outs[0], outs[1], atol=1e-5)


class PanelPython(unittest.TestCase):
    def test_simulate_uses_a_python_with_mujoco(self):
        import importlib.util
        from unittest.mock import patch
        from portrait import gui
        real = importlib.util.find_spec
        with patch.object(importlib.util, 'find_spec', lambda name, *a: None if name == 'mujoco' else real(name, *a)):
            py = gui.sim_python()
        venv = Path(gui.__file__).resolve().parent.parent / '.venv' / 'bin' / 'python'
        self.assertEqual(py, str(venv) if venv.is_file() else __import__('sys').executable)
        self.assertEqual(gui.sim_command({'mount': 'gripper'})[0], gui.sim_python())


class ColourSpace(unittest.TestCase):
    def test_hsv_features_keep_reds_together_across_the_hue_wrap(self):
        import os
        from unittest.mock import patch
        from portrait.convert import colour_features
        # BGR: orange-red (hue ~5) and pink-red (hue ~175) are neighbours; grey has no hue.
        px = np.array([[[20, 40, 220], [60, 20, 220], [128, 128, 128], [220, 60, 20]]], np.uint8)
        with patch.dict(os.environ, {'PORTRAIT_COLOUR': 'hsv'}):
            f = colour_features(px).astype(float)
        reds = np.linalg.norm(f[0, 0, 1:] - f[0, 1, 1:])
        red_blue = np.linalg.norm(f[0, 0, 1:] - f[0, 3, 1:])
        self.assertLess(reds, 0.3 * red_blue)
        np.testing.assert_allclose(f[0, 2, 1:], [128, 128], atol=1)
        self.assertEqual(f[0, 2, 0], 128)  # V of mid grey
