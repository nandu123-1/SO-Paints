import importlib.util
import unittest

import numpy as np

from portrait.vectorpd import _fps

HAS_TORCH = importlib.util.find_spec('torch') is not None and importlib.util.find_spec('open_clip') is not None


class FarthestPointSampling(unittest.TestCase):
    def test_spreads_points_and_keeps_count(self):
        pts = np.r_[np.random.default_rng(0).normal(0, 0.1, (200, 2)), [[10.0, 10.0]]]
        out = _fps(pts, 5)
        self.assertEqual(len(out), 5)
        self.assertTrue(any(np.allclose(p, [10.0, 10.0]) for p in out))  # the outlier is always reached


@unittest.skipUnless(HAS_TORCH, 'vectorpd needs torch and open_clip_torch')
class VectorPD(unittest.TestCase):
    def test_renderer_draws_and_passes_gradients(self):
        import torch
        from portrait.vectorpd import SIZE, _Renderer
        r = _Renderer(torch, SIZE, 1.6, torch.device('cpu'))
        ctrl = torch.tensor([[[20.0, 20.0], [80.0, 20.0], [140.0, 20.0], [200.0, 20.0]]], requires_grad=True)
        img = r.render(ctrl)
        self.assertLess(float(img[0, 0, 20, 110]), 0.5)   # ink on the stroke
        self.assertGreater(float(img[0, 0, 120, 110]), 0.99)  # paper elsewhere
        img.mean().backward()
        self.assertTrue(torch.isfinite(ctrl.grad).all() and ctrl.grad.abs().sum() > 0)

    def test_two_rounds_return_one_curve_per_stroke(self):
        import sys
        sys.path.insert(0, 'tests')
        from test_cartoon import FACE, drawn_person
        from portrait.vectorpd import vectorpd_strokes
        curves = vectorpd_strokes(drawn_person(glasses=False), FACE, n_strokes=9, iters=(3, 2),
                                  log=lambda _m: None)
        self.assertEqual(len(curves), 9)
        self.assertTrue(all(np.isfinite(c).all() and c.shape == (24, 2) for c in curves))


if __name__ == '__main__':
    unittest.main()


class Regressions(unittest.TestCase):
    def test_fps_zero_and_short_inputs(self):
        pts = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
        self.assertEqual(len(_fps(pts, 0)), 0)
        self.assertEqual(len(_fps(pts, 7)), 7)  # topped up, not capped at 3

    @unittest.skipUnless(HAS_TORCH, 'vectorpd needs torch')
    def test_shadow_loss_block_term_is_not_the_global_term_again(self):
        import torch
        from portrait.vectorpd import SIZE, _crop_shadow_loss
        photo = torch.ones(1, 1, SIZE, SIZE)
        photo[..., :SIZE // 2, :] = 0.0  # dark top half
        top = torch.ones(1, 3, SIZE, SIZE)
        top[..., :SIZE // 2, :] = 0.0
        bottom = torch.ones(1, 3, SIZE, SIZE)
        bottom[..., SIZE // 2:, :] = 0.0
        # Same amount of ink, wrong place: must cost more than the right place.
        self.assertLess(float(_crop_shadow_loss(torch, top, photo)), float(_crop_shadow_loss(torch, bottom, photo)))

    @unittest.skipUnless(HAS_TORCH, 'vectorpd needs torch')
    def test_same_seed_same_strokes_and_strokes_stay_on_the_picture(self):
        from portrait.vectorpd import vectorpd_strokes
        img = np.full((60, 200, 3), 255, np.uint8)
        img[20:40, 50:150] = 0
        a = vectorpd_strokes(img, None, n_strokes=5, iters=(2, 2), seed=3, log=lambda _m: None)
        b = vectorpd_strokes(img, None, n_strokes=5, iters=(2, 2), seed=3, log=lambda _m: None)
        np.testing.assert_allclose(np.array(a), np.array(b), atol=1e-4)
        pts = np.concatenate(a)
        self.assertTrue(np.all(pts[:, 1] >= -1.0) and np.all(pts[:, 1] <= 61.0))  # not in the margins
        gray = vectorpd_strokes(img[..., 0], None, n_strokes=3, iters=(1, 1), log=lambda _m: None)
        self.assertEqual(len(gray), 3)


class QualityCompatibility(unittest.TestCase):
    def test_quality_preset_leaves_vectorpd_output_unchanged(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from PIL import Image

        from portrait.convert import convert_portrait

        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder) / 'face.png'
            high = Path(folder) / 'high.json'
            standard = Path(folder) / 'standard.json'
            Image.new('RGB', (120, 90), 'white').save(src)
            curve = np.array([[3.0, 2.0], [8.0, 10.0], [55.0, 35.0]])
            with patch('portrait.vectorpd.vectorpd_strokes', return_value=[curve]) as generate:
                for quality, path in (('high', high), ('standard', standard)):
                    convert_portrait(src, path, style='vectorpd', quality=quality)
            self.assertEqual(generate.call_count, 2)
            for call in generate.call_args_list:
                self.assertEqual(call.kwargs, {'n_strokes': 160})
            self.assertEqual(high.read_bytes(), standard.read_bytes())
