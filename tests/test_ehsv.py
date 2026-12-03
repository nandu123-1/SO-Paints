import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from portrait.convert import convert_portrait, estimate_minutes
from portrait.ehsv import hsv_edge_field
from portrait.path import strokes


def _hsv_to_bgr(h: int, s: int, v: int) -> tuple[int, int, int]:
    import cv2

    px = np.array([[[h, s, v]]], dtype=np.uint8)
    bgr = cv2.cvtColor(px, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def _synthetic_portrait(path: Path) -> None:
    img = Image.new('RGB', (640, 760), (205, 210, 200))
    d = ImageDraw.Draw(img)
    for x in range(0, 640, 37):
        d.line((x, 0, x - 120, 760), fill=(180, 186, 176), width=3)  # background clutter
    d.polygon([(110, 760), (170, 560), (470, 560), (530, 760)], fill=(40, 42, 48))  # jacket
    d.ellipse((190, 150, 450, 470), fill=(222, 190, 165), outline=(60, 45, 40), width=4)  # face
    d.chord((180, 110, 460, 330), 180, 360, fill=(35, 30, 28))  # hair
    for cx in (265, 375):
        d.ellipse((cx - 40, 270, cx + 40, 320), outline=(20, 20, 20), width=5)  # glasses
        d.ellipse((cx - 9, 285, cx + 9, 303), fill=(25, 25, 25))
    d.line((305, 295, 335, 295), fill=(20, 20, 20), width=5)
    d.arc((270, 360, 370, 420), 20, 160, fill=(90, 40, 40), width=6)  # mouth
    img.save(path)


class EhsvStyleTests(unittest.TestCase):
    def test_red_pink_boundary_across_hue_wrap_gives_edge_and_strokes(self):
        # Equal brightness V=220 on both sides: only hue/saturation across the 0/180 wrap differs.
        red_bgr = _hsv_to_bgr(3, 230, 220)
        pink_bgr = _hsv_to_bgr(166, 130, 220)
        img = np.zeros((320, 320, 3), dtype=np.uint8)
        img[:, :] = red_bgr
        # Pink circle in the center so foreground segmentation isolates it cleanly.
        yy, xx = np.ogrid[:320, :320]
        circle = ((xx - 160) ** 2 + (yy - 160) ** 2) <= 75 ** 2
        img[circle] = pink_bgr

        nms, _ = hsv_edge_field(img)
        # Edge ring at radius ~75 should be strong; interior of flat circle should be ~0.
        ring = (np.abs(np.hypot(xx - 160, yy - 160) - 75.0) <= 3.0)
        interior = (np.hypot(xx - 160, yy - 160) <= 50.0)
        self.assertGreater(float(nms[ring].max()), 20.0)
        self.assertLess(float(nms[interior].max()), 1.0)

        # Adjacent hues right across 0/180 (H=1 vs H=179, same S and V) should stay together.
        wrap_neighbor = np.zeros((160, 160, 3), dtype=np.uint8)
        wrap_neighbor[:, :80] = _hsv_to_bgr(1, 220, 220)
        wrap_neighbor[:, 80:] = _hsv_to_bgr(179, 220, 220)
        nms_wrap, _ = hsv_edge_field(wrap_neighbor)
        self.assertLess(float(nms_wrap[:, 75:85].max()), 10.0)

        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / 'red_pink.png', Path(tmp) / 'red_pink.json'
            Image.fromarray(img[..., ::-1]).save(src)
            res = convert_portrait(src, out, style='ehsv')
            self.assertGreater(res['black'], 0)
            self.assertEqual(res['gray'], 0)
            items = json.loads(out.read_text())
            self.assertTrue(all(s['color'] == 'black' for s in items))
            self.assertTrue(strokes(str(out)))

    def test_flat_image_gives_no_strokes(self):
        with tempfile.TemporaryDirectory() as tmp:
            for idx, color in enumerate(((255, 255, 255), (128, 128, 128), (200, 30, 30))):
                src = Path(tmp) / f'flat_{idx}.png'
                out = Path(tmp) / f'flat_{idx}.json'
                Image.new('RGB', (320, 320), color).save(src)
                res = convert_portrait(src, out, style='ehsv')
                self.assertEqual(res['total'], 0)
                self.assertEqual(strokes(str(out)), [])

    def test_ehsv_portrait_fits_sheet_and_is_arm_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'face.png'
            out = Path(tmp) / 'face.json'
            prev = Path(tmp) / 'face_preview.png'
            _synthetic_portrait(src)

            res = convert_portrait(src, out, style='ehsv', preview_path=prev)
            items = json.loads(out.read_text())
            self.assertGreater(res['black'], 5)
            self.assertEqual(res['gray'], 0)
            self.assertEqual(res['total'], len(items))
            self.assertTrue(prev.is_file())
            self.assertTrue(all(s['color'] == 'black' for s in items))
            labels = [s['label'] for s in items]
            self.assertEqual(len(labels), len(set(labels)))

            plan = strokes(str(out))
            lengths = [np.linalg.norm(np.diff(xy * [136, 108], axis=0), axis=1).sum() for _, _, xy in plan]
            self.assertGreaterEqual(min(lengths), 3.8)
            self.assertAlmostEqual(res['estimated_minutes'], estimate_minutes(items), places=2)
            self.assertLess(res['estimated_minutes'], 20.0)

    def test_non_square_image_is_not_stretched(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / 'wide.png', Path(tmp) / 'wide.json'
            img = Image.new('RGB', (800, 400), 'white')
            ImageDraw.Draw(img).ellipse((250, 50, 550, 350), outline='black', width=8)
            img.save(src)
            convert_portrait(src, out, style='ehsv')
            pts = np.concatenate([np.asarray(s['points']) for s in json.loads(out.read_text())])
            span = np.ptp(pts, axis=0)
            self.assertAlmostEqual(span[0] / span[1], 1.0, delta=0.2)

    def test_ehsv_is_registered_across_modules(self):
        from portrait import convert, gui
        self.assertIn('ehsv', convert.STYLES)
        self.assertIn('ehsv', gui.STYLES)


if __name__ == '__main__':
    unittest.main()
