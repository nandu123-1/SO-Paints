import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from portrait import convert, gui
from portrait.convert import convert_portrait, estimate_minutes
from portrait.path import strokes
from portrait.trace import trace_paths


class TraceStyleTests(unittest.TestCase):
    def test_high_trace_keeps_isolated_pupil(self):
        from portrait.trace import trace_inks

        image = Image.new('RGB', (600, 420), 'white')
        draw = ImageDraw.Draw(image)
        draw.rectangle((100, 60, 500, 360), outline='black', width=5)
        draw.ellipse((296, 196, 304, 204), fill='black')
        bgr = np.asarray(image)[..., ::-1].copy()
        result = trace_inks(bgr, max_black=50, max_accent=20, detail=True)
        pupil = [path for path in result['black'] if all(abs(point[0] - .5) < .02 for point in path)]
        self.assertEqual(len(pupil), 1)
        self.assertGreater(len(pupil[0]), 12)

    def test_high_quality_keeps_all_four_inks(self):
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder) / 'four-colors.png'
            out = Path(folder) / 'strokes.json'
            image = Image.new('RGB', (600, 420), (250, 245, 233))
            draw = ImageDraw.Draw(image)
            for index, ink in enumerate(convert.INK.values()):
                y = 80 + 75 * index
                draw.line((80, y, 520, y), fill=ink, width=7)
            image.save(src)

            standard = convert_portrait(src, out, style='trace', quality='standard')
            self.assertNotIn('orange', standard)
            result = convert_portrait(src, out, style='trace')
            expected = {'black', 'gray', 'green', 'orange'}
            self.assertEqual({color for color, _, _ in strokes(out)}, expected)
            self.assertTrue(all(result[color] == 1 for color in expected))

    def test_thick_black_line_gives_single_centreline_stroke(self):
        # A 12-px thick black line on cream paper must produce ONE centreline stroke, not two outlines.
        img = Image.new('RGB', (480, 360), (250, 246, 234))
        d = ImageDraw.Draw(img)
        d.line((60, 180, 420, 180), fill=(18, 18, 18), width=12)
        bgr = np.asarray(img)[..., ::-1].copy()

        black, green = trace_paths(bgr, max_black=320, max_green=160, size_mm=(244.03, 135.22))
        self.assertEqual(len(black), 1)
        self.assertEqual(len(green), 0)
        pts = np.asarray(black[0])
        # Centreline sits along y = 180 / 480 = 0.375 and spans from ~60/480 to ~420/480.
        self.assertAlmostEqual(float(pts[:, 1].mean()), 180.0 / 480.0, delta=0.02)
        self.assertGreater(float(pts[:, 0].max() - pts[:, 0].min()), 0.65)

    def test_parallel_hatch_lines_give_matching_stroke_count(self):
        img = Image.new('RGB', (600, 450), (250, 246, 234))
        d = ImageDraw.Draw(img)
        # 6 parallel diagonal lines spaced ~36 px apart (~9-10 mm on sheet, well above 2.5 mm).
        n_lines = 6
        for i in range(n_lines):
            y0 = 60 + i * 48
            d.line((90, y0, 490, y0 - 40), fill=(25, 25, 25), width=4)
        bgr = np.asarray(img)[..., ::-1].copy()

        black, green = trace_paths(bgr, max_black=320, max_green=160, size_mm=(244.03, 135.22))
        self.assertEqual(len(black), n_lines)
        self.assertEqual(len(green), 0)

    def test_green_lines_emit_green_color_in_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'mixed.png'
            out = Path(tmp) / 'mixed.json'
            prev = Path(tmp) / 'mixed.png.preview.png'
            img = Image.new('RGB', (600, 450), (250, 246, 234))
            d = ImageDraw.Draw(img)
            d.ellipse((140, 80, 460, 380), outline=(20, 20, 20), width=6)
            for i in range(4):
                y = 120 + i * 65
                d.line((70, y, 530, y - 35), fill=(68, 152, 86), width=5)
            img.save(src)

            res = convert_portrait(src, out, style='trace', preview_path=prev, size_mm=(244.03, 135.22))
            items = json.loads(out.read_text())
            self.assertGreater(res['black'], 0)
            self.assertGreater(res['green'], 0)
            self.assertEqual(res['total'], len(items))
            self.assertTrue(prev.is_file())
            colors = {s['color'] for s in items}
            self.assertEqual(colors, {'black', 'green'})
            labels = [s['label'] for s in items]
            self.assertEqual(len(labels), len(set(labels)))

            plan = strokes(str(out), size_mm=(244.03, 135.22))
            self.assertEqual(len(plan), len(items))
            # Every output point fits within normalized sheet [0, 1]^2 and survives >= 3.5 mm arm filter.
            for _, _, xy in plan:
                self.assertTrue(np.all((xy >= -1e-6) & (xy <= 1.0 + 1e-6)))
                length_mm = float(np.linalg.norm(np.diff(xy * [244.03, 135.22], axis=0), axis=1).sum())
                self.assertGreaterEqual(length_mm, 3.4)
            self.assertLess(res['estimated_minutes'], 20.0)
            self.assertAlmostEqual(res['estimated_minutes'], estimate_minutes(items, size_mm=(244.03, 135.22)), places=2)

    def test_cream_background_gives_no_strokes(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'cream.png'
            out = Path(tmp) / 'cream.json'
            Image.new('RGB', (400, 300), (250, 246, 234)).save(src)
            res = convert_portrait(src, out, style='trace')
            self.assertEqual(res['total'], 0)
            self.assertEqual(res['black'], 0)
            self.assertEqual(res['green'], 0)
            self.assertEqual(strokes(str(out)), [])

    def test_large_solid_area_becomes_fill_strokes(self):
        img = Image.new('RGB', (600, 450), (250, 246, 234))
        d = ImageDraw.Draw(img)
        d.ellipse((150, 75, 450, 375), fill=(15, 15, 15))
        bgr = np.asarray(img)[..., ::-1].copy()
        black, green = trace_paths(bgr, max_black=320, max_green=160, size_mm=(244.03, 135.22))
        self.assertGreater(len(black), 4)
        self.assertEqual(len(green), 0)

    def test_trace_style_registered_and_respects_caps(self):
        self.assertIn('trace', convert.STYLES)
        self.assertIn('trace', gui.STYLES)
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'caps.png'
            out = Path(tmp) / 'caps.json'
            img = Image.new('RGB', (600, 450), (250, 246, 234))
            d = ImageDraw.Draw(img)
            for i in range(6):
                d.line((50, 50 + i * 50, 550, 50 + i * 50), fill=(20, 20, 20), width=4)
                d.line((50, 75 + i * 50, 550, 75 + i * 50), fill=(65, 155, 85), width=4)
            img.save(src)
            res = convert_portrait(src, out, style='trace', max_black=3, max_gray=2)
            self.assertLessEqual(res['black'], 3)
            self.assertLessEqual(res['green'], 2)


if __name__ == '__main__':
    unittest.main()
