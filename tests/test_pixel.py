import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from portrait import convert, gui
from portrait.convert import convert_portrait, estimate_minutes
from portrait.path import strokes
from portrait.pixel import MAX_GRID, MIN_GRID, pixel_portrait_paths, validate_pixel_grid


class PixelStyleTests(unittest.TestCase):
    def test_pixel_registered_in_convert_and_gui(self):
        self.assertIn('pixel', convert.STYLES)
        self.assertIn('pixel', gui.STYLES)
        cmd = gui.convert_command('photo.png', 'strokes.json', 'pixel', pixel_grid=32)
        self.assertEqual(cmd[-2:], ['--pixel-grid', '32'])
        cmd = gui.convert_command('photo.png', 'strokes.json', 'sketch', pixel_grid=32)
        self.assertNotIn('--pixel-grid', cmd)

    def test_transparent_background_is_blank_paper(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'sprite.png'
            out = Path(tmp) / 'strokes.json'
            img = Image.new('RGBA', (160, 120), (0, 0, 0, 0))
            img.save(src)
            self.assertEqual(convert_portrait(src, out, style='pixel')['total'], 0)
            ImageDraw.Draw(img).rectangle((40, 30, 120, 90), fill=(69, 163, 90, 255))
            img.save(src)
            stats = convert_portrait(src, out, style='pixel')
            self.assertGreater(stats['green'], 0)
            self.assertEqual(stats['total'], stats['green'])
            with self.assertRaisesRegex(ValueError, '--pixel-grid requires --style pixel'):
                convert_portrait(src, out, style='sketch', pixel_grid=24)

    def test_two_colour_image_gives_strokes_in_both_colours(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'two_color.png'
            out = Path(tmp) / 'two_color.json'
            prev = Path(tmp) / 'two_color_preview.png'
            img = Image.new('RGB', (420, 320), (250, 249, 245))
            d = ImageDraw.Draw(img)
            d.rectangle((30, 40, 180, 280), fill=(20, 20, 20))
            d.rectangle((230, 40, 390, 280), fill=(69, 163, 90))
            img.save(src)

            res = convert_portrait(src, out, style='pixel', preview_path=prev)
            items = json.loads(out.read_text())
            self.assertGreater(res['black'], 0)
            self.assertGreater(res['green'], 0)
            self.assertEqual(res['total'], len(items))
            self.assertTrue(prev.is_file())
            self.assertEqual({s['color'] for s in items}, {'black', 'green'})
            labels = [s['label'] for s in items]
            self.assertEqual(len(labels), len(set(labels)))
            self.assertIn('black-000', labels)
            self.assertIn('green-000', labels)

    def test_orange_and_gray_colours_supported(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'orange_gray.png'
            out = Path(tmp) / 'orange_gray.json'
            img = Image.new('RGB', (400, 300), (255, 255, 255))
            d = ImageDraw.Draw(img)
            d.rectangle((30, 40, 170, 260), fill=(222, 117, 42))
            d.rectangle((220, 40, 370, 260), fill=(136, 136, 133))
            img.save(src)

            res = convert_portrait(src, out, style='pixel')
            items = json.loads(out.read_text())
            self.assertGreater(res['orange'], 0)
            self.assertGreater(res['gray'], 0)
            self.assertEqual({s['color'] for s in items}, {'orange', 'gray'})

    def test_light_image_gives_no_strokes(self):
        with tempfile.TemporaryDirectory() as tmp:
            for idx, bg in enumerate(((255, 255, 255), (250, 246, 234))):
                src = Path(tmp) / f'light_{idx}.png'
                out = Path(tmp) / f'light_{idx}.json'
                Image.new('RGB', (320, 240), bg).save(src)
                res = convert_portrait(src, out, style='pixel')
                self.assertEqual(res['total'], 0)
                self.assertEqual(res['black'], 0)
                self.assertEqual(res['gray'], 0)
                self.assertEqual(res['green'], 0)
                self.assertEqual(res['orange'], 0)
                self.assertEqual(strokes(str(out)), [])

    def test_grid_outside_supported_range_is_refused(self):
        for bad in (MIN_GRID - 1, MAX_GRID + 1, 0, -5, True):
            with self.assertRaises(ValueError):
                validate_pixel_grid(bad)
        self.assertEqual(validate_pixel_grid(MIN_GRID), MIN_GRID)
        self.assertEqual(validate_pixel_grid(MAX_GRID), MAX_GRID)
        self.assertEqual(validate_pixel_grid(None), 28)

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'box.png'
            out = Path(tmp) / 'box.json'
            img = Image.new('RGB', (200, 200), 'white')
            ImageDraw.Draw(img).rectangle((40, 40, 160, 160), fill='black')
            img.save(src)
            for bad in (MIN_GRID - 1, MAX_GRID + 1):
                with self.assertRaises(ValueError):
                    convert_portrait(src, out, style='pixel', pixel_grid=bad)
                proc = subprocess.run(
                    [
                        sys.executable,
                        '-m',
                        'portrait',
                        'convert',
                        str(src),
                        '--style',
                        'pixel',
                        '--pixel-grid',
                        str(bad),
                        '--out',
                        str(out),
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(proc.returncode, 0)
            res_min = convert_portrait(src, out, style='pixel', pixel_grid=MIN_GRID)
            self.assertGreater(res_min['total'], 0)
            res_max = convert_portrait(src, out, style='pixel', pixel_grid=MAX_GRID)
            self.assertGreater(res_max['total'], 0)

    def test_output_fits_sheet_and_keeps_aspect_ratio(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'wide.png'
            out = Path(tmp) / 'wide.json'
            img = Image.new('RGB', (600, 300), 'white')
            ImageDraw.Draw(img).rectangle((200, 50, 400, 250), fill='black')
            img.save(src)

            convert_portrait(src, out, style='pixel', pixel_grid=24)
            plan = strokes(str(out))
            self.assertGreater(len(plan), 0)
            for _, _, xy in plan:
                self.assertTrue(np.all((xy >= 0.0) & (xy <= 1.0)))
            raw_pts = np.concatenate([np.asarray(s['points']) for s in json.loads(out.read_text())])
            span = np.ptp(raw_pts, axis=0)
            self.assertAlmostEqual(float(span[0] / span[1]), 1.0, delta=0.25)

    def test_estimate_respects_default_and_shorter_time_budgets(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'dense.png'
            out = Path(tmp) / 'dense.json'
            img = Image.new('RGB', (420, 420), (250, 249, 245))
            d = ImageDraw.Draw(img)
            palette = [(20, 20, 20), (69, 163, 90), (136, 136, 133), (222, 117, 42)]
            step = 15
            for r in range(0, 420, step):
                for c in range(0, 420, step):
                    col = palette[((r // step) * 3 + (c // step)) % len(palette)]
                    d.rectangle((c, r, c + step - 1, r + step - 1), fill=col)
            img.save(src)

            res = convert_portrait(src, out, style='pixel')
            items = json.loads(out.read_text())
            self.assertLessEqual(res['estimated_minutes'], 35.0)
            self.assertAlmostEqual(res['estimated_minutes'], estimate_minutes(items), places=2)
            faster = convert_portrait(src, out, style='pixel', pixel_minutes=19.5)
            self.assertLessEqual(faster['estimated_minutes'], 19.5)
            self.assertLess(faster['total'], res['total'])

    def test_whole_mode_keeps_thin_coloured_lines_near_the_edges(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'design.png'
            out = Path(tmp) / 'strokes.json'
            image = Image.new('RGB', (500, 300), 'white')
            draw = ImageDraw.Draw(image)
            draw.line((15, 20, 15, 280), fill=(69, 163, 90), width=3)
            draw.line((480, 20, 480, 280), fill=(222, 117, 42), width=3)
            image.save(src)
            result = convert_portrait(src, out, style='pixel', pixel_mode='whole')
            self.assertGreater(result['green'], 0)
            self.assertGreater(result['orange'], 0)
            plan = strokes(out)
            self.assertLess(max(xy[:, 0].max() for c, _, xy in plan if c == 'green'),
                            min(xy[:, 0].min() for c, _, xy in plan if c == 'orange'))

    def test_row_runs_merged_and_serpentine_spacing_ge_2_5mm(self):
        # Single horizontal bar across the middle of the sheet: merges into 1 serpentine fill stroke
        # (plus 1 outline stroke when outline=True), with vertical/horizontal spacing >= 2.5 mm.
        img = Image.new('RGB', (400, 300), (255, 255, 255))
        ImageDraw.Draw(img).rectangle((40, 100, 360, 160), fill=(15, 15, 15))
        bgr = np.asarray(img)[..., ::-1].copy()

        by_col = pixel_portrait_paths(bgr, pixel_grid=16, outline=False)
        self.assertEqual(len(by_col['green']), 0)
        self.assertEqual(len(by_col['gray']), 0)
        self.assertEqual(len(by_col['orange']), 0)
        # 16 cells across 400 px -> bar height 60 px is ~2-3 rows, each merged into 1 serpentine polyline.
        self.assertGreaterEqual(len(by_col['black']), 2)
        self.assertLessEqual(len(by_col['black']), 4)

        items = [{'color': 'black', 'label': f'black-{i:03d}', 'points': p} for i, p in enumerate(by_col['black'])]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'bar.json'
            p.write_text(json.dumps(items))
            plan = strokes(str(p))
        for _, _, xy in plan:
            xy_mm = xy * np.array([136.0, 108.0])
            # Check spacing between consecutive parallel passes of each serpentine polyline.
            diffs = np.diff(xy_mm, axis=0)
            lens = np.hypot(diffs[:, 0], diffs[:, 1])
            # Short step segments between parallel passes are >= 2.5 mm.
            steps = lens[(lens > 0.1) & (lens < 8.0)]
            if len(steps):
                self.assertGreaterEqual(float(steps.min()), 2.45)

    def test_max_black_and_max_gray_caps(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'caps.png'
            out = Path(tmp) / 'caps.json'
            img = Image.new('RGB', (400, 400), 'white')
            d = ImageDraw.Draw(img)
            for i in range(6):
                y = 20 + i * 60
                d.rectangle((20, y, 180, y + 25), fill=(15, 15, 15))
                d.rectangle((220, y, 380, y + 25), fill=(136, 136, 133))
            img.save(src)
            res = convert_portrait(src, out, style='pixel', max_black=2, max_gray=3)
            self.assertLessEqual(res['black'], 2)
            self.assertLessEqual(res['gray'], 3)


if __name__ == '__main__':
    unittest.main()
