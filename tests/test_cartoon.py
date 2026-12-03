import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from portrait import cartoon, models
from portrait.convert import convert_portrait
from portrait.path import strokes


def drawn_person(glasses: bool) -> np.ndarray:
    """A plain drawn head and shoulders (BGR) with known feature positions; no detector needed."""
    img = Image.new('RGB', (760, 900), (170, 200, 225))
    d = ImageDraw.Draw(img)
    d.polygon([(90, 900), (180, 690), (580, 690), (670, 900)], fill=(35, 35, 40))  # jacket
    d.rectangle((330, 600, 430, 720), fill=(214, 172, 146))  # neck
    d.ellipse((230, 230, 530, 640), fill=(224, 182, 156))  # face
    d.chord((215, 150, 545, 470), 180, 360, fill=(60, 50, 45))  # hair
    for cx in (320, 440):
        d.ellipse((cx - 30, 390, cx + 30, 420), fill=(250, 250, 250))
        d.ellipse((cx - 11, 394, cx + 11, 416), fill=(30, 25, 25))
        d.line((cx - 40, 355, cx + 40, 350), fill=(55, 40, 35), width=9)  # brow
        if glasses:
            d.rectangle((cx - 58, 375, cx + 58, 440), outline=(15, 15, 15), width=3)
    if glasses:
        d.line((322 + 36, 380, 438 - 36, 380), fill=(15, 15, 15), width=3)
    d.line((335, 548, 425, 548), fill=(120, 50, 50), width=6)  # mouth
    rgb = np.asarray(img)
    return np.ascontiguousarray(rgb[..., ::-1])


FACE = cartoon.Face(np.array([320.0, 405.0]), np.array([440.0, 405.0]), np.array([380.0, 490.0]),
                    np.array([335.0, 548.0]), np.array([425.0, 548.0]))


class CartoonStyle(unittest.TestCase):
    def test_model_ships_with_the_package(self):
        self.assertTrue(cartoon.MODEL.is_file())
        self.assertGreater(cartoon.MODEL.stat().st_size, 100_000)

    def test_face_frame_round_trips(self):
        pts = np.array([[100.0, 50.0], [400.0, 700.0]])
        np.testing.assert_allclose(FACE.img(FACE.uv(pts)), pts, atol=1e-9)
        np.testing.assert_allclose(FACE.uv(FACE.eye_b), [0.5, 0.0], atol=1e-12)

    def test_cartoon_strokes_from_landmarks(self):
        notes = {}
        black, gray = cartoon.cartoon_portrait_paths(drawn_person(glasses=False), max_black=260, face=FACE, notes=notes)
        self.assertEqual(gray, [])
        self.assertFalse(notes['glasses'])
        self.assertGreater(len(black), 15)
        pts = np.concatenate([np.asarray(p) for p in black])
        self.assertTrue(np.all((pts >= 0) & (pts <= 1)))
        # The jaw outline reaches the drawn chin (y=640) within a few pixels in the cropped frame.
        self.assertGreater(notes['chin_v'], 1.5)
        self.assertLess(notes['chin_v'], 2.3)

    def test_glasses_are_found_and_drawn(self):
        # The classic detector (no parsing model): a thin dark frame across both eyes and the bridge.
        notes = {}
        with patch.object(cartoon, 'parse_face', return_value=None):
            cartoon.cartoon_portrait_paths(drawn_person(glasses=True), max_black=260, face=FACE, notes=notes)
        self.assertTrue(notes['glasses'])
        self.assertFalse(notes['parsing'])

    def test_crop_keeps_landmarks_on_the_face(self):
        bgr = drawn_person(glasses=False)
        crop, face = cartoon.crop_to_bust(bgr, FACE)
        self.assertEqual(crop.shape[1], 760)
        # Eye distance scales with the crop; a landmark still lands on the same feature colour.
        x, y = np.round(face.eye_a).astype(int)
        self.assertLess(int(crop[y, x].sum()), 150)  # the dark pupil

    def test_convert_without_a_detectable_face_still_draws(self):
        with tempfile.TemporaryDirectory() as tmp:
            image, out = Path(tmp) / 'p.png', Path(tmp) / 'p.json'
            Image.fromarray(drawn_person(glasses=False)[..., ::-1]).save(image)
            result = convert_portrait(image, out, style='cartoon', preview_path=Path(tmp) / 'p.png.preview.png')
            items = json.loads(out.read_text())
            self.assertIn(result['face'], ('detected', 'source contours'))
            self.assertTrue(items)
            self.assertTrue(all(s['color'] == 'black' for s in items))
            self.assertLess(result['estimated_minutes'], 20.0)
            strokes(str(out))  # fits the sheet

    def test_jensen_style_outputs_black_gray_and_green_heart(self):
        with tempfile.TemporaryDirectory() as tmp:
            image, out = Path(tmp) / 'p.png', Path(tmp) / 'jensen.json'
            Image.fromarray(drawn_person(glasses=False)[..., ::-1]).save(image)
            result = convert_portrait(image, out, style='jensen', preview_path=Path(tmp) / 'jensen.png')
            items = json.loads(out.read_text())
            colours = {s['color'] for s in items}
            self.assertIn('black', colours)
            self.assertIn('green', colours)
            self.assertGreater(result['black'], 10)
            self.assertGreater(result['green'], 5)
            strokes(str(out))


class ParsedCartoon(unittest.TestCase):
    def test_crop_coordinates_round_trip(self):
        p = cartoon.Parse(np.zeros((512, 512), np.uint8), np.array([0.1, 0.3]), 2.5)
        px = np.array([[0.0, 0.0], [255.0, 400.0], [511.0, 511.0]])
        uv = p.uv(px)
        np.testing.assert_allclose(uv[0], [0.1 - 2.5 + 2.5 / 512, 0.3 - 2.5 + 2.5 / 512])
        self.assertTrue(np.all(p.lookup(uv) == 0))
        self.assertEqual(int(p.lookup(np.array([9.0, 9.0]))), -1)  # outside the crop

    @unittest.skipUnless(models.available('face_parsing'), 'run python -m portrait fetch-models')
    def test_parsing_model_runs_on_the_aligned_crop(self):
        p = cartoon.parse_face(drawn_person(glasses=False), FACE, 0.0)
        self.assertEqual(p.labels.shape, (512, 512))
        self.assertTrue(set(np.unique(p.labels)) <= set(range(19)))
        notes = {}
        black, _ = cartoon.cartoon_portrait_paths(drawn_person(glasses=False), max_black=260, face=FACE, notes=notes)
        self.assertTrue(notes['parsing'])
        self.assertGreater(len(black), 10)

    @unittest.skipUnless(models.available('lineart'), 'run python -m portrait fetch-models')
    def test_lineart_model_marks_drawn_edges(self):
        from portrait.convert import lineart_darkness
        bgr = drawn_person(glasses=False)
        dark = lineart_darkness(bgr)
        self.assertEqual(dark.shape, bgr.shape[:2])
        # The jacket's edge is a line; the middle of the flat background is paper.
        self.assertGreater(float(dark[690:710, 170:200].max()), 0.2)
        self.assertLess(float(dark[60:120, 40:120].mean()), 0.1)


class ModelFetch(unittest.TestCase):
    def test_wrong_checksum_is_refused_and_nothing_is_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'served.onnx'
            src.write_bytes(b'not the model')
            fake = models.Model('fake.onnx', src.as_uri(), '0' * 64, len(b'not the model'), 'test')
            with patch.object(models, 'DIR', Path(tmp) / 'models'), patch.dict(models.MODELS, {'fake': fake}):
                with self.assertRaisesRegex(RuntimeError, 'checksum'):
                    models.fetch(['fake'], log=lambda _m: None)
                self.assertFalse(models.path('fake').exists())
                self.assertEqual(list((Path(tmp) / 'models').iterdir()), [])

    def test_good_file_is_installed(self):
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            data = b'model bytes'
            src = Path(tmp) / 'served.onnx'
            src.write_bytes(data)
            fake = models.Model('fake.onnx', src.as_uri(), hashlib.sha256(data).hexdigest(), len(data), 'test')
            with patch.object(models, 'DIR', Path(tmp) / 'models'), patch.dict(models.MODELS, {'fake': fake}):
                models.fetch(['fake'], log=lambda _m: None)
                self.assertTrue(models.available('fake'))


if __name__ == '__main__':
    unittest.main()
