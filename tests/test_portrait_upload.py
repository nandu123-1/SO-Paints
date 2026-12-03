import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from portrait.cartoon import Face, find_portrait, lift_portrait_shadows
from portrait.convert import load_picture


FACE = Face(*map(np.array, ((24, 36), (48, 36), (36, 47), (28, 58), (44, 58))))


class PortraitUpload(unittest.TestCase):
    def test_jpeg_exif_orientation_and_transparent_background(self):
        with tempfile.TemporaryDirectory() as folder:
            photo = Path(folder) / 'phone.jpg'
            exif = Image.Exif()
            exif[274] = 6
            Image.new('RGB', (80, 40), (30, 50, 100)).save(photo, exif=exif)
            self.assertEqual(load_picture(photo).shape, (80, 40, 3))
            overlay = Path(folder) / 'overlay.png'
            Image.new('RGBA', (50, 60), (0, 0, 0, 0)).save(overlay)
            np.testing.assert_array_equal(load_picture(overlay), 255)

    def test_sideways_source_is_returned_upright_with_its_landmarks(self):
        image = np.zeros((80, 120, 3), np.uint8)
        with (
            patch('portrait.cartoon.detect_face_any_size', return_value=None),
            patch('portrait.cartoon.detect_face', side_effect=[None, FACE]),
        ):
            upright, face = find_portrait(image)
        self.assertEqual(upright.shape, (120, 80, 3))
        np.testing.assert_allclose(face.origin, FACE.origin)

    def test_small_off_centre_subject_retains_full_image_coordinates(self):
        image = np.zeros((1000, 1800, 3), np.uint8)
        with (
            patch('portrait.cartoon.detect_face_any_size', side_effect=[None, None, FACE, None, None]),
            patch('portrait.cartoon.detect_face', return_value=None),
        ):
            same, face = find_portrait(image)
        self.assertIs(same, image)
        np.testing.assert_allclose(face.origin, FACE.origin + [756, 0])

    def test_shadow_correction_lifts_dark_tones_and_leaves_normal_light_alone(self):
        ramp = np.repeat(np.tile(np.arange(20, 120, dtype=np.uint8), (60, 1))[..., None], 3, axis=2)
        self.assertGreater(float(lift_portrait_shadows(ramp).mean()), float(ramp.mean()))
        bright = ramp + 100
        np.testing.assert_array_equal(lift_portrait_shadows(bright), bright)
