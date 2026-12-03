import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from portrait.convert import convert_portrait, estimate_minutes
from portrait.path import strokes


def synthetic_portrait(path):
    """An original shaded head-and-shoulders drawing on a cluttered background."""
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


class ProStyle(unittest.TestCase):
    def test_pro_style_is_arm_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            image, out = Path(tmp) / 'face.png', Path(tmp) / 'face.json'
            synthetic_portrait(image)
            result = convert_portrait(image, out, style='pro', preview_path=Path(tmp) / 'face_preview.png')
            items = json.loads(out.read_text())
            # Regression: GrabCut dropped the whole skin-toned face, leaving 5 strokes of hair and jacket.
            self.assertGreater(result['black'], 8)
            self.assertEqual(result['total'], len(items))
            self.assertTrue((Path(tmp) / 'face_preview.png').is_file())
            self.assertTrue(all(s['color'] in ('black', 'gray') for s in items))
            labels = [s['label'] for s in items]
            self.assertEqual(len(labels), len(set(labels)))
            # Every stroke survives the arm's ~2 mm error: nothing shorter than about 4 mm on the sheet.
            plan = strokes(str(out))
            lengths = [np.linalg.norm(np.diff(xy * [136, 108], axis=0), axis=1).sum() for _, _, xy in plan]
            self.assertGreaterEqual(min(lengths), 3.5)
            self.assertAlmostEqual(result['estimated_minutes'], estimate_minutes(items), places=2)
            self.assertLess(result['estimated_minutes'], 20.0)

    def test_estimate_grows_with_path_length(self):
        short = [{'color': 'black', 'label': 'black-000', 'points': [[0.1, 0.5], [0.2, 0.5]]},
                 {'color': 'black', 'label': 'black-001', 'points': [[0.9, 0.5], [0.95, 0.5]]}]
        longer = short + [{'color': 'black', 'label': 'black-002', 'points': [[0.1, 0.1], [0.9, 0.9], [0.1, 0.9]]}]
        self.assertGreater(estimate_minutes(short), 0)
        self.assertGreater(estimate_minutes(longer), estimate_minutes(short))


if __name__ == '__main__':
    unittest.main()
