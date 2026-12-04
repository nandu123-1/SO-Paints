import json
import math
import tempfile
import unittest
from pathlib import Path

from portrait.convert import estimate_minutes
from portrait.path import strokes
from portrait.playback import SAMPLE_S, clock, locate, timeline, total


class Timeline(unittest.TestCase):
    def test_one_stroke_moves_and_timing(self):
        moves = timeline([[(10.0, 0.0), (20.0, 0.0)]])
        self.assertEqual([m.kind for m in moves], ['travel', 'down', 'draw', 'up', 'travel'])
        # 10 mm travel = 4 samples, lift/drop 8 mm = 4 each, 10 mm line = 4, 20 mm home = 8, +1 start.
        self.assertAlmostEqual(total(moves), (1 + 4 + 4 + 4 + 4 + 8) * SAMPLE_S)

    def test_total_matches_the_drawing_time_estimate(self):
        items = [{'color': 'black', 'label': f'black-{i:03d}',
                  'points': [[0.1 + 0.05 * i, 0.2], [0.3 + 0.05 * i, 0.6], [0.5, 0.9]]} for i in range(6)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 's.json'
            path.write_text(json.dumps(items))
            box = (136.0, 108.0)
            placed = strokes(str(path), size_mm=box)
        mm = [[(x * box[0], y * box[1]) for x, y in xy] for _c, _l, xy in placed]
        self.assertAlmostEqual(total(timeline(mm)) / 60.0, estimate_minutes(items, size_mm=box), places=6)

    def test_locate_follows_the_pen(self):
        moves = timeline([[(10.0, 0.0), (20.0, 0.0)]])
        draw = next(m for m in moves if m.kind == 'draw')
        i, pos, down = locate(moves, (draw.t0 + draw.t1) / 2)
        self.assertEqual(moves[i].kind, 'draw')
        self.assertTrue(down)
        self.assertAlmostEqual(pos[0], 15.0)
        _, start, down0 = locate(moves, 0.0)
        self.assertFalse(down0)
        _, end, _ = locate(moves, total(moves) + 5)
        self.assertTrue(math.isclose(end[0], 0.0) and math.isclose(end[1], 0.0))  # back home

    def test_empty_and_clock(self):
        self.assertEqual(len(timeline([[(1.0, 1.0)]])), 1)  # single points are skipped, only the return
        self.assertEqual(locate([], 3.0)[0], -1)
        self.assertEqual(clock(125.4), '2:05')


if __name__ == '__main__':
    unittest.main()
