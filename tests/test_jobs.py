from contextlib import chdir, contextmanager, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from portrait import gui, hardware, jobs
from portrait.path import virtual_grid


class DrawingJobs(unittest.TestCase):
    def test_job_keeps_its_artwork_layout_and_colour_progress(self):
        @contextmanager
        def fake_connection(port, robot_id):
            yield object(), 'motor-calibration', np.full(5, 180.0)

        with TemporaryDirectory() as directory, chdir(directory), redirect_stdout(StringIO()):
            paper = [136, 108]
            grid = virtual_grid()
            robot = Path('local/arm')
            robot.mkdir(parents=True)
            for color in ('black', 'green'):
                (robot / f'{color}.json').write_text(json.dumps({
                    'schema': 1, 'source': 'hand-taught', 'id': 'arm', 'color': color,
                    'calibration': 'motor-calibration', 'paper_mm': paper, 'grid': grid.tolist(),
                }))
            source = Path('original.json')
            source.write_text(json.dumps([
                {'color': color, 'label': f'{color}-{i}', 'points': [[0.25, y], [0.75, y]]}
                for color, i, y in (('black', 0, .1), ('black', 1, .2), ('black', 2, .3), ('green', 0, .7))
            ]))
            for name in ('demo', 'spare'):
                jobs.create(SimpleNamespace(id='arm', name=name, strokes=source, paper_size=paper,
                                            scale=.75, offset=[4., 0.]))
            source.unlink()
            demo = jobs.load('arm', 'demo')
            self.assertEqual(demo.scale, .75)

            def args(**changes):
                return SimpleNamespace(**{
                    'id': 'arm', 'port': '/dev/null', 'job': 'demo', 'color': 'black',
                    'mode': 'draw', 'count': 1, 'execute': True, **changes,
                })

            with patch.object(hardware, 'connection', fake_connection), patch.object(hardware, 'follow'):
                hardware.run(args(start=2))
                first = args(count=8)
                hardware.run(first)
                self.assertEqual((first.start, first.count), (0, 2))
                self.assertEqual(demo.status('black')['done'], [0, 1, 2])
                self.assertEqual(demo.status('green')['done'], [])
                hardware.run(args(color='green'))
                self.assertEqual(demo.status('green')['done'], [0])
                self.assertEqual(jobs.load('arm', 'spare').status('black')['done'], [])
                self.assertFalse((robot / 'logs').exists())
                saved = json.loads((robot / 'black.json').read_text())
                saved['profile_id'] = 'retaught'
                (robot / 'black.json').write_text(json.dumps(saved))
                with self.assertRaisesRegex(ValueError, 'taught profile changed'):
                    hardware.run(args())
                self.assertEqual(demo.status('black')['done'], [0, 1, 2])

            with self.assertRaisesRegex(ValueError, 'supplies the strokes'):
                demo.apply(args(strokes='different.json'))
            demo.artwork.write_text('[]')
            with self.assertRaisesRegex(ValueError, 'artwork changed'):
                jobs.load('arm', 'demo')

    def test_panel_uses_job_instead_of_live_layout_options(self):
        settings = {
            'id': 'arm', 'job': 'demo', 'color': 'black', 'mode': 'draw', 'count': '8',
            'resume': True, 'strokes': 'old.json', 'size_pct': '50',
        }
        run = gui.run_command(settings)
        self.assertIn('--job', run)
        self.assertIn('--resume', run)
        self.assertNotIn('--strokes', run)
        self.assertNotIn('--scale', run)
        sim = gui.sim_command(settings, [136, 108])
        self.assertEqual(sim[-4:], ['--id', 'arm', '--job', 'demo'])
