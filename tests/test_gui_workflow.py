from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from portrait.gui import App


class ArtworkMotionTests(unittest.TestCase):
    def test_loading_artwork_resets_the_powered_batch(self):
        panel = App.__new__(App)
        panel.selected_job = object()
        panel.v = {name: Mock() for name in ('strokes', 'mode', 'start', 'count')}
        panel.b = {name: Mock() for name in ('resume', 'go_start', 'execute', 'batch_overlay')}

        panel.load_artwork('out/new/strokes.json')

        self.assertIsNone(panel.selected_job)
        panel.v['strokes'].set.assert_called_once_with('out/new/strokes.json')
        panel.v['mode'].set.assert_called_once_with('air')
        panel.v['start'].set.assert_called_once_with('0')
        panel.b['execute'].set.assert_called_once_with(False)

    def test_remaining_batch_requires_confirmation_and_preserves_the_controls(self):
        panel = App.__new__(App)
        settings = {
            'id': 'my-follower', 'port': '/dev/ttyACM0', 'color': 'black', 'mode': 'air',
            'start': '0', 'count': '1', 'strokes': '', 'z_offset': '0', 'go_start': False, 'execute': False,
        }
        panel.settings = lambda: settings.copy()
        panel.refresh = Mock()
        panel.state = {'total': 10, 'next': 3, 'done': [0, 1, 2, 6]}
        panel.launch = Mock()
        dialog = Mock()
        dialog.askokcancel.side_effect = [False, True]

        with patch.dict('sys.modules', tkinter=SimpleNamespace(messagebox=dialog)):
            panel.draw_all()
            panel.launch.assert_not_called()
            panel.draw_all()

        self.assertFalse(settings['execute'])
        self.assertEqual(settings['mode'], 'air')
        self.assertIn('strokes 3–5', dialog.askokcancel.call_args.args[1])
        cmd, = panel.launch.call_args.args
        self.assertIn('--execute', cmd)
        self.assertIn('--resume', cmd)
