import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from portrait import claude_art

STROKES = {'strokes': [
    {'part': 'jaw', 'color': 'black', 'points': [{'x': 300, 'y': 400}, {'x': 500, 'y': 600}, {'x': 700, 'y': 400}]},
    {'part': 'speck', 'color': 'black', 'points': [{'x': 10, 'y': 10}]},  # too short: dropped
    {'part': 'hair', 'color': 'black', 'points': [{'x': -50, 'y': 100}, {'x': 2000, 'y': 100}]},  # clamped
]}


class FakeStream:
    def __init__(self, message):
        self.message = message

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self.message


def fake_client(sent, stop_reason='end_turn', text=json.dumps(STROKES), details=None):
    message = SimpleNamespace(stop_reason=stop_reason, stop_details=details,
                              content=[SimpleNamespace(type='thinking', thinking=''), SimpleNamespace(type='text', text=text)],
                              usage=SimpleNamespace(input_tokens=1500, output_tokens=900))

    def stream(**kwargs):
        sent.update(kwargs)
        return FakeStream(message)

    return SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(stream=stream)))


def photo(tmp, size=(800, 600)):
    p = Path(tmp) / 'photo.png'
    Image.new('RGB', size, (200, 160, 130)).save(p)
    return p


class ClaudeArtist(unittest.TestCase):
    def test_request_sends_the_photo_rules_and_schema_to_opus(self):
        sent = {}
        with tempfile.TemporaryDirectory() as tmp, patch.object(claude_art, '_client', lambda: fake_client(sent)):
            items = claude_art.claude_portrait_items(photo(tmp), log=lambda _m: None)
        self.assertEqual(sent['model'], 'claude-opus-5-5')
        self.assertEqual(sent['fallbacks'], 'default')
        self.assertEqual(sent['thinking'], {'type': 'adaptive'})
        self.assertEqual(sent['output_config']['format']['type'], 'json_schema')
        content = sent['messages'][0]['content']
        self.assertEqual(content[0]['type'], 'image')
        self.assertIn('1000 wide and 750 tall', content[1]['text'])  # canvas follows the photo's shape
        self.assertEqual([i['label'] for i in items], ['black-000', 'black-001'])  # the 1-point speck is gone
        self.assertEqual(items[1]['points'], [[0.0, 0.1], [1.0, 0.1]])  # clamped to the canvas, / longer side

    def test_refusal_and_truncation_give_clear_errors(self):
        for kwargs, pattern in ((dict(stop_reason='refusal', details=SimpleNamespace(explanation='policy')), 'declined'),
                                (dict(stop_reason='max_tokens'), 'ran out of room'),
                                (dict(text='not json'), 'unreadable')):
            with tempfile.TemporaryDirectory() as tmp, \
                    patch.object(claude_art, '_client', lambda kw=kwargs: fake_client({}, **kw)):
                with self.assertRaisesRegex(RuntimeError, pattern):
                    claude_art.claude_portrait_items(photo(tmp), log=lambda _m: None)

    def test_missing_credentials_say_how_to_sign_in(self):
        def no_auth(**_kw):
            raise TypeError('Could not resolve authentication method. Expected one of api_key, auth_token')
        client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(stream=no_auth)))
        with tempfile.TemporaryDirectory() as tmp, patch.object(claude_art, '_client', lambda: client):
            with self.assertRaisesRegex(RuntimeError, 'ant auth login'):
                claude_art.claude_portrait_items(photo(tmp), log=lambda _m: None)

    def test_claude_quality_writes_a_plannable_strokes_file(self):
        from portrait.convert import convert_portrait
        from portrait.path import strokes
        with tempfile.TemporaryDirectory() as tmp, patch.object(claude_art, '_client', lambda: fake_client({})):
            out = Path(tmp) / 'p' / 'strokes.json'
            result = convert_portrait(photo(tmp), out, style='sketch', quality='claude',
                                      preview_path=Path(tmp) / 'p' / 'preview.png')
            self.assertEqual(result['artist'], 'claude')
            self.assertEqual(result['black'], 2)
            self.assertTrue((Path(tmp) / 'p' / 'preview.png').is_file())
            self.assertEqual(len(strokes(str(out))), 2)

    def test_panel_passes_the_claude_quality_for_every_style(self):
        from portrait.convert import QUALITIES
        from portrait.gui import convert_command
        self.assertIn('claude', QUALITIES)
        for style in ('sketch', 'vectorpd'):
            cmd = convert_command('in.png', 'out.json', style, quality='claude')
            self.assertEqual(cmd[cmd.index('--quality') + 1], 'claude')
        cmd = convert_command('in.png', 'out.json', 'pixel', quality='claude', pixel_grid='unused')
        self.assertNotIn('--pixel-grid', cmd)


if __name__ == '__main__':
    unittest.main()
