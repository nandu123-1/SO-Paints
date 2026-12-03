import base64
import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from portrait import gemini


def png_bytes(color=(10, 10, 10)):
    buf = io.BytesIO()
    Image.new('RGB', (8, 8), color).save(buf, format='PNG')
    return buf.getvalue()


def photo(tmp):
    p = Path(tmp) / 'photo.png'
    Image.new('RGB', (40, 30), (200, 150, 120)).save(p)
    return p


class GeminiClient(unittest.TestCase):
    def test_finds_the_image_in_either_reply_layout(self):
        data = base64.b64encode(png_bytes()).decode()
        interactions = {'outputs': [{'type': 'text', 'text': 'here'}, {'type': 'image', 'mime_type': 'image/png', 'data': data}]}
        classic = {'candidates': [{'content': {'parts': [{'text': 'ok'}, {'inlineData': {'mimeType': 'image/png', 'data': data}}]}}]}
        for reply in (interactions, classic):
            mime, raw = gemini._find_image(reply)
            self.assertEqual(mime, 'image/png')
            self.assertEqual(raw, png_bytes())
        self.assertIsNone(gemini._find_image({'candidates': [{'content': {'parts': [{'text': 'refused'}]}}]}))

    def test_stylize_saves_the_returned_image_and_sends_the_photo(self):
        sent = {}

        def fake_post(url, body, headers, timeout):
            sent.update(url=url, body=body, headers=headers)
            return {'output_image': {'mime_type': 'image/png', 'data': base64.b64encode(png_bytes()).decode()}}

        with tempfile.TemporaryDirectory() as tmp, patch.object(gemini, '_post', fake_post):
            out = gemini.stylize(photo(tmp), Path(tmp) / 'ink.png', key='test-key')
            self.assertEqual(out.read_bytes(), png_bytes())
        self.assertTrue(sent['url'].endswith('/interactions'))
        self.assertEqual(sent['headers']['x-goog-api-key'], 'test-key')
        image = [p for p in sent['body']['input'] if p['type'] == 'image'][0]
        self.assertEqual(image['mime_type'], 'image/jpeg')
        self.assertTrue(base64.b64decode(image['data']).startswith(b'\xff\xd8'))  # a JPEG

    def test_falls_back_to_generate_content_when_interactions_is_missing(self):
        calls = []

        def fake_post(url, body, headers, timeout):
            calls.append(url)
            if url.endswith('/interactions'):
                raise urllib.error.HTTPError(url, 404, 'Not Found', {}, io.BytesIO(b'{}'))
            return {'candidates': [{'content': {'parts': [{'inlineData': {'mimeType': 'image/png',
                                                                           'data': base64.b64encode(png_bytes()).decode()}}]}}]}

        with tempfile.TemporaryDirectory() as tmp, patch.object(gemini, '_post', fake_post):
            gemini.stylize(photo(tmp), Path(tmp) / 'ink.png', key='k', model='m')
        self.assertTrue(calls[1].endswith('/models/m:generateContent'))

    def test_clear_errors_without_key_and_on_refusal(self):
        with patch.dict('os.environ', {}, clear=True), patch.object(gemini, 'KEY_FILE', Path('/nonexistent/key')):
            with self.assertRaisesRegex(RuntimeError, 'GEMINI_API_KEY'):
                gemini.api_key()
        with tempfile.TemporaryDirectory() as tmp, patch.object(gemini, '_post', lambda *a: {'outputs': []}):
            with self.assertRaisesRegex(RuntimeError, 'no image'):
                gemini.stylize(photo(tmp), Path(tmp) / 'ink.png', key='k')

    def test_http_error_message_does_not_leak_the_key(self):
        body = json.dumps({'error': {'message': 'API key not valid'}}).encode()

        def fake_post(url, body_, headers, timeout):
            raise urllib.error.HTTPError(url, 403, 'Forbidden', {}, io.BytesIO(body))

        with tempfile.TemporaryDirectory() as tmp, patch.object(gemini, '_post', fake_post):
            with self.assertRaises(RuntimeError) as ctx:
                gemini.stylize(photo(tmp), Path(tmp) / 'ink.png', key='secret-key-123')
        self.assertIn('403', str(ctx.exception))
        self.assertNotIn('secret-key-123', str(ctx.exception))


if __name__ == '__main__':
    unittest.main()


class GeminiStyle(unittest.TestCase):
    def test_gemini_style_stylizes_then_traces_into_black_and_green(self):
        from portrait.convert import convert_portrait
        from portrait.path import strokes

        def fake_stylize(image_path, out_path, **_kw):
            self.assertIn('neutral mid-grey ink', _kw['prompt'])
            # Stand-in for the Gemini reply: an ink drawing with black lines and green hatching.
            img = Image.new('RGB', (600, 500), (246, 240, 226))
            from PIL import ImageDraw
            d = ImageDraw.Draw(img)
            d.ellipse((200, 100, 400, 330), outline=(15, 15, 15), width=6)
            for x in range(40, 180, 18):
                d.line((x, 120, x + 60, 300), fill=(80, 150, 90), width=4)
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            img.save(out_path)
            return Path(out_path)

        with tempfile.TemporaryDirectory() as tmp, patch.object(gemini, 'stylize', fake_stylize):
            out = Path(tmp) / 'p' / 'strokes.json'
            result = convert_portrait(photo(tmp), out, style='gemini')
            items = json.loads(out.read_text())
            self.assertTrue((Path(tmp) / 'p' / 'strokes_gemini.png').is_file())  # kept for checking
            colours = {s['color'] for s in items}
            self.assertEqual(colours, {'black', 'green'})
            self.assertLess(result['estimated_minutes'], 20.0)
            strokes(str(out))

    def test_gui_gemini_web_prompt_matches_gemini_prompt(self):
        from portrait import gui

        self.assertEqual(gui.gemini_web_prompt(), gemini.PROMPT)
        self.assertEqual(gui.gemini_web_prompt('high'), gemini.DETAIL_PROMPT)
        self.assertIn('black ink', gui.gemini_web_prompt())
        self.assertIn('trace', gui.STYLES)
