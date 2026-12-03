import base64
import io
import json
import tempfile
import threading
import unittest
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

from portrait import convert, gui, remote


def _png_bytes(color=(10, 10, 10)):
    buf = io.BytesIO()
    Image.new('RGB', (16, 16), color).save(buf, format='PNG')
    return buf.getvalue()


def _photo(tmp):
    p = Path(tmp) / 'photo.png'
    Image.new('RGB', (48, 36), (200, 150, 120)).save(p)
    return p


class RemoteConfigAndClientTests(unittest.TestCase):
    def test_styles_include_remote(self):
        self.assertIn('remote', convert.STYLES)
        self.assertIn('remote', gui.STYLES)

    def test_url_and_token_resolution_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            url_file = Path(tmp) / 'remote_url'
            tok_file = Path(tmp) / 'remote_token'
            with (
                patch.dict('os.environ', {}, clear=True),
                patch.object(remote, 'URL_FILE', url_file),
                patch.object(remote, 'TOKEN_FILE', tok_file),
            ):
                with self.assertRaisesRegex(RuntimeError, 'no remote GPU server URL'):
                    remote.server_url()
                with self.assertRaisesRegex(RuntimeError, 'invalid remote server URL'):
                    remote.server_url('ftp://bad.example.com')

                remote.save_config('https://abc.trycloudflare.com/', token='tok-123')
                self.assertEqual(remote.server_url(), 'https://abc.trycloudflare.com')
                self.assertEqual(remote.auth_token(), 'tok-123')

                # Two-line URL file fallback for token when TOKEN_FILE is absent.
                tok_file.unlink()
                url_file.write_text('https://xyz.trycloudflare.com/\nsec-tok\n')
                self.assertEqual(remote.server_url(), 'https://xyz.trycloudflare.com')
                self.assertEqual(remote.auth_token(), 'sec-tok')

    def test_http_error_never_leaks_bearer_token(self):
        body = json.dumps({'error': {'message': 'unauthorized'}}).encode()

        def fake_post(url, req_body, headers, timeout):
            raise urllib.error.HTTPError(url, 401, 'Unauthorized', {}, io.BytesIO(body))

        with tempfile.TemporaryDirectory() as tmp, patch.object(remote, '_post', fake_post):
            with self.assertRaises(RuntimeError) as ctx:
                remote.stylize(_photo(tmp), Path(tmp) / 'ink.png', url='https://example.com', token='super-secret-tok')
        self.assertIn('401', str(ctx.exception))
        self.assertNotIn('super-secret-tok', str(ctx.exception))

    def test_stylize_roundtrip_over_local_http(self):
        received = {}
        expected_png = _png_bytes((240, 240, 240))

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                received['path'] = self.path
                received['auth'] = self.headers.get('Authorization')
                length = int(self.headers.get('Content-Length', '0'))
                received['payload'] = json.loads(self.rfile.read(length).decode())
                out = json.dumps({'image': base64.b64encode(expected_png).decode(), 'mime_type': 'image/png'}).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def log_message(self, *_args):
                pass

        srv = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                out = remote.stylize(
                    _photo(tmp),
                    Path(tmp) / 'ink.png',
                    url=f'http://127.0.0.1:{port}',
                    token='tok-xyz',
                )
                self.assertEqual(out.read_bytes(), expected_png)
        finally:
            srv.shutdown()
            srv.server_close()

        self.assertEqual(received['path'], '/stylize')
        self.assertEqual(received['auth'], 'Bearer tok-xyz')
        self.assertEqual(received['payload']['mime_type'], 'image/jpeg')
        self.assertTrue(base64.b64decode(received['payload']['image']).startswith(b'\xff\xd8'))

    def test_convert_remote_stylizes_then_traces(self):
        from portrait.path import strokes

        def fake_stylize(image_path, out_path, **_kw):
            self.assertIn('neighboring lines', _kw['prompt'])
            img = Image.new('RGB', (400, 320), (246, 240, 226))
            d = ImageDraw.Draw(img)
            d.ellipse((120, 60, 280, 240), outline=(15, 15, 15), width=5)
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            img.save(out_path)
            return Path(out_path)

        with tempfile.TemporaryDirectory() as tmp, patch.object(remote, 'stylize', fake_stylize):
            out = Path(tmp) / 'p' / 'strokes.json'
            result = convert.convert_portrait(_photo(tmp), out, style='remote')
            self.assertTrue((Path(tmp) / 'p' / 'strokes_remote.png').is_file())
            self.assertGreater(result['black'], 0)
            strokes(str(out))


if __name__ == '__main__':
    unittest.main()
