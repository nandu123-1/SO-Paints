"""Photo -> pen-and-ink illustration via a remote free GPU server (Colab / Kaggle), for 'remote' style.

Runs the image-to-ink pipeline on a remote notebook (for example Google Colab or Kaggle with a
free T4 / P100 GPU) exposed via a tunnel URL. Server URL is read from REMOTE_INK_URL or
local/remote_url (git-ignored). Optional bearer auth token is read from REMOTE_INK_TOKEN,
local/remote_token, or a second line in local/remote_url.
"""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from .gemini import _encode_photo, _find_image

URL_FILE = Path('local') / 'remote_url'
TOKEN_FILE = Path('local') / 'remote_token'


def _read_lines(path: Path) -> list[str]:
    if not path.is_file():
        return []
    return [line.strip() for line in path.read_text().splitlines() if line.strip() and not line.strip().startswith('#')]


def server_url(explicit: str | None = None) -> str:
    """Resolve and validate the remote ink server base URL."""
    raw = explicit or os.environ.get('REMOTE_INK_URL')
    if not raw:
        lines = _read_lines(URL_FILE)
        raw = lines[0] if lines else None
    if not raw:
        raise RuntimeError(
            'no remote GPU server URL: run scripts/colab_kaggle_ink_server.ipynb on Colab or Kaggle, '
            'then set REMOTE_INK_URL or paste the URL into local/remote_url (or use "Set remote URL…" in the GUI)'
        )
    url = raw.strip().rstrip('/')
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ('http', 'https') or not parsed.netloc:
        raise RuntimeError(f'invalid remote server URL {url!r}: expected http:// or https:// URL')
    return url


def auth_token(explicit: str | None = None) -> str | None:
    """Resolve the optional bearer token for the remote server."""
    if explicit:
        return explicit.strip() or None
    env_tok = os.environ.get('REMOTE_INK_TOKEN')
    if env_tok:
        return env_tok.strip() or None
    tok_lines = _read_lines(TOKEN_FILE)
    if tok_lines:
        return tok_lines[0]
    url_lines = _read_lines(URL_FILE)
    return url_lines[1] if len(url_lines) > 1 else None


def save_config(url: str, token: str | None = None) -> Path:
    """Persist remote URL (and optional token) in local/ so GUI and CLI reuse it."""
    clean_url = server_url(url)
    URL_FILE.parent.mkdir(parents=True, exist_ok=True)
    URL_FILE.write_text(clean_url + '\n')
    if token is not None:
        clean_tok = token.strip()
        if clean_tok:
            TOKEN_FILE.write_text(clean_tok + '\n')
            try:
                TOKEN_FILE.chmod(0o600)
            except OSError:
                pass
        elif TOKEN_FILE.is_file():
            TOKEN_FILE.unlink()
    return URL_FILE


def _post(url: str, body: dict, headers: dict, timeout: float) -> tuple[str, bytes]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        method='POST',
        headers={'Content-Type': 'application/json', **headers},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        ctype = resp.headers.get_content_type() or 'application/json'
        return ctype, resp.read()


def _extract_image(ctype: str, raw: bytes) -> bytes | None:
    if ctype.startswith('image/'):
        return raw if raw else None
    payload = json.loads(raw.decode())
    if isinstance(payload, dict) and payload.get('image'):
        return base64.b64decode(payload['image'])
    found = _find_image(payload)
    return found[1] if found else None


def _http_error(exc: urllib.error.HTTPError) -> str:
    detail = ''
    try:
        body = exc.read().decode(errors='replace')
        data = json.loads(body)
        if isinstance(data, dict):
            err = data.get('error')
            if isinstance(err, dict):
                detail = str(err.get('message') or '')
            elif err:
                detail = str(err)
            elif data.get('detail'):
                detail = str(data['detail'])
    except Exception:
        pass
    return f'Remote GPU API HTTP {exc.code}: {detail or exc.reason}'


def stylize(
    image_path,
    out_path,
    *,
    url: str | None = None,
    token: str | None = None,
    prompt: str | None = None,
    timeout: float = 180.0,
) -> Path:
    """Send photo to remote Kaggle/Colab GPU server, save ink PNG to out_path, return out_path."""
    base = server_url(url)
    tok = auth_token(token)
    mime, data = _encode_photo(Path(image_path))
    headers = {'Authorization': f'Bearer {tok}'} if tok else {}
    payload = {'image': data, 'mime_type': mime}
    if prompt:
        payload['prompt'] = prompt
    try:
        ctype, raw = _post(f'{base}/stylize', payload, headers, timeout)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(_http_error(exc)) from None
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f'cannot reach remote GPU server at {base}: {exc.reason} '
            '(check that the Colab/Kaggle cell is running and local/remote_url is current)'
        ) from None

    image_bytes = _extract_image(ctype, raw)
    if not image_bytes:
        raise RuntimeError('remote GPU server returned no image')
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(image_bytes)
    return out
