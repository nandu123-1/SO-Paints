"""Photo -> pen-and-ink illustration with the Gemini image model, for the 'gemini' style.

Gemini does the artistic step (a clean ink drawing of the person); the 'trace' style then turns that
drawing into robot strokes. The photo is sent to Google's Gemini API: get the person's consent first.

The API key is read from GEMINI_API_KEY, or from local/gemini_api_key (local/ is git-ignored). The
model is GEMINI_IMAGE_MODEL, default gemini-nano-banana-2.1. Only the standard library is used.
"""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_MODEL = 'gemini-nano-banana-2.1'
API = 'https://generativelanguage.googleapis.com/v1beta'
API_REVISION = '2026-05-20'
KEY_FILE = Path('local') / 'gemini_api_key'

PROMPT = (
    'Redraw this photo as a clean black ink portrait illustration on plain cream paper, drawn with a pen. '
    'Head and shoulders, the same person, face, expression, hairstyle and clothes as in the photo. '
    'Confident continuous ink outlines; hair drawn as flowing locks with parallel diagonal ink hatching; '
    'the jacket shaded with sparse parallel diagonal hatching; light facial detail (eyes, brows, nose, lips). '
    'Behind the head, a simple shape hatched with parallel GREEN pen lines (for example a heart or clover). '
    'Use only black ink and green ink. No grey wash, no solid fills, no colour shading, no text, no watermark, '
    'no background objects. Hatching lines well separated, about 1/60 of the image width apart.'
)


DETAIL_PROMPT = (
    'Create a carefully composed, recognisable head-and-shoulders portrait from this source photo, '
    'using only black ink, neutral mid-grey ink, leaf-green ink and warm orange ink on an untextured white sheet. '
    'When several people are visible, draw the primary subject with the largest clear face. '
    'Keep the same expression and preserve the individual eye, brow, nose, mouth, hair and glasses shapes. '
    'Use crisp, continuous black outlines with open white highlights. Build volume with separate curving hair strokes '
    'and parallel grey hatching in the neck, hair and clothing. Keep a little white space between neighboring lines, '
    'especially around the eyes. Add a restrained green accent and a small orange accent outside the face. '
    'Frame the full bust with modest white margins. Use simple stroke widths a drawing robot can reproduce. '
    'Avoid gradients, paper texture, seams of tiny dots, solid masses of ink, text and watermarks.'
)


def api_key(explicit: str | None = None) -> str:
    key = explicit or os.environ.get('GEMINI_API_KEY') or os.environ.get('GOOGLE_API_KEY')
    if not key and KEY_FILE.is_file():
        key = KEY_FILE.read_text().strip()
    if not key:
        raise RuntimeError('no Gemini API key: set GEMINI_API_KEY (or put the key in local/gemini_api_key), '
                           'get one at https://aistudio.google.com/apikey')
    return key


def _encode_photo(image_path: Path, max_side: int = 1536) -> tuple[str, str]:
    """JPEG bytes (base64) of the photo, at most max_side pixels, to keep the request small."""
    from .convert import _cv2, load_picture
    cv2 = _cv2()
    img = load_picture(image_path)
    h, w = img.shape[:2]
    k = min(1.0, max_side / float(max(h, w)))
    if k < 1.0:
        img = cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise RuntimeError('could not encode the photo as JPEG')
    return 'image/jpeg', base64.b64encode(buf.tobytes()).decode('ascii')


def _find_image(obj) -> tuple[str, bytes] | None:
    """The first image in a JSON reply, wherever it sits (Interactions or generateContent layout)."""
    if isinstance(obj, dict):
        inline = obj.get('inlineData') or obj.get('inline_data')
        if isinstance(inline, dict) and inline.get('data'):
            return inline.get('mimeType') or inline.get('mime_type') or 'image/png', base64.b64decode(inline['data'])
        mime = obj.get('mime_type') or obj.get('mimeType') or ''
        if obj.get('data') and (str(mime).startswith('image/') or obj.get('type') == 'image'):
            return mime or 'image/png', base64.b64decode(obj['data'])
        for value in obj.values():
            found = _find_image(value)
            if found:
                return found
    elif isinstance(obj, list):
        for value in obj:
            found = _find_image(value)
            if found:
                return found
    return None


def _post(url: str, body: dict, headers: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method='POST',
                                 headers={'Content-Type': 'application/json', **headers})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def _http_error(exc: urllib.error.HTTPError) -> str:
    try:
        detail = json.loads(exc.read().decode()).get('error', {}).get('message', '')
    except Exception:  # the body is only for the message
        detail = ''
    return f'Gemini API HTTP {exc.code}: {detail or exc.reason}'


def stylize(image_path, out_path, *, key: str | None = None, model: str | None = None,
            prompt: str = PROMPT, timeout: float = 180.0) -> Path:
    """Send the photo to Gemini, save the returned ink illustration to out_path, and return out_path."""
    key = api_key(key)
    model = model or os.environ.get('GEMINI_IMAGE_MODEL') or DEFAULT_MODEL
    mime, data = _encode_photo(Path(image_path))
    headers = {'x-goog-api-key': key}
    try:
        # Current API: Interactions.
        reply = _post(f'{API}/interactions',
                      {'model': model,
                       'input': [{'type': 'text', 'text': prompt},
                                 {'type': 'image', 'mime_type': mime, 'data': data}],
                       'response_format': {'type': 'image', 'mime_type': 'image/png'}},
                      {**headers, 'Api-Revision': API_REVISION}, timeout)
    except urllib.error.HTTPError as exc:
        if exc.code not in (400, 404):
            raise RuntimeError(_http_error(exc)) from None
        # Older API surface: generateContent with an IMAGE response modality.
        try:
            reply = _post(f'{API}/models/{model}:generateContent',
                          {'contents': [{'parts': [{'text': prompt}, {'inline_data': {'mime_type': mime, 'data': data}}]}],
                           'generationConfig': {'responseModalities': ['TEXT', 'IMAGE']}},
                          headers, timeout)
        except urllib.error.HTTPError as exc2:
            raise RuntimeError(_http_error(exc2)) from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f'cannot reach the Gemini API: {exc.reason}') from None
    found = _find_image(reply)
    if found is None:
        raise RuntimeError('Gemini returned no image (the request may have been refused); try another photo')
    _, raw = found
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(raw)
    return out
