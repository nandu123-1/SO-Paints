"""Claude draws the portrait: the 'claude' quality.

The photo goes to the Claude API (vision) with the drawing rules of this robot; Claude answers with
the strokes themselves as JSON (constrained by a schema, so the reply always parses), and the usual
planner draws them with the SO-101. This is how the bundled Jensen drawing was made, now per photo.

Credentials: the SDK's own lookup (ANTHROPIC_API_KEY, or a profile from `ant auth login`), or the
key in local/anthropic_api_key (local/ is git-ignored). Model: CLAUDE_ART_MODEL, default
claude-opus-5-5. Each picture is one request; the photo is sent to Anthropic.
"""

from __future__ import annotations

import base64
import json
import os
import sys
from pathlib import Path

DEFAULT_MODEL = 'claude-opus-5-5'
KEY_FILE = Path('local') / 'anthropic_api_key'
CANVAS = 1000  # the longer side of the drawing canvas Claude works on, in canvas units
COLOURS = ('black', 'gray', 'green', 'orange')
NOT_SIGNED_IN = ('Claude API: not signed in. Run `ant auth login` (or set ANTHROPIC_API_KEY, '
                 'or put a key in local/anthropic_api_key)')

SYSTEM = (
    'You are the artist behind a robot arm that draws portraits with a pen on paper. You look at a photo '
    'and draw the person as a clean, recognisable line portrait. You only describe pen strokes; the robot '
    'draws them exactly as given, in the order given.'
)


def _rules(width: int, height: int, colours: tuple[str, ...], unit_mm: float) -> str:
    gap = max(6, round(2.6 / unit_mm))
    shortest = max(6, round(3.5 / unit_mm))
    return f"""Draw this person as a pen portrait on a canvas {width} wide and {height} tall (x to the right, y down, origin top left). Use the whole picture's framing.

Drawing rules for the robot:
- Each stroke is one continuous pen-down line: a list of points, joined by straight segments. Put points every 8-20 units along curves so they look smooth.
- Capture the likeness: head and jaw outline, hairline and hair shape with a few flowing locks, ears, brows, eyes (lids and iris), nose (side and nostrils), lips, glasses if worn, neck, collar and shoulders.
- Keep lines clean and confident; no scribbles, no tiny jitter, no shading by scribbling.
- Any hatching (hair, shadows, dark clothes) uses parallel lines at least {gap} units apart.
- No stroke shorter than {shortest} units. Leave the background empty.
- About 80-220 strokes in total.
- Order the strokes so the pen travels little between them.
- Colours: use only {', '.join(colours)}{' (black for everything)' if colours == ('black',) else ''}.
- Label each stroke with the part it draws (for example "jaw", "left eye", "hair hatching")."""


def _schema(colours: tuple[str, ...]) -> dict:
    point = {'type': 'object', 'properties': {'x': {'type': 'number'}, 'y': {'type': 'number'}},
             'required': ['x', 'y'], 'additionalProperties': False}
    stroke = {'type': 'object',
              'properties': {'part': {'type': 'string'}, 'color': {'type': 'string', 'enum': list(colours)},
                             'points': {'type': 'array', 'items': point}},
              'required': ['part', 'color', 'points'], 'additionalProperties': False}
    return {'type': 'object', 'properties': {'strokes': {'type': 'array', 'items': stroke}},
            'required': ['strokes'], 'additionalProperties': False}


def _client():
    import anthropic
    key = None if os.environ.get('ANTHROPIC_API_KEY') else (KEY_FILE.read_text().strip() if KEY_FILE.is_file() else None)
    return anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()


def _encode(image_path: Path, max_side: int = 1568) -> tuple[str, int, int]:
    from .convert import _cv2
    cv2 = _cv2()
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f'Could not read image: {image_path}')
    h, w = img.shape[:2]
    k = min(1.0, max_side / float(max(h, w)))
    if k < 1.0:
        img = cv2.resize(img, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError('could not encode the photo as JPEG')
    return base64.standard_b64encode(buf.tobytes()).decode('ascii'), w, h


def to_items(strokes: list[dict], width: int, height: int, colours: tuple[str, ...]) -> list[dict]:
    """Claude's strokes as portrait items: points on the canvas, normalised by its longer side."""
    norm = float(max(width, height))
    items, count = [], {c: 0 for c in colours}
    for stroke in strokes:
        color = stroke.get('color') if stroke.get('color') in colours else colours[0]
        pts = []
        for p in stroke.get('points', []):
            x, y = float(p['x']), float(p['y'])
            if x == x and y == y:  # drop NaN
                pts.append([round(min(max(x, 0.0), width) / norm, 5), round(min(max(y, 0.0), height) / norm, 5)])
        pts = [p for i, p in enumerate(pts) if i == 0 or p != pts[i - 1]]
        if len(pts) < 2:
            continue
        items.append({'color': color, 'label': f'{color}-{count[color]:03d}', 'points': pts})
        count[color] += 1
    return items


def claude_portrait_items(image_path, *, size_mm=None, colours: tuple[str, ...] = ('black',),
                          model: str | None = None, log=None) -> list[dict]:
    """Ask Claude to draw the photo; returns stroke items ready for the planner."""
    try:
        import anthropic
    except ImportError as exc:
        raise RuntimeError('the claude quality needs the anthropic package: pip install anthropic') from exc
    from .path import resolve_size

    log = log or (lambda msg: print(msg, file=sys.stderr, flush=True))
    colours = tuple(c for c in colours if c in COLOURS) or ('black',)
    data, w, h = _encode(Path(image_path))
    width, height = (CANVAS, max(1, round(CANVAS * h / w))) if w >= h else (max(1, round(CANVAS * w / h)), CANVAS)
    box = resolve_size(size_mm)
    unit_mm = float(min((box - [min(10.0, b * 0.1) for b in box]) / [width, height]))
    model = model or os.environ.get('CLAUDE_ART_MODEL') or DEFAULT_MODEL
    log(f'claude: {model} is drawing the portrait (usually a minute or two)...')
    try:
        with _client().beta.messages.stream(
            model=model,
            max_tokens=64000,
            # On a refusal the API re-runs the request on a fallback model chosen by refusal category.
            betas=['server-side-fallback-2026-07-01'],
            fallbacks='default',
            thinking={'type': 'adaptive'},
            output_config={'effort': 'high', 'format': {'type': 'json_schema', 'schema': _schema(colours)}},
            system=SYSTEM,
            messages=[{'role': 'user', 'content': [
                {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/jpeg', 'data': data}},
                {'type': 'text', 'text': _rules(width, height, colours, unit_mm)},
            ]}],
        ) as stream:
            message = stream.get_final_message()
    except anthropic.AuthenticationError:
        raise RuntimeError(NOT_SIGNED_IN) from None
    except TypeError as exc:  # no credentials at all: the SDK refuses before sending anything
        if 'authentication' not in str(exc):
            raise
        raise RuntimeError(NOT_SIGNED_IN) from None
    except anthropic.PermissionDeniedError as exc:
        raise RuntimeError(f'Claude API: permission denied ({exc.message})') from None
    except anthropic.RateLimitError:
        raise RuntimeError('Claude API: rate limited after retries; try again in a minute') from None
    except anthropic.APIStatusError as exc:
        raise RuntimeError(f'Claude API error {exc.status_code}: {exc.message}') from None
    except anthropic.APIConnectionError:
        raise RuntimeError('Claude API: cannot connect; check the network') from None
    if message.stop_reason == 'refusal':
        why = getattr(message.stop_details, 'explanation', None) if message.stop_details else None
        raise RuntimeError(f'Claude declined to draw this picture{": " + why if why else ""}')
    if message.stop_reason == 'max_tokens':
        raise RuntimeError('Claude ran out of room before finishing the drawing; try again')
    text = next((b.text for b in message.content if b.type == 'text'), '')
    try:
        strokes = json.loads(text)['strokes']
    except (ValueError, KeyError, TypeError) as exc:
        raise RuntimeError('Claude returned an unreadable drawing; try again') from exc
    items = to_items(strokes, width, height, colours)
    if not items:
        raise RuntimeError('Claude returned no usable strokes; try another photo')
    log(f'claude: {len(items)} strokes ({message.usage.input_tokens} input / {message.usage.output_tokens} output tokens)')
    return items
