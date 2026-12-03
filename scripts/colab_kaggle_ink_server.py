#!/usr/bin/env python3
"""Free remote GPU ink-stylization server for Google Colab / Kaggle.

Run on a free Colab (T4) or Kaggle (P100/T4) GPU runtime. Exposes:
  GET  /health   -> {"ok": true, "device": "cuda"}
  POST /stylize  -> {"image": "<base64 PNG>", "mime_type": "image/png"}

Default tunnel uses Cloudflare Quick Tunnel (`trycloudflare.com`), which requires no
account or API key. Copy the printed URL and bearer token into your local
`local/remote_url` and `local/remote_token` (or the GUI's "Set remote GPU URL..." button)
and select `--style remote`.
"""

from __future__ import annotations

import base64
import hmac
import io
import json
import os
import re
import secrets
import shutil
import subprocess
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BASE_MODEL = os.environ.get('INK_BASE_MODEL', 'Lykon/dreamshaper-8')
CONTROLNET_MODEL = os.environ.get('INK_CONTROLNET_MODEL', 'lllyasviel/control_v11p_sd15_lineart')
ANNOTATOR_REPO = os.environ.get('INK_ANNOTATOR_REPO', 'lllyasviel/Annotators')

DEFAULT_PROMPT = (
    'monochrome black ink pen portrait line drawing on pure white paper, minimalist fineliner sketch, '
    'clean continuous ink outlines, crisp eyes nose lips, sparse diagonal pen hatching, high contrast '
    'line art, no shading, no solid black fill, no color'
)
NEGATIVE_PROMPT = (
    'color, painting, photorealistic, greyscale wash, watercolor, shading gradient, solid black fill, '
    'solid black hair, solid black suit, heavy shadows, dark background, text, watermark, blurry'
)


def _fit_size(w: int, h: int, max_side: int = 768) -> tuple[int, int]:
    k = min(1.0, max_side / float(max(w, h)))
    nw = max(256, int(round((w * k) / 8.0)) * 8)
    nh = max(256, int(round((h * k) / 8.0)) * 8)
    return nw, nh


class InkStylizer:
    """Lazy-loaded SD 1.5 + ControlNet Lineart img2img ink generator."""

    def __init__(self):
        import torch
        from controlnet_aux import LineartDetector
        from diffusers import (
            ControlNetModel,
            StableDiffusionControlNetImg2ImgPipeline,
            UniPCMultistepScheduler,
        )

        if not torch.cuda.is_available():
            raise RuntimeError(
                'CUDA GPU not detected. Enable GPU in Colab (Runtime -> Change runtime type -> T4 GPU) '
                'or Kaggle (Settings -> Accelerator -> GPU T4 / P100).'
            )

        self.torch = torch
        self.device = 'cuda'
        dtype = torch.float16
        print(f'Loading ControlNet ({CONTROLNET_MODEL}) + {BASE_MODEL} on {torch.cuda.get_device_name(0)}...')
        controlnet = ControlNetModel.from_pretrained(CONTROLNET_MODEL, torch_dtype=dtype)
        self.pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
            BASE_MODEL,
            controlnet=controlnet,
            torch_dtype=dtype,
            safety_checker=None,
            requires_safety_checker=False,
        ).to(self.device)
        self.pipe.scheduler = UniPCMultistepScheduler.from_config(self.pipe.scheduler.config)
        self.pipe.enable_attention_slicing()
        self.lineart = LineartDetector.from_pretrained(ANNOTATOR_REPO).to(self.device)
        self.lock = threading.Lock()
        print('Model ready.')

    def stylize_bytes(self, raw_bytes: bytes, prompt: str | None = None) -> bytes:
        from PIL import Image, ImageChops, ImageEnhance, ImageOps

        src = Image.open(io.BytesIO(raw_bytes)).convert('RGB')
        w, h = _fit_size(*src.size)
        resized = src.resize((w, h), Image.Resampling.LANCZOS)
        # LineartDetector rescales based on short/long edge conventions; force exact (w, h)
        # match so ControlNet latents always align with init_img latents.
        control_img = self.lineart(resized, detect_resolution=512, image_resolution=max(w, h))
        control_img = control_img.convert('RGB').resize((w, h), Image.Resampling.LANCZOS)

        # Initialize img2img from clean black lines on cream paper (instead of the dark colored photo)
        # so diffusion stays monochrome pen-and-ink line art without solid black hair/suit fills.
        inv = ImageOps.invert(control_img.convert('L'))
        inv = ImageEnhance.Contrast(inv).enhance(1.5)
        paper = Image.new('RGB', (w, h), (246, 240, 226))
        init_img = ImageChops.multiply(paper, inv.convert('RGB'))

        if not prompt or prompt.startswith('Redraw this photo'):
            text_prompt = DEFAULT_PROMPT
        else:
            text_prompt = prompt
        with self.lock, self.torch.inference_mode():
            generator = self.torch.Generator(device=self.device).manual_seed(42)
            out = self.pipe(
                prompt=text_prompt,
                negative_prompt=NEGATIVE_PROMPT,
                image=init_img,
                control_image=control_img,
                strength=0.50,
                controlnet_conditioning_scale=0.90,
                guidance_scale=8.5,
                num_inference_steps=26,
                generator=generator,
            ).images[0]

        # Normalize to crisp black ink on pure bright paper so portrait.trace extracts facial
        # details and hatching cleanly without shaded blobs.
        gray = ImageOps.autocontrast(out.convert('L'), cutoff=0.5)
        gray = gray.point(lambda v: 255 if v > 210 else v)
        clean = Image.merge('RGB', (gray, gray, gray))
        buf = io.BytesIO()
        clean.save(buf, format='PNG')
        return buf.getvalue()


def start_cloudflared(port: int) -> tuple[subprocess.Popen, str]:
    """Ensure cloudflared binary is present and open a free trycloudflare.com tunnel."""
    cf = shutil.which('cloudflared') or '/tmp/cloudflared'
    if not Path(cf).is_file():
        url = 'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64'
        print('Downloading cloudflared quick tunnel binary...')
        urllib.request.urlretrieve(url, cf)
        Path(cf).chmod(0o755)

    proc = subprocess.Popen(
        [cf, 'tunnel', '--no-autoupdate', '--url', f'http://127.0.0.1:{port}'],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    pattern = re.compile(r'https://[a-z0-9-]+\.trycloudflare\.com')
    tunnel_url = None
    assert proc.stdout is not None
    for _ in range(120):
        line = proc.stdout.readline()
        if not line:
            break
        match = pattern.search(line)
        if match:
            tunnel_url = match.group(0)
            break
    if not tunnel_url:
        raise RuntimeError('Failed to obtain trycloudflare.com tunnel URL from cloudflared output.')
    # Keep draining cloudflared output so the subprocess pipe never fills up.
    threading.Thread(target=lambda: list(proc.stdout), daemon=True).start()
    return proc, tunnel_url


def serve(port: int = 8765, use_tunnel: bool = True):
    token = os.environ.get('REMOTE_INK_TOKEN') or secrets.token_urlsafe(12)
    stylizer = InkStylizer()

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, obj: dict):
            raw = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _authorized(self) -> bool:
            if not token:
                return True
            hdr = self.headers.get('Authorization', '')
            if not hdr.startswith('Bearer '):
                return False
            return hmac.compare_digest(hdr[7:].strip(), token)

        def do_GET(self):
            if self.path in ('/', '/health'):
                return self._send_json(200, {'ok': True, 'device': stylizer.device})
            self._send_json(404, {'error': {'message': 'not found'}})

        def do_POST(self):
            if self.path != '/stylize':
                return self._send_json(404, {'error': {'message': 'not found'}})
            if not self._authorized():
                return self._send_json(401, {'error': {'message': 'invalid or missing bearer token'}})
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if length <= 0 or length > 20 * 1024 * 1024:
                    return self._send_json(400, {'error': {'message': 'invalid payload length'}})
                body = json.loads(self.rfile.read(length).decode())
                raw_img = base64.b64decode(body['image'])
                png = stylizer.stylize_bytes(raw_img, prompt=body.get('prompt'))
                return self._send_json(
                    200,
                    {'image': base64.b64encode(png).decode('ascii'), 'mime_type': 'image/png'},
                )
            except Exception as exc:
                import traceback
                traceback.print_exc()
                return self._send_json(500, {'error': {'message': str(exc)}})

        def log_message(self, fmt, *args):
            print(f'[ink-server] {fmt % args}')

    httpd = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    tunnel_proc = None
    if use_tunnel:
        tunnel_proc, public_url = start_cloudflared(port)
        print('\n' + '=' * 64)
        print('Remote Ink GPU Server is LIVE!')
        print(f'URL   : {public_url}')
        print(f'Token : {token}')
        print('\nIn Claude Paints Jensen GUI -> click "Set remote GPU URL..." and paste both.')
        print('Or run locally:')
        print(f"  printf '%s\\n' '{public_url}' > local/remote_url")
        print(f"  printf '%s\\n' '{token}' > local/remote_token")
        print('=' * 64 + '\n')
    else:
        print(f'Listening on http://127.0.0.1:{port} (token={token})')

    try:
        httpd.serve_forever()
    finally:
        if tunnel_proc is not None:
            tunnel_proc.terminate()


if __name__ == '__main__':
    serve(port=int(os.environ.get('PORT', '8765')), use_tunnel=os.environ.get('NO_TUNNEL', '') != '1')
