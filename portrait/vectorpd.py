"""VectorPD-style portrait: cubic Bezier strokes optimised against the photo (Liang et al., arXiv 2410.04182).

Black strokes of fixed width are fitted to the whole picture (letterboxed to 224x224) in two rounds,
as in the paper:

1. Face strokes start at points picked by farthest-point sampling on the face-parsing feature outlines
   (brows, eyes, nose, lips, face), and are optimised with CLIP (ResNet-101): a semantic loss on the
   final embedding plus a geometric L2 loss on layers 2-4.
2. Contour strokes are added at farthest-point samples of Canny edges on the person, and everything is
   optimised with the CLIP losses plus the paper's crop-based shadow loss (16 blocks).

Differences from the paper: the rasteriser is a small soft-line renderer in PyTorch instead of DiffVG
(no C++/CUDA build), round 2 leaves out the LPIPS/VGG term, and the unstated settings (learning rate,
augmentations, stroke width) follow CLIPasso, which VectorPD builds on.
"""

from __future__ import annotations

import math
import sys

import numpy as np

SIZE = 224
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def _require():
    try:
        import open_clip
        import torch
    except ImportError as exc:
        raise RuntimeError('the vectorpd style needs torch and open_clip_torch in the Python that runs the converter '
                           '(pip install open_clip_torch); the LeRobot environment behind the panel has torch') from exc
    return torch, open_clip


def _fps(points: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """Farthest-point sampling: k well-spread points (VectorPD prefers this to saliency for symmetry)."""
    if k <= 0 or len(points) == 0:
        return points[:0]
    rng = np.random.default_rng(seed)
    if len(points) <= k:
        # Fewer candidates than strokes: every point once, the rest repeated at random.
        return np.r_[points, points[rng.integers(len(points), size=k - len(points))]]
    chosen = [int(rng.integers(len(points)))]
    dist = np.linalg.norm(points - points[chosen[0]], axis=1)
    for _ in range(k - 1):
        i = int(np.argmax(dist))
        chosen.append(i)
        dist = np.minimum(dist, np.linalg.norm(points - points[i], axis=1))
    return points[chosen]


class _Renderer:
    """Differentiable soft rendering of cubic Bezier strokes: white paper, black ink, fixed width."""

    def __init__(self, torch, size: int, width_px: float, device, samples: int = 16, box=None):
        """`box` (x0, y0, side) renders only that square of the canvas, still at size x size pixels:
        a zoomed view (the face) that keeps the line width of the full canvas."""
        self.torch = torch
        x0, y0, side = (0.0, 0.0, float(size)) if box is None else box
        step = side / size
        grid = (torch.arange(size, device=device, dtype=torch.float32) + 0.5) * step
        ys, xs = torch.meshgrid(grid + y0, grid + x0, indexing='ij')
        self.pix = torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=1)  # (P, 2) canvas coordinates
        t = torch.linspace(0, 1, samples, device=device)
        self.basis = torch.stack([(1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t ** 2, t ** 3], dim=1)  # (T, 4)
        self.size, self.sigma = size, max(width_px / 2.0, 0.6 * step)

    def curves(self, ctrl):
        """(S, 4, 2) control points -> (S, T, 2) points along each curve."""
        return self.torch.einsum('tk,skd->std', self.basis, ctrl)

    def render(self, ctrl):
        torch = self.torch
        pts = self.curves(ctrl)
        a = pts[:, :-1].reshape(-1, 2)
        b = pts[:, 1:].reshape(-1, 2)
        ab = b - a
        denom = (ab * ab).sum(1).clamp_min(1e-6)
        from torch.utils.checkpoint import checkpoint

        def chunk(a_c, ab_c, denom_c):
            pa = self.pix[:, None, :] - a_c[None]
            t = ((pa * ab_c[None]).sum(-1) / denom_c[None]).clamp(0, 1)
            d2 = ((pa - t[..., None] * ab_c[None]) ** 2).sum(-1)
            return torch.exp(-d2 / (2 * self.sigma ** 2)).sum(1)

        cover = torch.zeros(self.pix.shape[0], device=ctrl.device)
        # Chunks keep the (pixels x segments) tensors small; checkpointing recomputes them in the
        # backward pass instead of holding every chunk, so 150+ strokes fit an 8 GB GPU.
        for i in range(0, a.shape[0], 384):
            args = (a[i:i + 384], ab[i:i + 384], denom[i:i + 384])
            cover = cover + (checkpoint(chunk, *args, use_reentrant=False) if ctrl.requires_grad else chunk(*args))
        ink = 1 - torch.exp(-cover)
        img = (1 - ink).reshape(1, 1, self.size, self.size)
        return img.repeat(1, 3, 1, 1)


class _ClipLoss:
    """CLIPasso-style CLIP loss: semantic (1 - cosine) on the embedding + L2 on ResNet layers 2-4."""

    def __init__(self, torch, open_clip, device, augs: int = 4, seed: int = 0):
        self.torch = torch
        self.rng = np.random.default_rng(seed)  # perspective jitter follows the seed (repeatable runs)
        model, _, _ = open_clip.create_model_and_transforms('RN101', pretrained='openai')
        self.visual = model.visual.to(device).eval()
        for p in self.visual.parameters():
            p.requires_grad_(False)
        self.mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)
        self.feats = {}
        for name in ('layer2', 'layer3', 'layer4'):
            getattr(self.visual, name).register_forward_hook(lambda _m, _i, out, n=name: self.feats.__setitem__(n, out))
        from torchvision.transforms import v2
        # torchvision's RandomPerspective writes its fill in place and breaks the gradient; the
        # perspective step is done by _random_perspective, then a differentiable resized crop.
        self.crop = v2.RandomResizedCrop(SIZE, scale=(0.7, 0.9), antialias=True)
        self.aug = lambda x: self.crop(_random_perspective(torch, x, 0.5, self.rng))
        self.augs = augs

    def encode(self, x):
        self.feats.clear()
        emb = self.visual((x - self.mean) / self.std)
        return emb, [self.feats[k] for k in ('layer2', 'layer3', 'layer4')]

    def __call__(self, sketch, photo, fc_weight: float = 0.1):
        torch = self.torch
        # The same random augmentation for both images (CLIPasso), several times per step.
        both = torch.cat([sketch, photo], dim=0)
        batch = torch.cat([both] + [self.aug(both.clone()) for _ in range(self.augs)], dim=0)
        emb, layers = self.encode(batch)
        s_emb, p_emb = emb[0::2], emb[1::2]
        semantic = (1 - torch.nn.functional.cosine_similarity(s_emb, p_emb.detach(), dim=1)).mean()
        geometric = sum(((f[0::2] - f[1::2].detach()) ** 2).mean() for f in layers)
        return fc_weight * semantic + geometric


def _random_perspective(torch, x, distortion: float, rng=None):
    """Random perspective warp of a (B, C, H, W) batch on white, the same warp for the whole batch."""
    h, w = x.shape[-2:]
    if h < 2 or w < 2:
        return x
    rng = rng if rng is not None else np.random.default_rng()
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)
    jitter = rng.uniform(0, distortion / 2, (4, 2)) * [w, h]
    dst = src + jitter * np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]])
    # Homography from output (dst) pixels to input (src) pixels.
    rows = []
    for (xd, yd), (xs, ys) in zip(dst, src):
        rows.append([xd, yd, 1, 0, 0, 0, -xs * xd, -xs * yd, xs])
        rows.append([0, 0, 0, xd, yd, 1, -ys * xd, -ys * yd, ys])
    a = np.array(rows)
    hmat = np.append(np.linalg.solve(a[:, :8], a[:, 8]), 1.0).reshape(3, 3)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    pts = np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)])
    mapped = hmat @ pts
    mx, my = mapped[0] / mapped[2], mapped[1] / mapped[2]
    grid = np.stack([mx / (w - 1) * 2 - 1, my / (h - 1) * 2 - 1], axis=-1).reshape(1, h, w, 2)
    grid = torch.tensor(grid, dtype=x.dtype, device=x.device).expand(x.shape[0], h, w, 2)
    # Zero padding of (x - 1) is white once 1 is added back: no in-place fill.
    return torch.nn.functional.grid_sample(x - 1, grid, align_corners=True) + 1


def _crop_shadow_loss(torch, sketch, photo_gray, k: int = 16):
    """VectorPD's crop-based shadow loss: blurred-tone L2 on the whole image plus a k-block term.

    photo_gray is the tone target, already stretched so light backgrounds count as paper. As written
    in the paper (and in a first version here) the block term is the mean of per-block squared
    errors, which for equal blocks is exactly the global term again. Comparing each block's average
    tone instead makes it say what the paper means: get the dark and light areas in the right places.
    """
    s = sketch[:, :1]
    blur = lambda x: torch.nn.functional.avg_pool2d(x, 9, stride=1, padding=4)
    s, p = blur(s), blur(photo_gray)
    total = ((s - p) ** 2).mean()
    n = max(1, min(SIZE, int(round(math.sqrt(max(k, 1))))))
    block_s = torch.nn.functional.adaptive_avg_pool2d(s, n)
    block_p = torch.nn.functional.adaptive_avg_pool2d(p, n)
    return total + ((block_s - block_p) ** 2).mean()


def vectorpd_strokes(bgr: np.ndarray, face=None, *, n_strokes: int = 160, face_share: float = 0.35,
                     iters: tuple[int, int] = (500, 300), width_px: float = 1.2, seed: int = 0,
                     lr: float = 0.6, length_weight: float = 0.02, log=None) -> list[np.ndarray]:
    """Fit VectorPD strokes to the whole picture; returns image-pixel polylines (one per stroke).

    The picture is letterboxed (white margins) into CLIP's 224x224 square, background included.
    With a face, about `face_share` of the strokes start on the face-parsing feature outlines (round
    1); the rest start on edges spread over the whole picture (round 2). Without one, round 1 starts
    on edges too.
    """
    torch, open_clip = _require()
    from .cartoon import FACE_PARTS, L_BROW, L_EYE, L_LIP, MOUTH, NOSE, R_BROW, R_EYE, U_LIP, parse_face
    from .convert import _cv2

    cv2 = _cv2()
    log = log or (lambda msg: print(msg, file=sys.stderr, flush=True))
    torch.manual_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cpu':
        log('vectorpd: no CUDA GPU found; this will take a long time on the CPU')

    if bgr.ndim == 2 or bgr.shape[2] == 1:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    elif bgr.shape[2] == 4:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_BGRA2BGR)
    h, w = bgr.shape[:2]
    scale = SIZE / float(max(h, w))
    sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
    ox, oy = (SIZE - sw) // 2, (SIZE - sh) // 2
    square = np.full((SIZE, SIZE, 3), 255, np.uint8)
    square[oy:oy + sh, ox:ox + sw] = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    rgb = square[..., ::-1].astype(np.float32) / 255.0
    # Canvas units: pixel (c, r) covers [c, c+1) x [r, r+1), centre c + 0.5 (as in the renderer). Image
    # pixel centres sit at integer coordinates, hence the half-pixel shifts.
    scale_xy = np.array([sw / w, sh / h])
    to_square = lambda pts: (np.asarray(pts) + 0.5) * scale_xy + [ox, oy]
    from_square = lambda pts: (np.asarray(pts) - [ox, oy]) / scale_xy - 0.5

    edges = cv2.Canny(cv2.cvtColor(square, cv2.COLOR_BGR2GRAY), 40, 110)
    if sh > 2:  # the picture's own border against the white margin is not an edge
        edges[:oy + 1], edges[oy + sh - 1:] = 0, 0
    if sw > 2:
        edges[:, :ox + 1], edges[:, ox + sw - 1:] = 0, 0
    edge_pts = np.argwhere(edges > 0)[:, ::-1].astype(np.float64) + 0.5
    if len(edge_pts) == 0:
        edge_pts = np.argwhere(np.ones((sh, sw)))[:, ::-1].astype(np.float64) + [ox + 0.5, oy + 0.5]

    feature_pts = np.zeros((0, 2))
    if face is not None:
        u0 = float(np.clip(-0.9 * face.uv(face.nose)[0], -0.45, 0.45))
        parsed = parse_face(bgr, face, u0)
        if parsed is not None:
            found = []
            for classes in ((L_BROW, R_BROW), (L_EYE, R_EYE), (NOSE,), (U_LIP, L_LIP, MOUTH), FACE_PARTS):
                m = np.isin(parsed.labels, classes).astype(np.uint8)
                outline = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
                px = np.argwhere(outline > 0)[:, ::-1]
                if len(px):
                    found.append(to_square(face.img(parsed.uv(px))))
            if found:
                feature_pts = np.concatenate(found)
                inside = ((feature_pts[:, 0] >= ox) & (feature_pts[:, 0] < ox + sw)
                          & (feature_pts[:, 1] >= oy) & (feature_pts[:, 1] < oy + sh))
                feature_pts = feature_pts[inside]
    n_strokes = max(1, int(n_strokes))
    n_first = int(round(n_strokes * face_share)) if len(feature_pts) else int(round(n_strokes / 3))
    first_starts = _fps(feature_pts if len(feature_pts) else edge_pts, max(1, n_first), seed)
    rest_starts = _fps(edge_pts, max(0, n_strokes - len(first_starts)), seed + 1)

    rng = np.random.default_rng(seed)

    def strokes_at(starts):
        # CLIPasso start: a short random curve whose first control point is the sampled point.
        ctrl = [starts]
        for _ in range(3):
            ctrl.append(ctrl[-1] + rng.normal(0, 0.05 * SIZE / 2, starts.shape))
        return torch.tensor(np.stack(ctrl, axis=1), dtype=torch.float32, device=device)

    photo = torch.tensor(rgb.transpose(2, 0, 1)[None].copy(), dtype=torch.float32, device=device)
    # Tone target for the shadow loss: a beige wall is mid-grey to a camera, and the loss then laid
    # long strokes across it. Stretch so the lighter part of the picture counts as paper.
    gray = photo.mean(dim=1, keepdim=True)
    white = torch.quantile(gray[..., oy:oy + sh, ox:ox + sw].reshape(-1), 0.6)
    photo_gray = (gray / white.clamp_min(0.05)).clamp(0, 1)
    render = _Renderer(torch, SIZE, width_px, device)
    clip_loss = _ClipLoss(torch, open_clip, device, seed=seed)
    lo = torch.tensor([ox, oy], dtype=torch.float32, device=device)
    hi = torch.tensor([ox + sw, oy + sh], dtype=torch.float32, device=device)

    # Zoomed face view: in a whole-body picture the face is ~30 of 224 pixels, too small for CLIP to
    # care about. Render that square again at 224 px and compare it with a sharp face crop.
    face_view = None
    if face is not None:
        centre = to_square(face.img(np.array([0.0, 0.45])))
        side = float(np.clip(4.6 * face.d * scale, 24.0, SIZE))
        x0, y0 = centre - side / 2
        if side < 0.8 * SIZE:
            face_render = _Renderer(torch, SIZE, width_px, device, box=(float(x0), float(y0), side))
            src = from_square([x0, y0])
            m = cv2.getAffineTransform(np.float32([src, src + [side / scale_xy[0], 0], src + [0, side / scale_xy[1]]]),
                                       np.float32([[0, 0], [SIZE, 0], [0, SIZE]]))
            crop = cv2.warpAffine(bgr, m, (SIZE, SIZE), flags=cv2.INTER_AREA, borderValue=(255, 255, 255))
            face_photo = torch.tensor(crop[..., ::-1].transpose(2, 0, 1)[None].copy() / 255.0,
                                      dtype=torch.float32, device=device)
            face_view = (face_render, face_photo)

    ctrl = strokes_at(first_starts).requires_grad_(True)
    for rnd, (count, with_shadow) in enumerate(((iters[0], False), (iters[1], True)), start=1):
        if rnd == 2 and len(rest_starts):
            ctrl = torch.cat([ctrl.detach(), strokes_at(rest_starts)], dim=0).requires_grad_(True)
        opt = torch.optim.Adam([ctrl], lr=lr)
        for step in range(count):
            opt.zero_grad()
            sketch = render.render(ctrl)
            loss = clip_loss(sketch, photo)
            if face_view is not None:
                loss = loss + clip_loss(face_view[0].render(ctrl), face_view[1])
            if with_shadow:
                loss = loss + _crop_shadow_loss(torch, sketch, photo_gray)
            # Not in the paper: a light pull toward short, simple curves, so strokes do not curl into
            # loops the arm draws badly (control-polygon length, per stroke, in crop widths).
            loss = loss + length_weight * (ctrl[:, 1:] - ctrl[:, :-1]).norm(dim=-1).sum(1).mean() / SIZE
            loss.backward()
            opt.step()
            with torch.no_grad():
                ctrl.copy_(torch.maximum(torch.minimum(ctrl, hi), lo))  # stay on the picture, not the margin
            if step % 100 == 0 or step == count - 1:
                log(f'vectorpd: round {rnd} step {step + 1}/{count} loss {float(loss.detach()):.4f}')

    with torch.no_grad():
        dense = _Renderer(torch, SIZE, width_px, device, samples=24).curves(ctrl).cpu().numpy()
    return [from_square(curve) for curve in dense]
