"""SO-101 USB camera discovery, snapshot capture, and registration sheet alignment view."""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw

from .path import resolve_size

DEFAULT_PROFILE_PATH = Path(os.environ.get('PORTRAIT_CAM_PROFILE') or Path.home() / '.cache' / 'huggingface' / 'lerobot' / 'robots' / 'aso104.json')
BUILTIN_NAME_HINTS = ('hp true vision', 'integrated', 'easycamera', 'droidcam')


@dataclass(frozen=True)
class V4L2Device:
    index: int
    path: str
    name: str
    node_index: int


@dataclass(frozen=True)
class CameraSpec:
    index: int
    name: str
    width: int = 1280
    height: int = 720
    fps: int = 30
    fourcc: str | None = 'MJPG'
    rotation: int = 0


def _cv2():
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            'Camera mode requires OpenCV (cv2). Install opencv-python-headless or run with lelab.'
        ) from exc
    return cv2


def _read_text(path: Path, default: str = '') -> str:
    try:
        return path.read_text(encoding='utf-8').strip()
    except OSError:
        return default


def list_v4l2_devices(sys_dir: Path = Path('/sys/class/video4linux')) -> list[V4L2Device]:
    """List Linux /dev/video* capture nodes sorted by numeric index."""
    if not sys_dir.is_dir():
        return []
    devices: list[V4L2Device] = []
    for entry in sys_dir.iterdir():
        if not entry.name.startswith('video'):
            continue
        suffix = entry.name.removeprefix('video')
        if not suffix.isdigit():
            continue
        idx = int(suffix)
        name = _read_text(entry / 'name', default=f'video{idx}')
        node_raw = _read_text(entry / 'index', default='0')
        node_idx = int(node_raw) if node_raw.isdigit() else 0
        devices.append(V4L2Device(index=idx, path=f'/dev/video{idx}', name=name, node_index=node_idx))
    devices.sort(key=lambda d: d.index)
    return devices


def load_so101_camera_profile(
    profile_path: Path = DEFAULT_PROFILE_PATH,
    cam_role: str | None = None,
) -> dict | None:
    """Read a named camera section ('attached'/'wrist', 'phone', or auto) from LeRobot JSON."""
    if not profile_path.is_file():
        return None
    try:
        data = json.loads(profile_path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return None
    raw = data.get('cameras')
    cams = [c for c in (raw.values() if isinstance(raw, dict) else (raw or [])) if isinstance(c, dict)]
    if cam_role == 'phone':
        for cam in cams:
            name = str(cam.get('name', '')).lower()
            if 'phone' in name or 'droidcam' in name:
                return cam
    elif cam_role in ('wrist', 'attached'):
        for cam in cams:
            name = str(cam.get('name', '')).lower()
            if 'so-101' in name or 'attached' in name:
                return cam
    for cam in cams:
        name = str(cam.get('name', '')).lower()
        if 'so-101' in name or 'attached' in name:
            return cam
    return cams[0] if cams else None


def is_builtin_or_virtual(device_name: str) -> bool:
    lowered = device_name.lower()
    return any(hint in lowered for hint in BUILTIN_NAME_HINTS)


def find_so101_camera(
    explicit_index: int | None = None,
    width: int | None = None,
    height: int | None = None,
    fps: int | None = None,
    fourcc: str | None = None,
    *,
    cam_role: str | None = None,
    profile_path: Path = DEFAULT_PROFILE_PATH,
    sys_dir: Path = Path('/sys/class/video4linux'),
) -> CameraSpec | None:
    """Resolve a configured SO-101 / Phone USB camera (or explicit /dev/videoN index)."""
    profile = load_so101_camera_profile(profile_path, cam_role=cam_role) or {}
    devices = list_v4l2_devices(sys_dir)
    by_index = {d.index: d for d in devices}

    resolved_idx: int | None = explicit_index
    resolved_name = profile.get('name') or 'SO-101 Camera'

    if resolved_idx is not None:
        dev = by_index.get(resolved_idx)
        resolved_name = dev.name if dev else f'Camera /dev/video{resolved_idx}'
    else:
        prof_idx = profile.get('camera_index')
        if isinstance(prof_idx, int) and prof_idx in by_index:
            dev = by_index[prof_idx]
            if dev.node_index == 0 and (cam_role == 'phone' or not is_builtin_or_virtual(dev.name)):
                resolved_idx = prof_idx
                resolved_name = f"{profile.get('name', 'Camera')} ({dev.name})"
        if resolved_idx is None:
            for dev in devices:
                if dev.node_index == 0 and not is_builtin_or_virtual(dev.name):
                    resolved_idx = dev.index
                    resolved_name = f'SO-101 Attached ({dev.name})'
                    break

    if resolved_idx is None:
        return None

    default_fourcc = profile.get('fourcc', None if cam_role == 'phone' else 'MJPG')
    return CameraSpec(
        index=resolved_idx,
        name=resolved_name,
        width=width if width is not None else int(profile.get('width', 640 if cam_role == 'phone' else 1280)),
        height=height if height is not None else int(profile.get('height', 480 if cam_role == 'phone' else 720)),
        fps=fps if fps is not None else int(profile.get('fps', 30)),
        fourcc=fourcc if fourcc is not None else default_fourcc,
        rotation=int(profile.get('rotation', 0)),
    )


def wait_for_so101_camera(poll_interval_s: float = 0.5, **kwargs) -> CameraSpec:
    announced = False
    while True:
        spec = find_so101_camera(**kwargs)
        if spec is not None:
            return spec
        if not announced:
            print('Waiting for SO-101 USB camera... (Ctrl+C to cancel)', flush=True)
            announced = True
        time.sleep(poll_interval_s)


def _rotate_rgb(rgb_frame, rotation: int):
    cv2 = _cv2()
    if rotation == 90:
        return cv2.rotate(rgb_frame, cv2.ROTATE_90_CLOCKWISE)
    if rotation == 180:
        return cv2.rotate(rgb_frame, cv2.ROTATE_180)
    if rotation == 270:
        return cv2.rotate(rgb_frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return rgb_frame


def draw_registration_overlay(im: Image.Image, size_mm=None) -> Image.Image:
    """Draw a centered 3x3 registration guide matching size_mm aspect ratio onto an RGB image."""
    box = resolve_size(size_mm)
    out = im.copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    aspect = float(box[0] / box[1])
    box_h = int(h * 0.72)
    box_w = int(round(box_h * aspect))
    if box_w > int(w * 0.86):
        box_w = int(w * 0.86)
        box_h = int(round(box_w / aspect))
    x0, y0 = (w - box_w) // 2, (h - box_h) // 2
    x1, y1 = x0 + box_w, y0 + box_h
    draw.rectangle([x0, y0, x1, y1], outline='#22c55e', width=2)
    draw.text((x0 + 6, max(4, y0 - 18)), f'{box[0]:.0f} x {box[1]:.0f} mm grid', fill='#22c55e')
    for r in range(3):
        for c in range(3):
            cx = int(round(x0 + c * (box_w / 2.0)))
            cy = int(round(y0 + r * (box_h / 2.0)))
            draw.line([(cx - 10, cy), (cx + 10, cy)], fill='#22c55e', width=2)
            draw.line([(cx, cy - 10), (cx, cy + 10)], fill='#22c55e', width=2)
            draw.text((cx + 12, cy - 14), f'R{r + 1}C{c + 1}', fill='#22c55e')
    return out


class CameraCaptureThread:
    """Background V4L2 frame reader."""

    def __init__(self, spec: CameraSpec) -> None:
        self.spec = spec
        self._cap = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest_rgb = None
        self._actual_size = (spec.width, spec.height)
        self._fps_ema = 0.0

    def start(self) -> None:
        cv2 = _cv2()
        cap = cv2.VideoCapture(self.spec.index, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f'Failed to open camera /dev/video{self.spec.index}')
        if self.spec.fourcc and len(self.spec.fourcc) == 4:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.spec.fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.spec.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.spec.height)
        cap.set(cv2.CAP_PROP_FPS, self.spec.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        aw, ah = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if aw > 0 and ah > 0:
            self._actual_size = (aw, ah)
        self._cap = cap
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        cv2 = _cv2()
        last_t = time.perf_counter()
        cap = self._cap
        try:
            self._read_frames(cv2, cap, last_t)
        finally:
            # Released here, by the reading thread, so stop() never frees it under a blocked read().
            if cap is not None:
                cap.release()

    def _read_frames(self, cv2, cap, last_t) -> None:
        while not self._stop.is_set() and cap is not None:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                time.sleep(0.01)
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if self.spec.rotation:
                rgb = _rotate_rgb(rgb, self.spec.rotation)
            now = time.perf_counter()
            dt = now - last_t
            last_t = now
            fps = 1.0 / dt if dt > 1e-4 else 0.0
            with self._lock:
                self._latest_rgb = rgb
                self._fps_ema = fps if self._fps_ema == 0.0 else (0.85 * self._fps_ema + 0.15 * fps)

    def get_latest_frame(self):
        with self._lock:
            return None if self._latest_rgb is None else self._latest_rgb.copy(), self._fps_ema, self._actual_size

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        if self._thread is None and self._cap is not None:
            self._cap.release()  # never started: nothing else owns it
        self._cap = None


def capture_frame_rgb(spec: CameraSpec, *, timeout_s: float = 4.0):
    """Grab one RGB numpy frame headlessly from the configured camera."""
    cap = CameraCaptureThread(spec)
    cap.start()
    try:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            frame, _, _ = cap.get_latest_frame()
            if frame is not None:
                return frame
            time.sleep(0.05)
        raise RuntimeError(f'Timed out waiting for frame from /dev/video{spec.index}')
    finally:
        cap.stop()


def detect_paper_quad(rgb_frame, *, debug_out: Path | None = None):
    """Detect the 4 sharp paper corners (under corner tape) from an overhead RGB image.

    Returns an ndarray of shape (4, 2) ordered [C1, C2, C3, C4] clockwise around the paper.
    """
    import numpy as np

    cv2 = _cv2()
    bgr = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = ((lab[:, :, 0] > 140) & (hsv[:, :, 1] < 70)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if num <= 1:
        raise RuntimeError('No white paper detected in camera view')
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[best, cv2.CC_STAT_AREA] < w * h * 0.02:
        raise RuntimeError('Detected white region is too small to be a sheet of paper')

    paper = (labels == best).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(paper, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    main_cnt = max(cnts, key=cv2.contourArea)
    pts = main_cnt.reshape(-1, 2).astype(np.float64)

    box = cv2.boxPoints(cv2.minAreaRect(main_cnt))
    # Walk the corners around the centre, starting top-left. Sorting by x+y and x-y tied at 45 degrees
    # and paired opposite corners.
    centre = box.mean(axis=0)
    box = box[np.argsort(np.arctan2(box[:, 1] - centre[1], box[:, 0] - centre[0]))]
    start = int(np.argmin(box.sum(axis=1)))
    ordered_box = [box[(start + k) % 4] for k in range(4)]

    lines = []
    for idx in range(4):
        a, b = ordered_box[idx], ordered_box[(idx + 1) % 4]
        edge_v = b - a
        edge_len = float(np.linalg.norm(edge_v))
        if edge_len < 15.0:
            raise RuntimeError('Detected paper edge too short')
        u = edge_v / edge_len
        n = np.array([-u[1], u[0]])
        rel = pts - a
        along = rel @ u
        perp = np.abs(rel @ n)
        side_pts = pts[(along > 0.18 * edge_len) & (along < 0.82 * edge_len) & (perp < 12.0)]
        if len(side_pts) < 8:
            side_pts = pts[(along > 0.10 * edge_len) & (along < 0.90 * edge_len) & (perp < 18.0)]
        if len(side_pts) < 6:
            raise RuntimeError(f'Could not cleanly fit edge {idx + 1} of paper (move arm clear of edges)')
        vx, vy, x0, y0 = cv2.fitLine(side_pts.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((float(vx), float(vy), float(x0), float(y0)))

    def _intersect(l1, l2):
        vx1, vy1, x1, y1 = l1
        vx2, vy2, x2, y2 = l2
        det = vx1 * (-vy2) - vy1 * (-vx2)
        if abs(det) < 1e-6:
            raise RuntimeError('Parallel paper edge lines detected')
        t, _ = np.linalg.solve(np.array([[vx1, -vx2], [vy1, -vy2]]), np.array([x2 - x1, y2 - y1]))
        return np.array([x1 + t * vx1, y1 + t * vy1], dtype=float)

    corners = np.array([_intersect(lines[(i - 1) % 4], lines[i]) for i in range(4)], dtype=float)
    if debug_out is not None:
        debug_out.parent.mkdir(parents=True, exist_ok=True)
        annotated = annotate_paper_quad_rgb(rgb_frame, corners=corners)
        cv2.imwrite(str(debug_out), cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
    return corners


def annotate_paper_quad_rgb(
    rgb_frame,
    corners=None,
    *,
    active_idx: int | None = None,
    banner: str | None = None,
):
    """Draw OpenCV paper outline & C1..C4 labels onto an RGB frame (detecting live if corners is None)."""
    cv2 = _cv2()
    bgr = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
    status_err = None
    if corners is None:
        try:
            corners = detect_paper_quad(rgb_frame)
        except RuntimeError as exc:
            corners = None
            status_err = str(exc)

    if corners is not None:
        for i, c in enumerate(corners):
            cn = corners[(i + 1) % 4]
            cv2.line(bgr, (int(round(c[0])), int(round(c[1]))), (int(round(cn[0])), int(round(cn[1]))), (34, 197, 94), 2)
        for i, c in enumerate(corners):
            cx, cy = int(round(c[0])), int(round(c[1]))
            if active_idx == i:
                cv2.circle(bgr, (cx, cy), 13, (255, 255, 0), 2)
                cv2.circle(bgr, (cx, cy), 7, (0, 220, 255), -1)
                color = (0, 220, 255)
            else:
                cv2.circle(bgr, (cx, cy), 7, (0, 0, 255), -1)
                color = (0, 0, 255)
            cv2.putText(bgr, f'C{i + 1}', (cx + 9, cy - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    elif status_err:
        cv2.rectangle(bgr, (8, 8), (min(bgr.shape[1] - 8, 560), 38), (20, 20, 30), -1)
        cv2.putText(bgr, status_err[:62], (14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 180, 255), 2)

    if banner:
        cv2.rectangle(bgr, (8, bgr.shape[0] - 42), (bgr.shape[1] - 8, bgr.shape[0] - 8), (15, 23, 42), -1)
        cv2.putText(bgr, banner[:72], (16, bgr.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def capture_snapshot(spec: CameraSpec, out_path: Path, *, overlay: bool = False, timeout_s: float = 4.0, size_mm=None) -> Path:
    """Capture a single frame headlessly from the SO-101 camera to an image file."""
    frame = capture_frame_rgb(spec, timeout_s=timeout_s)
    im = Image.fromarray(frame)
    if overlay:
        im = draw_registration_overlay(im, size_mm=size_mm)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path)
    return out_path


def run_camera_window(
    spec: CameraSpec,
    *,
    overlay: bool = True,
    detect_paper: bool = False,
    snapshot_dir: Path = Path('out/snapshots'),
    display_max_width: int = 1280,
    size_mm=None,
) -> None:
    """Open live Tkinter camera preview with registration guide [G], OpenCV paper detect [D], snapshot [S]."""
    if not os.environ.get('DISPLAY') and not os.environ.get('WAYLAND_DISPLAY'):
        raise RuntimeError('No graphical display detected; pass --snapshot <file.png> for headless capture.')
    import tkinter as tk
    from PIL import ImageTk

    capture = CameraCaptureThread(spec)
    capture.start()
    root = tk.Tk()
    root.title(f'{spec.name} (/dev/video{spec.index})')
    root.configure(bg='#111317')

    video_label = tk.Label(root, bg='#111317', text='Starting camera...', fg='#d0d5dd')
    video_label.pack(fill='both', expand=True)
    status_var = tk.StringVar(value=f'Opening /dev/video{spec.index}...')
    tk.Label(root, textvariable=status_var, bg='#1b1f26', fg='#e5e7eb', anchor='w', padx=10, pady=6).pack(
        fill='x', side='bottom'
    )

    state = {
        'overlay': overlay,
        'detect_paper': detect_paper,
        'closing': False,
        'msg': '',
        'until': 0.0,
        'photo': None,
    }

    def close_app(_event=None):
        if state['closing']:
            return
        state['closing'] = True
        capture.stop()
        root.destroy()

    def toggle_overlay(_event=None):
        state['overlay'] = not state['overlay']

    def toggle_detect(_event=None):
        state['detect_paper'] = not state['detect_paper']

    def _render_frame(frame):
        if state['detect_paper']:
            frame = annotate_paper_quad_rgb(frame)
        im = Image.fromarray(frame)
        if state['overlay']:
            im = draw_registration_overlay(im, size_mm=size_mm)
        return im

    def save_snapshot(_event=None):
        frame, _, _ = capture.get_latest_frame()
        if frame is None:
            return
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        out_path = snapshot_dir / f"so101_cam_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        im = _render_frame(frame)
        im.save(out_path)
        state['msg'] = f'Saved: {out_path}'
        state['until'] = time.monotonic() + 3.0
        print(state['msg'], flush=True)

    def refresh():
        if state['closing']:
            return
        frame, fps_val, (w, h) = capture.get_latest_frame()
        if frame is not None:
            im = _render_frame(frame)
            if im.width > display_max_width:
                sc = display_max_width / im.width
                im = im.resize((display_max_width, max(1, int(round(im.height * sc)))), Image.Resampling.BILINEAR)
            tk_im = ImageTk.PhotoImage(im)
            state['photo'] = tk_im
            video_label.configure(image=tk_im, text='')
        grid_lbl = 'ON' if state['overlay'] else 'OFF'
        det_lbl = 'ON' if state['detect_paper'] else 'OFF'
        info = f"/dev/video{spec.index} | {w}x{h} | {fps_val:.1f} FPS | Grid:[G]={grid_lbl}  OpenCV:[D]={det_lbl}  Snap:[S]  Quit:[Q]"
        if time.monotonic() < state['until'] and state['msg']:
            info = f"{info}   |   {state['msg']}"
        status_var.set(info)
        root.after(20, refresh)

    root.protocol('WM_DELETE_WINDOW', close_app)
    for k in ('q', 'Q', '<Escape>'):
        root.bind(k, close_app)
    for k in ('s', 'S'):
        root.bind(k, save_snapshot)
    for k in ('g', 'G'):
        root.bind(k, toggle_overlay)
    for k in ('d', 'D'):
        root.bind(k, toggle_detect)
    root.after(20, refresh)
    try:
        root.mainloop()
    finally:
        capture.stop()


class _CornerMonitor:
    def __init__(self) -> None:
        self.active_idx: int | None = 0
        self.banner: str = 'Follow terminal instructions'
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def set_step(self, active_idx: int | None, banner: str) -> None:
        self.active_idx = active_idx
        self.banner = banner

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)


@contextmanager
def live_corner_monitor(spec: CameraSpec, corners_px):
    """Show a non-blocking live OpenCV overlay window highlighting C1..C4 while calibrating."""
    mon = _CornerMonitor()
    if not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')) or not Path(f'/dev/video{spec.index}').exists():
        yield mon
        return

    ready = threading.Event()

    def _ui_thread():
        capture = None
        root = None
        try:
            import tkinter as tk
            from PIL import ImageTk

            capture = CameraCaptureThread(spec)
            capture.start()
            root = tk.Tk()
            root.title(f'Calibration Guide — {spec.name} (/dev/video{spec.index})')
            root.configure(bg='#111317')
            lbl = tk.Label(root, bg='#111317', fg='#e5e7eb', text='Starting live camera...')
            lbl.pack(fill='both', expand=True)
            holder = {'photo': None}
            ready.set()

            def _tick():
                if mon._stop.is_set():
                    root.destroy()
                    return
                frame, _, _ = capture.get_latest_frame()
                if frame is not None:
                    ann = annotate_paper_quad_rgb(frame, corners=corners_px, active_idx=mon.active_idx, banner=mon.banner)
                    tk_im = ImageTk.PhotoImage(Image.fromarray(ann))
                    holder['photo'] = tk_im
                    lbl.configure(image=tk_im, text='')
                root.after(30, _tick)

            root.protocol('WM_DELETE_WINDOW', mon._stop.set)
            root.after(30, _tick)
            root.mainloop()
        except Exception:
            ready.set()
        finally:
            if capture is not None:
                capture.stop()

    mon._thread = threading.Thread(target=_ui_thread, daemon=True)
    mon._thread.start()
    ready.wait(timeout=1.5)
    try:
        yield mon
    finally:
        mon.stop()


def run_cam_cli(args) -> None:
    if args.list:
        devices = list_v4l2_devices()
        if not devices:
            print('No /dev/video* devices found.')
            return
        for d in devices:
            tag = ' [built-in/virtual]' if is_builtin_or_virtual(d.name) else ''
            print(f'/dev/video{d.index}  node={d.node_index}  {d.name}{tag}')
        return

    cam_role = getattr(args, 'cam', None)
    spec = (
        wait_for_so101_camera(
            explicit_index=args.index, width=args.width, height=args.height,
            fps=args.fps, fourcc=args.fourcc, cam_role=cam_role,
        )
        if args.wait
        else find_so101_camera(
            explicit_index=args.index, width=args.width, height=args.height,
            fps=args.fps, fourcc=args.fourcc, cam_role=cam_role,
        )
    )
    if spec is None:
        raise RuntimeError('No external SO-101 USB camera detected. Pass --list or --wait.')

    size_mm = getattr(args, 'paper_size', None)
    detect_paper = getattr(args, 'detect_paper', False)
    if detect_paper and args.snapshot:
        frame = capture_frame_rgb(spec)
        corners = detect_paper_quad(frame, debug_out=Path(args.snapshot))
        print('Detected corners (px):', [c.round(1).tolist() for c in corners])
        print('Saved annotated image:', args.snapshot)
        return
    if args.snapshot:
        out = capture_snapshot(spec, Path(args.snapshot), overlay=args.overlay, size_mm=size_mm)
        print('Saved camera snapshot:', out)
        return
    show_grid = args.overlay and not detect_paper
    run_camera_window(
        spec,
        overlay=show_grid,
        detect_paper=detect_paper,
        snapshot_dir=Path(args.snapshot_dir),
        size_mm=size_mm,
    )
