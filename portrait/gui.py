"""Desktop control panel for the portrait workflow: `python -m portrait gui`.

Every action runs the same `python -m portrait ...` command a terminal would, as a child process in
the launch directory, so the CLI keeps all its safety checks (calibration digest, start pose, lead
cap, hold on exit). Stop sends Ctrl-C, which makes the controller hold the measured pose.
Interactive steps such as teach print prompts in Activity. Use Answer prompt to continue.
"""
import glob
import json
import os
import re
import queue
import shlex
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from .model import MOUNTS
from .path import COLORS

INK = {'black': '#222222', 'green': '#2e9d55', 'gray': '#8a8a8a', 'orange': '#e07a1f'}
MODES = ('air', 'swatch', 'draw')
PLAY_SPEEDS = ('1×', '5×', '20×', '50×', '100×')


def serial_ports():
    return sorted(glob.glob('/dev/ttyACM*') + glob.glob('/dev/ttyUSB*') + glob.glob('/dev/cu.usb*'))


def robot_ids(root='local'):
    return sorted(p.name for p in Path(root).iterdir() if p.is_dir()) if Path(root).is_dir() else []


def base_command():
    return [sys.executable, '-u', '-m', 'portrait']


def layout_args(s):
    """--scale/--offset from the panel; omitted at the defaults so older batches stay comparable."""
    args = []
    size = float(s.get('size_pct') or 100.0)
    if abs(size - 100.0) > 1e-9:
        args += ['--scale', str(size / 100.0)]
    dx, dy = float(s.get('dx') or 0.0), float(s.get('dy') or 0.0)
    if dx or dy:
        args += ['--offset', str(dx), str(dy)]
    return args


def run_command(s):
    """CLI arguments for a run batch from the panel settings (a dict of strings and booleans)."""
    cmd = base_command() + ['run', '--id', s['id'], '--color', s['color'], '--mode', s['mode'], '--count', str(int(s['count']))]
    if s.get('port'):
        cmd += ['--port', s['port']]
    if s.get('job'):
        cmd += ['--job', s['job']]
    elif s.get('strokes'):
        cmd += ['--strokes', s['strokes']]
    if s['mode'] != 'swatch':
        if not s.get('job'):
            cmd += layout_args(s)
        if s.get('resume'):
            cmd.append('--resume')
        else:
            cmd += ['--start', str(int(s['start']))]
    if float(s.get('z_offset') or 0.0):
        cmd += ['--z-offset', str(float(s['z_offset']))]
    if s.get('go_start'):
        cmd.append('--go-start')
    if s.get('execute'):
        cmd.append('--execute')
    return cmd


def mount_args(s):
    args = ['--mount', s.get('mount') or 'gripper']
    if s.get('pen_extension'):
        args += ['--pen-extension', str(float(s['pen_extension']))]
    return args


def teach_command(s, replace=False):
    cmd = base_command() + ['teach', '--id', s['id'], '--port', s['port'], '--color', s['color'], *mount_args(s)]
    if s.get('quick'):
        cmd.append('--quick')
    if replace:
        cmd.append('--replace')
    return cmd


def paper_corners_command(s):
    """Quick teach of a new sheet: four corner touches, sheet size measured from them, old profile backed up."""
    return base_command() + ['teach', '--id', s['id'], '--port', s['port'], '--color', s['color'], *mount_args(s),
                             '--quick', '--auto-size', '--replace']


STYLES = ('jensen', 'cartoon', 'pro', 'ehsv', 'trace', 'remote', 'gemini', 'pixel', 'sketch', 'vectorpd', 'fine', 'marker')
IMAGES = ('*.png', '*.jpg', '*.jpeg', '*.webp', '*.bmp', '*.tif', '*.tiff')


def gemini_web_prompt(quality='standard') -> str:
    """Ink-illustration prompt for Gemini/ChatGPT web before running style='trace'."""
    from .gemini import DETAIL_PROMPT, PROMPT

    return DETAIL_PROMPT if quality == 'high' else PROMPT


def picture_out(image, root='out'):
    """A fresh out/<name>/strokes.json for a picture. Never reuse one: logs are tied to a file's digest."""
    stem = re.sub(r'[^A-Za-z0-9_-]+', '_', Path(image).stem).strip('_')[:40] or 'picture'
    folder, n = Path(root) / stem, 2
    while folder.exists():
        folder, n = Path(root) / f'{stem}-{n}', n + 1
    return folder / 'strokes.json'


def convert_command(image, out, style='sketch', max_black=None, paper_mm=None, *,
                    pixel_grid=None, pixel_mode=None, pixel_minutes=None, quality='high'):
    cmd = base_command() + ['convert', str(image), '--out', str(out), '--style', style,
                            '--preview', str(Path(out).with_name('preview.png'))]
    if quality == 'claude' or (quality != 'high' and style != 'vectorpd'):
        cmd += ['--quality', quality]
    if max_black:
        cmd += ['--max-black', str(int(max_black))]
    if paper_mm:
        cmd += ['--paper-size', str(float(paper_mm[0])), str(float(paper_mm[1]))]
    if style == 'pixel' and quality != 'claude':
        for flag, value in (('--pixel-grid', pixel_grid), ('--pixel-mode', pixel_mode), ('--pixel-minutes', pixel_minutes)):
            if value:
                cmd += [flag, str(value)]
    return cmd


def sim_python():
    """A Python that has MuJoCo for Simulate.

    The panel often runs in the LeRobot environment (for the arm), which has no MuJoCo; the
    checkout's own .venv does. Fall back to it rather than fail with ModuleNotFoundError.
    """
    import importlib.util
    if importlib.util.find_spec('mujoco') is not None:
        return sys.executable
    venv = Path(__file__).resolve().parent.parent / '.venv' / 'bin' / 'python'
    return str(venv) if venv.is_file() else sys.executable


def sim_command(s, paper_mm=None):
    cmd = [sim_python(), '-u', '-m', 'portrait', 'sim', '--out', 'out/gui_sim', *mount_args(s)]
    if s.get('job'):
        return cmd + ['--id', s['id'], '--job', s['job']]
    if paper_mm:
        cmd += ['--paper-size', str(float(paper_mm[0])), str(float(paper_mm[1]))]
    if s.get('strokes'):
        cmd += ['--strokes', s['strokes']]
    return cmd + layout_args(s)


class App:
    def __init__(self, root):
        import tkinter as tk
        from tkinter import ttk
        from .convert import QUALITIES
        from .pixel import MAX_GRID, MIN_GRID, MODES as PIXEL_MODES

        self.tk, self.ttk, self.root = tk, ttk, root
        self.proc = None
        self.closing = False
        self.selected_job = None
        self.output = queue.Queue()
        downloads = Path.home() / 'Downloads'
        self._pic_dir = str(downloads if downloads.is_dir() else Path.cwd())
        root.title('SO-Paints')
        root.geometry('1150x790')
        root.minsize(880, 620)
        self.configure_theme()

        self.v = {name: tk.StringVar(value=value) for name, value in (
            ('id', (robot_ids() or [''])[0]), ('port', (serial_ports() or [''])[0]), ('color', 'black'),
            ('strokes', ''), ('mode', 'air'), ('start', '0'), ('count', '1'), ('z_offset', '0'),
            ('mount', 'gripper'), ('pen_extension', ''), ('style', 'cartoon'), ('max_black', ''),
            ('pixel_grid', ''), ('pixel_mode', 'portrait'), ('pixel_minutes', ''), ('quality', 'high'),
            ('size_pct', '100'), ('dx', '0'), ('dy', '0'))}
        self.b = {name: tk.BooleanVar(value=False) for name in
                  ('resume', 'go_start', 'execute', 'quick', 'sim_after', 'batch_overlay')}
        self.actions = []

        header = ttk.Frame(root, style='Header.TFrame', padding=(20, 12))
        header.pack(fill='x')
        ttk.Label(header, text='SO-Paints', style='Brand.TLabel').pack(side='left')
        ttk.Label(header, text='Drawing studio for the LeRobot SO-101',
                  style='Header.TLabel').pack(side='left', padx=(14, 0))
        self.stop_button = ttk.Button(header, text='Stop', command=self.stop, style='Stop.TButton', state='disabled')
        self.stop_button.pack(side='right')
        self.enter_button = ttk.Button(header, text='Answer prompt ↵', command=self.send_enter, state='disabled')
        self.enter_button.pack(side='right', padx=(0, 8))

        footer = ttk.Frame(root, padding=(18, 4, 18, 8))
        footer.pack(side='bottom', fill='x')
        self.status = ttk.Label(footer, text='Ready', style='Muted.TLabel', wraplength=825)
        self.status.pack(side='left')

        workspace = ttk.Frame(root, padding=(14, 12))
        workspace.pack(fill='both', expand=True)
        controls = ttk.Notebook(workspace, width=312)
        controls.pack(side='left', fill='y', padx=(0, 12))
        artwork, arm, batch = (ttk.Frame(controls, style='Panel.TFrame', padding=12) for _ in range(3))
        for tab, label in ((artwork, 'Artwork'), (arm, 'Arm setup'), (batch, 'Drawing')):
            controls.add(tab, text=label)

        def field(panel, label, key, *, values=None, source=None, bounds=None):
            row = ttk.Frame(panel, style='Panel.TFrame')
            row.pack(fill='x', pady=2)
            label_widget = ttk.Label(row, text=label, style='Panel.TLabel', width=13)
            label_widget.pack(side='left')
            options = dict(textvariable=self.v[key], width=15)
            if source:
                box = ttk.Combobox(row, values=source(), **options)
                box.configure(postcommand=lambda: box.configure(values=source()))
            elif values:
                box = ttk.Combobox(row, values=values, state='readonly', **options)
            elif bounds:
                lower, upper, step = bounds
                box = ttk.Spinbox(row, from_=lower, to=upper, increment=step, **options)
            else:
                box = ttk.Entry(row, **options)
            box.pack(side='right', fill='x', expand=True)
            label_widget.bind('<Button-1>', lambda _event: box.focus_set())
            return box

        def note(panel, text):
            ttk.Label(panel, text=text, style='PanelMuted.TLabel', wraplength=270).pack(anchor='w', pady=(5, 8))

        def heading(panel, text):
            ttk.Label(panel, text=text, style='PanelHeading.TLabel').pack(anchor='w', pady=(6, 3))

        def action(panel, text, command, style='TButton'):
            button = ttk.Button(panel, text=text, command=command, style=style)
            button.pack(fill='x', pady=2)
            self.actions.append(button)

        def option(panel, key, label):
            ttk.Checkbutton(panel, text=label, variable=self.b[key], style='Panel.TCheckbutton').pack(anchor='w')

        heading(artwork, 'Convert a picture')
        style_box = field(artwork, 'Style', 'style', values=STYLES)
        field(artwork, 'Quality', 'quality', values=QUALITIES)
        max_lines = field(artwork, 'Max lines', 'max_black', bounds=(20, 2000, 20))
        pixel_box = ttk.Frame(artwork, style='Panel.TFrame')
        field(pixel_box, 'Pixel mode', 'pixel_mode', values=PIXEL_MODES)
        field(pixel_box, 'Pixel grid', 'pixel_grid', bounds=(MIN_GRID, MAX_GRID, 1))
        field(pixel_box, 'Target min', 'pixel_minutes', bounds=(1, 90, 1))

        def update_conversion(*_args):
            claude = self.v['quality'].get() == 'claude'
            style_box.state(['disabled' if claude else '!disabled'])
            max_lines.state(['disabled' if claude else '!disabled'])
            if not claude and self.v['style'].get() == 'pixel':
                pixel_box.pack(fill='x', before=conversion_options)
            else:
                pixel_box.pack_forget()

        conversion_options = ttk.Frame(artwork, style='Panel.TFrame')
        conversion_options.pack(fill='x')
        option(conversion_options, 'sim_after', 'Simulate after conversion')
        action(artwork, 'Choose image and convert…', self.upload_picture, 'Primary.TButton')
        tools_row = ttk.Frame(artwork, style='Panel.TFrame')
        tools_row.pack(fill='x', pady=(2, 8))
        ttk.Button(tools_row, text='Copy Gemini prompt', command=self.copy_gemini_prompt).pack(side='left', expand=True, fill='x')
        ttk.Button(tools_row, text='Remote URL…', command=self.configure_remote).pack(side='left', expand=True, fill='x', padx=(4, 0))
        self.v['style'].trace_add('write', update_conversion)
        self.v['quality'].trace_add('write', update_conversion)
        update_conversion()

        heading(artwork, 'Artwork and layout')
        action(artwork, 'Open stroke file…', self.pick_strokes)
        action(artwork, 'Load bundled example', self.load_example)
        layout = ttk.Frame(artwork, style='Panel.TFrame')
        layout.pack(fill='x', pady=3)
        for name, label, minimum, maximum in (('size_pct', 'Size %', 10, 100),
                                              ('dx', 'X mm', -100, 100), ('dy', 'Y mm', -100, 100)):
            cell = ttk.Frame(layout, style='Panel.TFrame')
            cell.pack(side='left', fill='x', expand=True, padx=(0, 4))
            ttk.Label(cell, text=label, style='Panel.TLabel').pack(anchor='w')
            ttk.Spinbox(cell, textvariable=self.v[name], from_=minimum, to=maximum, increment=5,
                        width=5).pack(fill='x')
        action(artwork, 'Simulate in MuJoCo', self.simulate)
        self.job_caption = tk.StringVar()
        ttk.Label(artwork, textvariable=self.job_caption, style='PanelMuted.TLabel',
                  wraplength=270).pack(anchor='w', pady=(4, 0))

        heading(arm, 'Connect your follower')
        field(arm, 'Robot ID', 'id', source=robot_ids)
        field(arm, 'Serial port', 'port', source=serial_ports)
        action(arm, 'Check motor bus', self.check_bus)
        heading(arm, 'Mount and paper')
        field(arm, 'Mount', 'mount', values=MOUNTS)
        field(arm, 'Pen out (mm)', 'pen_extension', bounds=(5, 120, 1))
        field(arm, 'Ink colour', 'color', values=COLORS)
        action(arm, 'Grip pen…', self.grip)
        action(arm, 'Release arm…', self.release)
        action(arm, 'Teach paper (4 corners)…', self.teach_corners)
        action(arm, 'Teach colour…', self.teach)
        option(arm, 'quick', 'Use quick teaching for this colour')
        note(arm, 'Use the same robot ID you calibrated in LeRobot. Teach a profile for each pen and mount.')

        heading(batch, 'Plan a batch')
        field(batch, 'Ink colour', 'color', values=COLORS)
        field(batch, 'Mode', 'mode', values=MODES)
        field(batch, 'Start index', 'start', bounds=(0, 10000, 1))
        field(batch, 'Stroke count', 'count', bounds=(1, 10000, 1))
        field(batch, 'Z offset (mm)', 'z_offset', bounds=(-5, 5, 0.25))
        option(batch, 'resume', 'Resume at the first unfinished stroke')
        option(batch, 'go_start', 'Move gently to the start hover')
        option(batch, 'execute', 'Enable physical motion')
        note(batch, 'Use Air mode to rehearse above the sheet. With motion off, Run batch checks the route offline.')
        action(batch, 'Run batch…', self.run_batch, 'Primary.TButton')
        action(batch, 'Draw remaining batch…', self.draw_all)
        heading(batch, 'Drawing jobs')
        action(batch, 'Save job…', self.save_job)
        action(batch, 'Open job…', self.open_job)
        action(batch, 'Close job', self.clear_job)

        main = ttk.Frame(workspace)
        main.pack(side='left', fill='both', expand=True)
        preview_header = ttk.Frame(main)
        preview_header.pack(fill='x', pady=(0, 6))
        self.artwork_caption = tk.StringVar()
        ttk.Label(preview_header, textvariable=self.artwork_caption, style='Section.TLabel').pack(side='left')
        ttk.Checkbutton(preview_header, text='Show batch overlay', variable=self.b['batch_overlay']).pack(side='right')

        self.canvas = tk.Canvas(main, background='#e9edf2', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True)

        play_bar = ttk.Frame(main)
        play_bar.pack(fill='x', pady=(6, 0))
        self.play_button = ttk.Button(play_bar, text='Play strokes', command=self.play_toggle)
        self.play_button.pack(side='left')
        ttk.Button(play_bar, text='Reset', command=self.play_reset).pack(side='left', padx=(4, 0))
        ttk.Label(play_bar, text='Speed').pack(side='left', padx=(12, 4))
        self.play_speed = tk.StringVar(value='20×')
        ttk.Combobox(play_bar, textvariable=self.play_speed, values=PLAY_SPEEDS, state='readonly',
                     width=5).pack(side='left')
        self.play_text = tk.StringVar(value='Playback shows the selected ink colour.')
        ttk.Label(main, textvariable=self.play_text, style='Muted.TLabel').pack(anchor='w', pady=(4, 8))
        self.play = None
        self.play_timer = None
        self.canvas_map = None

        self.log_tabs = ttk.Notebook(main)
        self.log_tabs.pack(fill='x')
        activity_tab, progress_tab = (ttk.Frame(self.log_tabs) for _ in range(2))
        self.log_tabs.add(activity_tab, text='Activity')
        self.log_tabs.add(progress_tab, text='Progress')
        self.console = self.text_panel(activity_tab, background='#16253a', foreground='#eef3fa')
        self.console.insert('end', 'Choose an image or try the bundled example. Preview and simulation work without a robot.\n')
        self.progress = self.text_panel(progress_tab, background='#ffffff', foreground='#17263b')

        self.canvas.bind('<Configure>', lambda _e: self.draw_preview())
        self.refresh_id = None
        for name in ('id', 'color', 'strokes', 'start', 'count', 'mode', 'size_pct', 'dx', 'dy'):
            self.v[name].trace_add('write', self.queue_refresh)
        for name in ('resume', 'batch_overlay'):
            self.b[name].trace_add('write', self.queue_refresh)
        root.protocol('WM_DELETE_WINDOW', self.close)
        self.state = None
        self.refresh()
        root.after(80, self.pump)

    def configure_theme(self):
        from tkinter import font

        family = font.nametofont('TkDefaultFont', root=self.root).actual('family')
        self.fonts = [font.Font(root=self.root, name=name, family=family, size=size, weight='bold')
                      for name, size in (('SOPaintsBrand', 19), ('SOPaintsHeading', 11))]

        style = self.ttk.Style(self.root)
        style.theme_use('clam')
        ground, panel, ink, muted = '#f0f3f7', '#ffffff', '#17263b', '#465970'
        self.root.configure(background=ground)
        style.configure('.', background=ground, foreground=ink, focuscolor='#005d66')
        style.configure('Header.TFrame', background='#16253a')
        style.configure('Header.TLabel', background='#16253a', foreground='#dce7f3')
        style.configure('Brand.TLabel', background='#16253a', foreground='#ffffff', font='SOPaintsBrand')
        style.configure('Muted.TLabel', foreground=muted)
        style.configure('Panel.TFrame', background=panel)
        style.configure('Panel.TLabel', background=panel)
        style.configure('PanelMuted.TLabel', background=panel, foreground=muted)
        style.configure('PanelHeading.TLabel', background=panel, font='SOPaintsHeading')
        style.configure('Section.TLabel', font='SOPaintsHeading')
        style.configure('Panel.TCheckbutton', background=panel)
        style.map('Panel.TCheckbutton', background=[('active', panel)])
        style.configure('TButton', padding=(8, 4))
        style.configure('TNotebook.Tab', padding=(10, 5))
        style.map('TNotebook.Tab', background=[('selected', panel)])
        for name, background, active, disabled in (
            ('Primary.TButton', '#006b62', '#00534c', '#546f70'),
            ('Stop.TButton', '#a22835', '#851e29', '#465970'),
        ):
            style.configure(name, background=background, foreground='#ffffff')
            style.map(name, background=[('disabled', disabled), ('active', active), ('pressed', active)],
                      foreground=[('disabled', '#ffffff')])

    def text_panel(self, parent, **colours):
        text = self.tk.Text(parent, height=6, wrap='word', relief='flat', padx=9, pady=6,
                            font='TkFixedFont', **colours)
        scroll = self.ttk.Scrollbar(parent, orient='vertical', command=text.yview)
        text.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y')
        text.pack(side='left', fill='both', expand=True)
        return text

    def queue_refresh(self, *_args):
        if self.refresh_id is None:
            self.refresh_id = self.root.after_idle(self.refresh)

    # ----------------------------------------------------------------- data
    def settings(self):
        s = {k: v.get().strip() for k, v in self.v.items()}
        s.update({k: v.get() for k, v in self.b.items()})
        if self.selected_job and self.selected_job[0] == s['id']:
            _, name, job = self.selected_job
            s.update(job=name, job_data=job, strokes=str(job.artwork), size_pct=100 * job.scale,
                     dx=job.offset_mm[0], dy=job.offset_mm[1])
        return s

    def refresh(self):
        from .progress import describe, status

        if self.refresh_id is not None:
            self.root.after_cancel(self.refresh_id)
            self.refresh_id = None
        s = self.settings()
        lines, self.state = [], None
        job = s.get('job_data')
        caption = ''
        if job:
            caption = f'Job: {s["job"]} · {job.paper_mm[0]:g} × {job.paper_mm[1]:g} mm · {job.scale:.0%} scale'
        self.job_caption.set(caption)
        if job:
            title = s['job']
        elif s['strokes']:
            path = Path(s['strokes'])
            title = path.parent.name if path.name == 'strokes.json' else path.stem
        else:
            title = 'Bundled portrait'
        self.artwork_caption.set(title if len(title) <= 40 else title[:39] + '…')
        robot_dir = Path('local') / s['id'] if s['id'] else None
        for color in COLORS:
            try:
                state = job.status(color) if job else status(robot_dir or Path('local/.none'), color, s['strokes'] or None)
            except Exception as exc:  # a malformed strokes file must not kill the Tk callback
                lines.append(f'{color}: {exc}')
                continue
            if color == s['color']:
                self.state = state
            lines.append(describe(state))
        self.progress.delete('1.0', 'end')
        if not s['id']:
            lines.append('\nSet a robot ID in Arm setup to track physical drawing progress.')
        self.progress.insert('end', '\n'.join(lines))
        self.draw_preview()

    def batch_range(self, s):
        try:
            count = int(s['count'])
            if s['resume']:
                if not self.state or self.state['next'] is None:
                    return range(0)  # nothing left to resume; run refuses too
                start = self.state['next']
                stop = next((index for index in self.state['done'] if index > start), self.state['total'])
                count = min(count, stop - start)
            else:
                start = int(s['start'])
        except ValueError:
            return range(0)
        if start < 0 or count < 1 or s['mode'] not in ('draw', 'air'):
            return range(0)
        stop = start + count
        if self.state:
            stop = min(stop, self.state['total'])
        return range(start, stop)

    def draw_preview(self):
        from .path import strokes

        c = self.canvas
        c.delete('all')
        w, h = max(c.winfo_width(), 50), max(c.winfo_height(), 50)
        self.canvas_map = None
        if self.play is not None:
            self.play_stop()
        s = self.settings()
        paper = self.paper_mm()
        try:
            scale = float(s['size_pct'] or 100) / 100.0
            offset = [float(s['dx'] or 0), float(s['dy'] or 0)]
            paths = strokes(s['strokes'] or None, size_mm=paper, scale=scale, offset_mm=offset)
        except Exception as exc:
            c.create_text(w / 2, h / 2, text=f'Cannot place strokes: {exc}', fill='#a33', width=w - 40)
            return
        pw, ph = paper if paper else (136.0, 108.0)
        pad = 24 if min(w, h) > 100 else 16
        scale = min((w - 2 * pad) / pw, (h - 2 * pad) / ph)
        ox, oy = (w - pw * scale) / 2, (h - ph * scale) / 2
        self.canvas_map = (ox, oy, scale, pw, ph, s['color'], paths)
        c.create_rectangle(ox + 3, oy + 4, ox + pw * scale + 3, oy + ph * scale + 4,
                           outline='', fill='#d4dce6')
        c.create_rectangle(ox, oy, ox + pw * scale, oy + ph * scale, outline='#c5cfda', fill='#fffefa')
        overlay = s['batch_overlay']
        done = set(self.state['done']) if self.state else set()
        batch = set(self.batch_range(s)) if overlay else set()
        index = {color: 0 for color in COLORS}
        for color, _label, xy in paths:
            i = index.get(color, 0)
            index[color] = i + 1
            pts = [(ox + x * pw * scale, oy + y * ph * scale) for x, y in xy]
            if len(pts) < 2:
                continue
            selected = color == s['color']
            fill, width = INK.get(color, '#242423'), 1.2
            if overlay:
                if not selected:
                    fill = '#e3e0da'
                elif i in batch:
                    fill, width = '#b62d25', 2.3
                elif i in done:
                    fill = '#aaa7a0'
            c.create_line(*[v for p in pts for v in p], fill=fill, width=width, capstyle='round')
        hint = f'{pw:g} × {ph:g} mm  ·  {len(paths)} strokes'
        if overlay:
            hint += f'  ·  {s["color"].capitalize()}  ·  {len(batch)} selected in red'
        c.create_text(10, 8, anchor='nw', fill='#465970', font=('TkDefaultFont', 9), text=hint)

    # ------------------------------------------------------- stroke playback
    def play_toggle(self):
        if self.play and self.play['running']:
            self.play['running'] = False
            if self.play_timer is not None:
                self.root.after_cancel(self.play_timer)
                self.play_timer = None
            self.play_button.config(text='Resume')
            return
        if self.play is None and not self.play_start():
            return
        self.play['running'] = True
        self.play['wall'] = time.monotonic()
        self.play_button.config(text='Pause')
        self.play_timer = self.root.after(30, self.play_tick)

    def play_start(self):
        from .playback import timeline, total
        if not self.canvas_map:
            return False
        ox, oy, scale, pw, ph, color, paths = self.canvas_map
        mine = [[(x * pw, y * ph) for x, y in xy] for c, _label, xy in paths if c == color]
        mine = [pts for pts in mine if len(pts) >= 2]
        if not mine:
            self.play_text.set(f'No {color} strokes to play; pick the colour the picture uses.')
            return False
        moves = timeline(mine)
        to_px = lambda p: (ox + p[0] * scale, oy + p[1] * scale)
        c = self.canvas
        c.delete('play')  # a finished playback left its drawing on the canvas
        # Fade the static preview so the strokes being "drawn" stand out.
        c.create_rectangle(0, 0, c.winfo_width(), c.winfo_height(), fill='#fbfaf7', stipple='gray75', outline='',
                           tags='play')
        self.play = dict(moves=moves, total=total(moves), t=0.0, next=0, running=False, wall=0.0,
                         strokes=len(mine), to_px=to_px, ink=INK.get(color, '#242423'),
                         partial=c.create_line(0, 0, 0, 0, fill=INK.get(color, '#242423'), width=2, tags='play'),
                         pen=c.create_oval(0, 0, 0, 0, outline='', fill='#d62d20', tags='play'))
        return True

    def play_tick(self):
        from .playback import clock, locate
        self.play_timer = None
        p = self.play
        if p is None or not p['running']:
            return
        now = time.monotonic()
        speed = float(self.play_speed.get().rstrip('×') or 1)
        p['t'] = min(p['total'], p['t'] + (now - p['wall']) * speed)
        p['wall'] = now
        c, to_px = self.canvas, p['to_px']
        moves = p['moves']
        current, pos, down = locate(moves, p['t'])
        while p['next'] < current:  # finished moves become permanent lines
            m = moves[p['next']]
            if m.kind == 'draw':
                c.create_line(*to_px(m.a), *to_px(m.b), fill=p['ink'], width=2, capstyle='round', tags='play')
            elif m.kind == 'travel':
                c.create_line(*to_px(m.a), *to_px(m.b), fill='#9bb7d4', dash=(3, 4), tags='play')
            p['next'] += 1
        m = moves[current]
        c.coords(p['partial'], *to_px(m.a), *to_px(pos))
        c.itemconfig(p['partial'], fill=p['ink'] if m.kind == 'draw' else '#9bb7d4',
                     dash=() if m.kind == 'draw' else (3, 4))
        x, y = to_px(pos)
        r = 5 if down else 4
        c.coords(p['pen'], x - r, y - r, x + r, y + r)
        c.itemconfig(p['pen'], fill='#d62d20' if down else '#2d6cd6')
        stroke = m.stroke + 1 if m.stroke >= 0 else p['strokes']
        self.play_text.set(f'stroke {stroke}/{p["strokes"]} · {"pen down" if down else "pen up"} · '
                           f'{clock(p["t"])} / {clock(p["total"])} at the arm\'s pace')
        if p['t'] >= p['total']:
            p['running'] = False
            self.play_button.config(text='Play again')
            self.play_text.set(f'Done: {p["strokes"]} strokes in {clock(p["total"])} (planner timing).')
            self.play = None  # the next Play starts from the beginning; the drawing stays visible
            return
        self.play_timer = self.root.after(30, self.play_tick)

    def play_stop(self):
        if self.play_timer is not None:
            self.root.after_cancel(self.play_timer)
            self.play_timer = None
        self.play = None
        self.canvas.delete('play')
        self.play_button.config(text='Play strokes')
        self.play_text.set('Playback shows the selected ink colour.')

    def play_reset(self):
        self.play_stop()
        self.draw_preview()

    def paper_mm(self):
        """Taught sheet size of the selected profile, so the preview matches the page."""
        s = self.settings()
        if s.get('job_data'):
            return s['job_data'].paper_mm
        try:
            paper = json.loads((Path('local') / s['id'] / f'{s["color"]}.json').read_text()).get('paper_mm')
            return [float(paper[0]), float(paper[1])] if paper else None
        except Exception:
            return None

    def copy_gemini_prompt(self):
        if self.v['quality'].get() == 'claude':
            self.v['quality'].set('high')
        prompt = gemini_web_prompt(self.v['quality'].get())
        self.root.clipboard_clear()
        self.root.clipboard_append(prompt)
        self.root.update()
        self.v['style'].set('trace')
        self.console.insert(
            'end',
            '\n--- Copied Gemini web prompt (Pic style set to "trace") ---\n'
            f'{prompt}\n'
            'Paste photo + prompt into gemini.google.com, download PNG, then choose the image in Artwork.\n',
        )
        self.console.see('end')
        self.say('Prompt copied. Use Trace style with the illustration you download.')

    def configure_remote(self):
        from tkinter import messagebox, simpledialog
        from .remote import auth_token, save_config, server_url

        try:
            current_url = server_url()
        except RuntimeError:
            current_url = 'https://'
        url = simpledialog.askstring(
            'Remote GPU URL',
            'Paste the Colab/Kaggle tunnel URL (https://...trycloudflare.com):',
            initialvalue=current_url,
            parent=self.root,
        )
        if not url:
            return False
        tok = simpledialog.askstring(
            'Remote token (optional)',
            'Paste bearer token printed by the notebook (leave blank if none):',
            initialvalue=auth_token() or '',
            show='*',
            parent=self.root,
        )
        if tok is None:
            return False
        try:
            save_config(url, tok)
        except RuntimeError as exc:
            messagebox.showerror('Remote GPU URL', str(exc), parent=self.root)
            return False
        self.say('Saved remote GPU URL to local/remote_url.')
        return True

    def upload_picture(self):
        from tkinter import filedialog, messagebox
        from .remote import server_url

        s = self.settings()
        if s['style'] == 'remote' and s['quality'] != 'claude':
            try:
                server_url()
            except RuntimeError:
                if not self.configure_remote():
                    return

        image = filedialog.askopenfilename(
            title='Picture to draw',
            initialdir=self._pic_dir,
            filetypes=[('Images', ' '.join(IMAGES)), ('All files', '*')],
        )
        if not image:
            return
        self._pic_dir = str(Path(image).parent)
        out = picture_out(image)
        try:
            max_black = int(s['max_black']) if s['max_black'] and s['quality'] != 'claude' else None
            if max_black is not None and max_black < 1:
                raise ValueError
        except ValueError:
            return messagebox.showerror('Max lines', 'Enter a positive whole number or leave Max lines blank.',
                                        parent=self.root)

        def converted(code):
            if code != 0 or not out.is_file():
                return self.say('Conversion failed; see the console.')
            self.load_artwork(os.path.relpath(out))
            self.say(f'Loaded {out}. Inspect the preview or simulate the result.')
            if self.b['sim_after'].get():
                self.root.after(200, self.simulate)

        cmd = convert_command(image, out, s['style'], max_black, self.paper_mm(), pixel_grid=s['pixel_grid'],
                              pixel_mode=s['pixel_mode'], pixel_minutes=s['pixel_minutes'], quality=s['quality'])
        self.launch(cmd, done=converted)

    def pick_strokes(self):
        from tkinter import filedialog

        path = filedialog.askopenfilename(title='Strokes JSON', initialdir='out', filetypes=[('Strokes', '*.json')])
        if path:
            self.load_artwork(os.path.relpath(path))

    def load_example(self):
        self.load_artwork('')
        self.say('Bundled portrait loaded. You can simulate it without a robot.')

    def load_artwork(self, path):
        self.selected_job = None
        self.v['strokes'].set(path)
        self.v['mode'].set('air')
        self.v['start'].set('0')
        self.v['count'].set('1')
        self.b['resume'].set(False)
        self.b['go_start'].set(False)
        self.b['execute'].set(False)
        self.b['batch_overlay'].set(False)

    def select_job(self, robot_id, name):
        from tkinter import messagebox
        from .jobs import load

        try:
            self.selected_job = (robot_id, name, load(robot_id, name))
        except (OSError, ValueError, KeyError) as exc:
            return messagebox.showerror('Drawing job', str(exc), parent=self.root)
        self.b['execute'].set(False)
        self.b['resume'].set(True)
        self.refresh()

    def open_job(self):
        from tkinter import messagebox, simpledialog

        robot_id = self.v['id'].get().strip()
        if not robot_id:
            return messagebox.showwarning('Drawing job', 'Enter the robot ID first.')
        name = simpledialog.askstring('Open drawing job', 'Job name', parent=self.root)
        if name:
            self.select_job(robot_id, name.strip())

    def save_job(self):
        from tkinter import messagebox, simpledialog

        s = self.settings()
        if not (s['id'] and s['strokes']) or s.get('job'):
            return messagebox.showwarning('Drawing job', 'Choose a robot ID and an artwork file outside an open job.')
        name = simpledialog.askstring('Save drawing job', 'Name for this drawing sheet', parent=self.root)
        if not name:
            return
        name = name.strip()
        cmd = base_command() + ['job', 'create', '--id', s['id'], '--name', name, '--strokes', s['strokes']]
        try:
            cmd += layout_args(s)
        except ValueError as exc:
            return messagebox.showerror('Drawing job', str(exc), parent=self.root)
        if paper := self.paper_mm():
            cmd += ['--paper-size', *map(str, paper)]
        self.launch(cmd, done=lambda code: code == 0 and self.select_job(s['id'], name))

    def clear_job(self):
        self.selected_job = None
        self.b['resume'].set(False)
        self.b['execute'].set(False)
        self.refresh()

    # -------------------------------------------------------------- actions
    def run_batch(self, *, draw_remaining=False):
        from tkinter import messagebox

        s = self.settings()
        if not s['id']:
            return messagebox.showwarning('Robot ID', 'Pick the robot ID you taught.')
        if draw_remaining or s['execute']:
            self.refresh()
        if draw_remaining:
            if not self.state or not self.state['total']:
                return messagebox.showwarning('Draw', f'This file has no {s["color"]} strokes.', parent=self.root)
            if self.state['next'] is None:
                return messagebox.showinfo('Draw', 'This colour is finished. Select the next ink colour.', parent=self.root)
            s.update(mode='draw', resume=True, execute=True, count=self.state['total'] - self.state['next'])
        if s['execute']:
            if not s['port']:
                return messagebox.showwarning('Port', 'Pick the follower serial port.')
            batch = self.batch_range(s)
            if s['mode'] != 'swatch' and not batch:
                return messagebox.showwarning('Nothing to draw', 'No strokes left in this range; set Start or untick Resume.')
            what = 'a registration dash' if s['mode'] == 'swatch' else f'{s["color"]} strokes {batch.start}–{batch.stop - 1}'
            details = [f'strokes file: {s["strokes"] or "original Jensen"}']
            z = float(s['z_offset'] or 0)
            if z:
                details.append(f'Z offset {z:+.2f} mm ({"presses harder" if z < 0 else "lifts the nib"})')
            if s['go_start']:
                details.append('slews from the current pose to R1C1 hover first')
            if not messagebox.askokcancel('Move the arm?', f'Run {s["mode"]} for {what} on {s["port"]}?\n'
                                          + '\n'.join(details) + '\n\nRemove the spacer, keep hands clear and be ready to press Stop.'):
                return
        self.launch(run_command(s))

    def mount_ready(self, s):
        from tkinter import messagebox

        if s['mount'] == 'gripper-adapter' and not s['pen_extension']:
            messagebox.showwarning('Pen out', 'Enter how many mm the pen sticks out of the adapter sleeve.')
            return False
        return True

    def draw_all(self):
        """Offer to run the next contiguous group of unfinished strokes."""
        self.run_batch(draw_remaining=True)

    def simulate(self):
        if not self.mount_ready(self.settings()):
            return
        self.launch(sim_command(self.settings(), self.paper_mm()),
                    done=lambda code: code == 0 and self.say('Simulation written to out/gui_sim (portrait.png, replay.gif)'))

    def grip(self):
        from tkinter import messagebox

        s = self.settings()
        if not (s['id'] and s['port']):
            return messagebox.showwarning('Grip', 'Pick the robot ID and port.')
        if messagebox.askokcancel('Grip pen', 'Close the gripper 6% at 75% torque? Keep fingers out of the jaws.'):
            self.launch(base_command() + ['grip', '--id', s['id'], '--port', s['port']])

    def teach(self):
        from tkinter import messagebox

        s = self.settings()
        if not (s['id'] and s['port']):
            return messagebox.showwarning('Teach', 'Pick the robot ID and port.')
        if not self.mount_ready(s):
            return
        profile = Path('local') / s['id'] / f'{s["color"]}.json'
        replace = profile.exists()
        if replace and not messagebox.askyesno('Teach', f'{profile} exists. Back it up and teach a new one?'):
            return
        if messagebox.askokcancel('Teach', 'Support the arm with torque off. Follow the console prompts and press '
                                  '"Answer prompt" for each reading.'):
            self.launch(teach_command(s, replace), done=lambda _code: self.refresh())

    def teach_corners(self):
        from tkinter import messagebox

        s = self.settings()
        if not (s['id'] and s['port']):
            return messagebox.showwarning('Teach paper', 'Pick the robot ID and port.')
        if not self.mount_ready(s):
            return
        profile = Path('local') / s['id'] / f'{s["color"]}.json'
        note = f'The current {profile.name} is backed up first and restored if you stop early.\n\n' if profile.exists() else ''
        steps = ('1. Press "Release arm…" first if the arm is powered, and support it by hand.\n'
                 '2. Touch the pen to each corner of the drawing area at writing pressure, in this order:\n'
                 '     R1C1 far-left → R1C3 far-right → R3C1 near-left → R3C3 near-right.\n'
                 '   Keep about 10 mm inside the paper edge and hold the wrist at the same angle each time.\n'
                 '3. Hold still and press "Answer prompt" after each touch.\n\n'
                 'The sheet size is measured from the corners; the pen lifts 8 mm between strokes.')
        if messagebox.askokcancel('Teach paper (4 corners)', note + steps):
            self.launch(paper_corners_command(s), done=lambda code: (self.refresh(), self.draw_preview(),
                                                                       code == 0 and self.say('New sheet taught. Preview now uses its size.')))

    def check_bus(self):
        from tkinter import messagebox

        s = self.settings()
        if not (s['id'] and s['port']):
            return messagebox.showwarning('Check bus', 'Pick the robot ID and port.')
        self.launch(base_command() + ['check-bus', '--id', s['id'], '--port', s['port']])

    def release(self):
        from tkinter import messagebox

        s = self.settings()
        if not (s['id'] and s['port']):
            return messagebox.showwarning('Release arm', 'Pick the robot ID and port.', parent=self.root)
        if messagebox.askyesno(
                'Release arm', 'Are you physically supporting the arm? The five arm joints will go limp.'):
            self.launch(base_command() + ['release', '--id', s['id'], '--port', s['port'], '--supported'])

    # ------------------------------------------------------------- process
    def launch(self, cmd, done=None):
        if self.proc is not None:
            return self.say('A command is still running.')
        self.console.insert('end', f'\n$ {shlex.join(cmd[1:])}\n')
        self.console.see('end')
        self.log_tabs.select(0)
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     bufsize=0, start_new_session=False)
        self.on_done = done
        self.arm_motion = cmd[3] in ('grip', 'release') or (cmd[3] == 'run' and '--execute' in cmd)
        for button in self.actions:
            button.state(['disabled'])
        self.stop_button.state(['!disabled'])
        if cmd[3] == 'teach' or (cmd[3] == 'run' and '--execute' in cmd and '--go-start' in cmd):
            self.enter_button.state(['!disabled'])
        self.say('Running…')
        threading.Thread(target=self.read, args=(self.proc,), daemon=True).start()

    def read(self, proc):
        # Raw reads so input() prompts, which end without a newline, appear immediately.
        while chunk := os.read(proc.stdout.fileno(), 4096):
            self.output.put(chunk.decode(errors='replace'))
        self.output.put(None)

    def pump(self):
        try:
            while True:
                item = self.output.get_nowait()
                if item is None:
                    self.finished()
                else:
                    self.console.insert('end', item)
                    self.console.see('end')
        except queue.Empty:
            pass
        self.root.after(80, self.pump)

    def finished(self):
        code = self.proc.wait()
        self.proc.stdin.close()
        self.proc.stdout.close()
        self.proc = None
        for button in self.actions:
            button.state(['!disabled'])
        self.stop_button.state(['disabled'])
        self.enter_button.state(['disabled'])
        self.say('Finished' if code == 0 else f'Command stopped (exit {code}). Check Activity for details.')
        done, self.on_done = getattr(self, 'on_done', None), None
        if done:
            done(code)
        self.refresh()
        if self.closing:
            self.root.destroy()

    def send_enter(self):
        if self.proc and self.proc.stdin:
            try:
                self.proc.stdin.write(b'\n')
                self.proc.stdin.flush()
            except OSError:
                pass

    def stop(self):
        # One SIGINT only: the controller is already holding, and repeats used to race that hold.
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)
            self.stop_button.state(['disabled'])
            self.say('Stop requested. Support the arm before releasing it.' if self.arm_motion else 'Stopping…')

    def say(self, text):
        self.status.config(text=text)

    def close(self):
        from tkinter import messagebox

        if self.closing:
            return  # already waiting for the hold; a second close must not send another Ctrl-C
        if self.proc and self.proc.poll() is None:
            if not messagebox.askyesno('Quit', 'A command is running. Stop it and quit?'):
                return
            if self.proc is None:  # it finished while the dialog was open
                return self.root.destroy()
            # Close only after the child has written its hold and its log; finished() destroys the window.
            self.closing = True
            self.stop()
            self.say('Waiting for the command to finish stopping…')
            return
        self.root.destroy()


def main():
    import tkinter as tk

    from tkinter import messagebox

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError(f'Cannot open the desktop panel ({exc}). Use so-paints sim for headless rendering.') from exc
    # A bad entry (an empty Count, letters in Z offset) raised inside a button callback and was only
    # printed to the terminal; show it instead.
    root.report_callback_exception = lambda _type, exc, _tb: messagebox.showerror('Control panel', str(exc) or repr(exc))
    App(root)
    root.mainloop()
