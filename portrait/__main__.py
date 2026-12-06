import argparse
import json
from pathlib import Path

from .model import MOUNTS
from .path import COLORS, resolve_size


def template(path, size_mm=None):
    box = resolve_size(size_mm)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    x0 = max(12.0, 148.5 - box[0] / 2.0)
    y0 = max(18.0, 105.0 - box[1] / 2.0)
    content = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="297mm" height="210mm" viewBox="0 0 297 210">',
        '<g font-family="sans-serif" fill="#222"><text x="80" y="33" font-size="5">SO-101 registration sheet</text>',
        f'<text x="80" y="40" font-size="3.3">Landscape A4 · print at 100% · verify {box[0]:.0f} × {box[1]:.0f} mm between outer crosses</text>',
    ]
    for r in range(3):
        for c in range(3):
            x, y = x0 + c * (box[0] / 2.0), y0 + r * (box[1] / 2.0)
            content.append(f'<path d="M{x-3} {y}h6 M{x} {y-3}v6" stroke="black" stroke-width=".24"/>')
            content.append(f'<text x="{x+3.5}" y="{y-2}" font-size="3">R{r+1}C{c+1}</text>')
    dest.write_text('\n'.join([*content, '</g></svg>']) + '\n')
    print(dest)


def _add_mount_args(parser, *, mount_default='gripper'):
    parser.add_argument('--mount', default=mount_default, choices=MOUNTS, help='end-effector mount geometry')
    parser.add_argument('--pen-extension', type=float, default=None, help='mm pen tip sticks past the sleeve bottom (pen-holder default 70; required for gripper-adapter)')
    parser.add_argument('--mount-angle', type=float, default=90.0, help='deg rotation of pen-holder on 4-hole horn (90 = vertical at roll 0)')
    parser.add_argument('--tip', type=float, nargs=3, default=None, metavar=('X', 'Y', 'Z'), help='explicit wrist_roll TIP offset in mm')


def _add_paper_arg(parser):
    parser.add_argument('--paper-size', type=float, nargs=2, default=None, metavar=('W_MM', 'H_MM'), help='drawing rectangle width x height in mm (default 136 108)')


def _add_layout_args(parser):
    parser.add_argument('--scale', type=float, default=None, help='drawing size as a fraction of the largest fit, 0.1..1.0 (default 1)')
    parser.add_argument('--offset', type=float, nargs=2, default=None, metavar=('DX_MM', 'DY_MM'),
                        help='shift the drawing from the sheet centre: +x toward C3, +y toward R3')


def main():
    cli = argparse.ArgumentParser(prog='so-paints', description='Drawing studio for the LeRobot SO-101 follower')
    sub = cli.add_subparsers(dest='command', required=True)

    sim = sub.add_parser('sim', help='replay strokes on the MuJoCo follower')
    sim.add_argument('--out', default='out/sim')
    sim.add_argument('--strokes', default=None)
    sim.add_argument('--id', help='robot ID for a saved drawing job')
    sim.add_argument('--job', help='simulate a saved drawing job')
    sim.add_argument('--nib-width', type=int, default=6)
    _add_mount_args(sim, mount_default='gripper')
    _add_paper_arg(sim)
    _add_layout_args(sim)

    simbus = sub.add_parser('simbus', help='run the hardware controller against MuJoCo servos')
    simbus.add_argument('--color', required=True, choices=COLORS)
    simbus.add_argument('--start', type=int, default=0)
    simbus.add_argument('--count', type=int, default=1)
    simbus.add_argument('--strokes')
    simbus.add_argument('--kp', type=float, help='position gain in N·m/rad')
    simbus.add_argument('--force', type=float, help='servo torque limit in N·m')
    simbus.add_argument('--no-lead-cap', action='store_true', help='disable the controller lead cap for comparison')

    guide = sub.add_parser('template', help='write printable registration sheet')
    guide.add_argument('--out', default='out/registration.svg')
    _add_paper_arg(guide)

    conv = sub.add_parser('convert', help='convert a photo into portrait stroke JSON')
    conv.add_argument('image', type=Path)
    conv.add_argument('--out', type=Path, default=Path('out/custom_strokes.json'))
    conv.add_argument('--style', default='sketch', choices=('sketch', 'fine', 'marker', 'pro', 'cartoon', 'jensen', 'vectorpd', 'ehsv', 'trace', 'gemini', 'remote', 'pixel'),
                      help='jensen: caricature cartoon + gray hair hatch + green heart like the bundled Jensen drawing; '
                           'cartoon: all-black clean cartoon; pro: smooth single-line contours plus sparse hatching; '
                           'ehsv: HSV brightness + circular-hue edge contours, all black; '
                           'trace: trace an existing black/green pen-and-ink illustration; '
                           'pixel: quantized 4-marker pixel art with serpentine fills; '
                           'remote: stylize via a free Kaggle/Colab GPU notebook URL then trace')
    conv.add_argument('--preview', type=Path, default=None, help='optional 2D stroke preview PNG path')
    conv.add_argument('--max-black', type=int, default=None)
    conv.add_argument('--max-gray', type=int, default=None)
    conv.add_argument('--pixel-grid', type=int, help='cells along the longer side (8..72, high defaults 40 portrait / 64 whole)')
    conv.add_argument('--pixel-mode', choices=('portrait', 'whole'), help='focus on a face or keep the entire source image')
    conv.add_argument('--pixel-minutes', type=float, help='target drawing time in minutes (high 45, standard 35)')
    conv.add_argument('--quality', choices=('high', 'standard', 'claude'), default='high',
                      help='high-detail or classic conversion for all styles except VectorPD; '
                           'claude: Claude draws the strokes from the photo (Claude API, any style)')
    conv.add_argument('--no-top-title', action='store_true', help='drop top header/text above subject')
    _add_paper_arg(conv)

    cam = sub.add_parser('cam', help='live USB camera preview and paper registration check')
    cam.add_argument('--list', action='store_true', help='list detected /dev/video* cameras and exit')
    cam.add_argument('--cam', choices=('phone', 'wrist', 'auto'), default=None, help='named camera profile in aso104.json')
    cam.add_argument('--index', type=int, default=None, help='explicit /dev/videoN index')
    cam.add_argument('--wait', action='store_true', help='wait for external SO-101 USB camera')
    cam.add_argument('--width', type=int, default=None)
    cam.add_argument('--height', type=int, default=None)
    cam.add_argument('--fps', type=int, default=None)
    cam.add_argument('--fourcc', default=None)
    cam.add_argument('--snapshot', type=Path, default=None, help='save one headless frame and exit')
    cam.add_argument('--snapshot-dir', type=Path, default=Path('out/snapshots'))
    cam.add_argument('--detect-paper', action='store_true', help='show live OpenCV paper corners (or save PNG if --snapshot is given)')
    cam.add_argument('--no-overlay', dest='overlay', action='store_false', help='hide registration grid')
    cam.set_defaults(overlay=True)
    _add_paper_arg(cam)

    cal_tip = sub.add_parser('calibrate-tip', help='measure actual gripped pen TIP offset by pivoting on one dot')
    cal_tip.add_argument('--id', required=True)
    cal_tip.add_argument('--port', required=True)
    cal_tip.add_argument('--poses', type=int, default=4)

    cal_cam = sub.add_parser('calibrate-cam', help='calibrate overhead camera to robot XY via 4 paper corners')
    cal_cam.add_argument('--id', required=True)
    cal_cam.add_argument('--port', required=True)
    cal_cam.add_argument('--color', default='black', choices=COLORS)
    cal_cam.add_argument('--cam', choices=('phone', 'wrist', 'auto'), default='phone')
    cal_cam.add_argument('--index', type=int, default=None)
    cal_cam.add_argument('--margin', type=float, default=12.0, help='mm inset inside detected paper edges')
    cal_cam.add_argument('--lift', type=float, default=8.0, help='pen lift height in mm between strokes (default 8.0, skips spacer)')
    cal_cam.add_argument('--spacer', action='store_true', help='measure lift with physical 8 mm spacer on C1 instead of --lift')
    _add_mount_args(cal_cam, mount_default='gripper')

    sub.add_parser('gui', help='open the desktop control panel (run from the checkout so local/ resolves)')
    sub.add_parser('fetch-models', help='download the line-art and face-parsing models (about 70 MB, checksums pinned)')

    prog = sub.add_parser('progress', help='list finished strokes per colour from the draw logs')
    prog.add_argument('--id', required=True)
    prog.add_argument('--color', choices=COLORS, default=None)
    prog.add_argument('--strokes', default=None)

    job = sub.add_parser('job', help='save drawing layouts and track progress by physical sheet')
    job_commands = job.add_subparsers(dest='job_command', required=True)
    new_job = job_commands.add_parser('create', help='snapshot artwork and page layout')
    new_job.add_argument('--id', required=True)
    new_job.add_argument('--name', required=True)
    new_job.add_argument('--strokes', required=True, type=Path)
    _add_paper_arg(new_job)
    _add_layout_args(new_job)
    job_status = job_commands.add_parser('status', help='show a saved drawing job and its colour progress')
    job_status.add_argument('--id', required=True)
    job_status.add_argument('--name', required=True)
    job_status.add_argument('--color', choices=COLORS)

    gp = sub.add_parser('grip', help='tighten (or --open / --release) gripper motor to hold the pen firmly')
    gp.add_argument('--id', required=True)
    gp.add_argument('--port', required=True)
    gp.add_argument('--squeeze', type=float, default=None, help='percentage to move from the current jaw position (0..100 scale; default 6 closing, 25 with --open)')
    gp.add_argument('--pos', type=float, default=None, help='explicit target gripper position 0 (closed)..100 (open)')
    gp.add_argument('--torque', type=int, default=750, help='STS3215 Max_Torque_Limit 100..1000 (default 750 = 75%%)')
    gp.add_argument('--open', action='store_true', help='open jaws outward instead of squeezing')
    gp.add_argument('--release', action='store_true', help='disable torque on gripper joint only')

    bus_check = sub.add_parser('check-bus', help='check motor IDs and position replies without moving the arm')
    bus_check.add_argument('--id', required=True)
    bus_check.add_argument('--port', required=True)

    for name in ('teach', 'run', 'release'):
        p = sub.add_parser(name)
        p.add_argument('--id', required=True)
        p.add_argument('--port', required=name != 'run')
        if name != 'release':
            p.add_argument('--color', required=True, choices=COLORS)
            _add_mount_args(p, mount_default='gripper' if name == 'teach' else None)
            _add_paper_arg(p)
        if name == 'teach':
            p.add_argument('--auto-size', action='store_true', help='infer small/custom paper width & height automatically')
            p.add_argument('--quick', action='store_true', help='fast 4-corner calibration (skips spacer by default)')
            p.add_argument('--lift', type=float, default=8.0, help='pen lift height in mm for --quick (default 8.0)')
            p.add_argument('--spacer', action='store_true', help='include physical 8 mm spacer on R1C1 during --quick')
            p.add_argument('--from-cam', action='store_true', help='auto-detect paper corners & size using calibrated overhead camera')
            p.add_argument('--cam', choices=('phone', 'wrist', 'auto'), help='camera role (defaults to the calibrated role)')
            p.add_argument('--index', type=int, default=None)
            p.add_argument('--margin', type=float, default=12.0, help='mm inset inside detected paper edges (--from-cam)')
            p.add_argument('--touch-z', action='store_true', help='re-touch center of new sheet to update Z height (--from-cam)')
            p.add_argument('--replace', action='store_true', help='back up an existing profile for this colour and teach a new one')
        if name == 'release':
            p.add_argument('--supported', action='store_true')
        if name == 'run':
            p.add_argument('--job', help='use the artwork, layout and logs of a saved drawing job')
            p.add_argument('--mode', required=True, choices=['air', 'swatch', 'draw'])
            p.add_argument('--start', type=int, default=None, help='zero-based stroke index within the colour (default 0)')
            p.add_argument('--resume', action='store_true', help='start at the first stroke with no finished motor path in this colour\'s draw logs')
            p.add_argument('--count', type=int, default=1)
            p.add_argument('--execute', action='store_true')
            p.add_argument('--go-start', action='store_true', help='gently slew from current pose to R1C1 hover before drawing')
            p.add_argument('--z-offset', type=float, default=0.0, help='vertical Z offset in mm (+ raises nib, - lowers nib)')
            p.add_argument('--strokes', default=None)
            _add_layout_args(p)

    args = cli.parse_args()
    try:
        if args.command == 'template':
            template(args.out, size_mm=args.paper_size)
        elif args.command == 'sim':
            from .sim import run
            if args.job:
                from .jobs import load
                load(args.id, args.job).apply(args)
            run(
                args.out,
                strokes_path=args.strokes,
                nib_width=args.nib_width,
                mount=args.mount,
                pen_extension=args.pen_extension,
                mount_angle=args.mount_angle,
                tip=args.tip,
                size_mm=args.paper_size,
                scale=args.scale,
                offset_mm=args.offset,
            )
        elif args.command == 'simbus':
            from .simbus import run
            run(args)
        elif args.command == 'convert':
            from .convert import convert_portrait
            counts = convert_portrait(
                args.image,
                args.out,
                style=args.style,
                max_black=args.max_black,
                max_gray=args.max_gray,
                keep_top_title=not args.no_top_title,
                preview_path=args.preview,
                size_mm=args.paper_size,
                pixel_grid=args.pixel_grid,
                pixel_mode=args.pixel_mode,
                pixel_minutes=args.pixel_minutes,
                quality=args.quality,
            )
            print(json.dumps({'out': str(args.out), **counts}))
        elif args.command == 'fetch-models':
            from .models import fetch
            fetch()
        elif args.command == 'gui':
            from .gui import main as gui_main
            gui_main()
        elif args.command == 'progress':
            from .progress import report
            report(args)
        elif args.command == 'job':
            from . import jobs
            (jobs.create if args.job_command == 'create' else jobs.report)(args)
        elif args.command == 'cam':
            from .camera import run_cam_cli
            run_cam_cli(args)
        else:
            from . import hardware
            {
                'teach': hardware.teach,
                'run': hardware.run,
                'check-bus': hardware.check_bus,
                'release': hardware.release,
                'grip': hardware.grip,
                'calibrate-tip': hardware.calibrate_tip,
                'calibrate-cam': hardware.calibrate_cam,
            }[args.command](args)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        cli.exit(1, f'Stopped: {exc}\n')


if __name__ == '__main__':
    main()
