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
    parser.add_argument('--pen-extension', type=float, default=70.0, help='mm pen tip sticks past bottom of pen-holder sleeve')
    parser.add_argument('--mount-angle', type=float, default=90.0, help='deg rotation of pen-holder on 4-hole horn (90 = vertical at roll 0)')
    parser.add_argument('--tip', type=float, nargs=3, default=None, metavar=('X', 'Y', 'Z'), help='explicit wrist_roll TIP offset in mm')


def _add_paper_arg(parser):
    parser.add_argument('--paper-size', type=float, nargs=2, default=None, metavar=('W_MM', 'H_MM'), help='drawing rectangle width x height in mm (default 136 108)')


def main():
    cli = argparse.ArgumentParser(prog='python -m portrait')
    sub = cli.add_subparsers(dest='command', required=True)

    sim = sub.add_parser('sim', help='replay strokes on the MuJoCo follower')
    sim.add_argument('--out', default='out/sim')
    sim.add_argument('--strokes', default=None)
    sim.add_argument('--nib-width', type=int, default=6)
    _add_mount_args(sim, mount_default='gripper')
    _add_paper_arg(sim)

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
    conv.add_argument('--style', default='sketch', choices=('sketch', 'fine', 'marker'))
    conv.add_argument('--preview', type=Path, default=None, help='optional 2D stroke preview PNG path')
    conv.add_argument('--max-black', type=int, default=None)
    conv.add_argument('--max-gray', type=int, default=None)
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

    gp = sub.add_parser('grip', help='tighten (or --open / --release) gripper motor to hold the pen firmly')
    gp.add_argument('--id', required=True)
    gp.add_argument('--port', required=True)
    gp.add_argument('--squeeze', type=float, default=6.0, help='percentage inward from current jaw position (0..100 scale, default 6.0)')
    gp.add_argument('--pos', type=float, default=None, help='explicit target gripper position 0 (closed)..100 (open)')
    gp.add_argument('--torque', type=int, default=750, help='STS3215 Max_Torque_Limit 100..1000 (default 750 = 75%%)')
    gp.add_argument('--open', action='store_true', help='open jaws outward instead of squeezing')
    gp.add_argument('--release', action='store_true', help='disable torque on gripper joint only')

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
            p.add_argument('--cam', choices=('phone', 'wrist', 'auto'), default='phone')
            p.add_argument('--index', type=int, default=None)
            p.add_argument('--margin', type=float, default=12.0, help='mm inset inside detected paper edges (--from-cam)')
            p.add_argument('--touch-z', action='store_true', help='re-touch center of new sheet to update Z height (--from-cam)')
        if name == 'release':
            p.add_argument('--supported', action='store_true')
        if name == 'run':
            p.add_argument('--mode', required=True, choices=['air', 'swatch', 'draw'])
            p.add_argument('--start', type=int, default=0)
            p.add_argument('--count', type=int, default=1)
            p.add_argument('--execute', action='store_true')
            p.add_argument('--go-start', action='store_true', help='gently slew from current pose to R1C1 hover before drawing')
            p.add_argument('--z-offset', type=float, default=0.0, help='vertical Z offset in mm (+ raises nib, - lowers nib)')
            p.add_argument('--strokes', default=None)

    args = cli.parse_args()
    try:
        if args.command == 'template':
            template(args.out, size_mm=args.paper_size)
        elif args.command == 'sim':
            from .sim import run
            run(
                args.out,
                strokes_path=args.strokes,
                nib_width=args.nib_width,
                mount=args.mount,
                pen_extension=args.pen_extension,
                mount_angle=args.mount_angle,
                tip=args.tip,
                size_mm=args.paper_size,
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
            )
            print(json.dumps({'out': str(args.out), **counts}))
        elif args.command == 'cam':
            from .camera import run_cam_cli
            run_cam_cli(args)
        else:
            from . import hardware
            {
                'teach': hardware.teach,
                'run': hardware.run,
                'release': hardware.release,
                'grip': hardware.grip,
                'calibrate-tip': hardware.calibrate_tip,
                'calibrate-cam': hardware.calibrate_cam,
            }[args.command](args)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        cli.exit(1, f'Stopped: {exc}\n')


if __name__ == '__main__':
    main()
