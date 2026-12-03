"""Read batch motor logs to see which strokes the arm finished. No serial port is opened.

A stroke counts as finished only once the controller moved on to the next stroke or the final
return to R1C1 hover. A finished motor path still does not prove the marker left ink: inspect
the page before trusting it.
"""
import json
from pathlib import Path
from types import SimpleNamespace
from .path import COLORS, strokes, strokes_digest

DEFAULT_LAYOUT = {'scale': 1.0, 'offset_mm': [0.0, 0.0]}


def _rows(path):
    with Path(path).open() as f:
        for line in f:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                return  # a line cut short by a power loss or a killed process ends the readable log


def batch(path):
    """Summarise one batch log: header fields, finished local strokes and the interrupted stroke."""
    rows = _rows(path)
    header = next(rows, None)
    if not isinstance(header, dict) or 'labels' not in header:
        return None
    completed, last, reason = False, None, None
    for row in rows:
        if row.get('completed'):
            completed = True
        elif 'stopped' in row:
            reason = f"{row['stopped']}: {row.get('reason', '')}".rstrip(': ')
        elif 'point' in row:
            last = row
    n = len(header['labels'])
    if completed:
        done, stopped = n, None
    elif last is None:
        done, stopped = 0, None
    elif last['stroke'] < 0:
        # stroke -1 is the approach from hover (point 0) or the final return after every stroke
        done, stopped = (n if last['point'] > 0 else 0), None
    else:
        done, stopped = last['stroke'], last['stroke']
    return {
        'file': str(path), 'mode': header.get('mode'), 'color': header.get('colour'),
        'start': int(header.get('start', 0)), 'labels': header['labels'],
        'completed': completed, 'done': done, 'stopped': stopped, 'reason': reason,
        'strokes_sha256': header.get('strokes_sha256'), 'layout': header.get('layout'),
        'profile_id': header.get('profile_id', ''),
        'seconds': last['s'] if last else 0.0,
        'measured_deg': last['measured_deg'] if last else None,
    }


def status(robot_dir, color, strokes_path=None, *, profile_id=None):
    """Return finished global stroke indices for a colour from its draw logs, plus the last batch."""
    if color not in COLORS:
        raise ValueError('unknown marker')
    robot_dir = Path(robot_dir)
    if profile_id is None:
        try:
            profile_id = json.loads((robot_dir / f'{color}.json').read_text()).get('profile_id', '')
        except FileNotFoundError:
            profile_id = ''
    labels = [s[1] for s in strokes(strokes_path) if s[0] == color]
    digest = strokes_digest(strokes_path)
    matching, skipped, legacy_skipped, other_profiles = [], [], [], []
    for path in sorted((robot_dir / 'logs').glob(f'*-{color}-draw-*.jsonl')):
        info = batch(path)
        if info is None or info['mode'] != 'draw' or info['color'] != color:
            continue
        start, logged = info['start'], info['labels']
        legacy = info['strokes_sha256'] is None
        # Logs from before the digest was recorded match by label only for the packaged strokes:
        # every converted file reuses black-000, black-001..., so those logs cannot be attributed.
        if (legacy and strokes_path) or (not legacy and info['strokes_sha256'] != digest) \
                or labels[start:start + len(logged)] != logged:
            (legacy_skipped if legacy and strokes_path else skipped).append(path.name)
            continue
        if info['profile_id'] != profile_id:
            other_profiles.append(path.name)
            continue
        matching.append(info)
    last = matching[-1] if matching else None
    layout = (last and last['layout']) or DEFAULT_LAYOUT
    done = set()
    other_layouts = []
    for info in matching:
        if (info['layout'] or DEFAULT_LAYOUT) != layout:
            other_layouts.append(Path(info['file']).name)
            continue
        start = info['start']
        done.update(range(start, start + info['done']))
    following = next((i for i in range(len(labels)) if i not in done), None)
    return {'color': color, 'total': len(labels), 'labels': labels, 'done': sorted(done),
            'next': following, 'last': last, 'skipped': skipped, 'legacy_skipped': legacy_skipped,
            'layout': layout, 'other_profiles': other_profiles, 'other_layouts': other_layouts}


def describe(state):
    color, total, done = state['color'], state['total'], len(state['done'])
    lines = [f'{color}: {done}/{total} strokes finished']
    if total == 0:
        lines[0] = f'{color}: this strokes file has no {color} strokes'
    elif state['next'] is None:
        lines.append('  every stroke has a finished motor path; inspect the page for missing ink')
    else:
        lines.append(f'  next --start {state["next"]} ({state["labels"][state["next"]]})')
    last = state['last']
    if last is not None:
        name = Path(last['file']).name
        if last['completed']:
            lines.append(f'  last batch {name}: completed')
        elif last['stopped'] is None and last['done'] == len(last['labels']):
            lines.append(f'  last batch {name}: every stroke finished; stopped on the return to hover at {last["seconds"]:.1f} s')
        elif last['stopped'] is None:
            lines.append(f'  last batch {name}: stopped at {last["seconds"]:.1f} s before its first stroke')
        else:
            local = last['stopped']
            lines.append(f'  last batch {name}: stopped at {last["seconds"]:.1f} s during --start '
                         f'{last["start"] + local} ({last["labels"][local]}); inspect that partial stroke')
        if not last['completed'] and last['reason']:
            lines.append(f'  reason: {last["reason"]}')
    if state['skipped']:
        lines.append(f'  ignored {len(state["skipped"])} log(s) drawn from a different strokes file')
    if state.get('legacy_skipped'):
        lines.append(f'  ignored {len(state["legacy_skipped"])} older log(s) that do not record their strokes file; '
                     'check the page and pass --start')
    if state.get('other_profiles'):
        lines.append(f'  ignored {len(state["other_profiles"])} log(s) from another taught profile')
    if state.get('other_layouts'):
        lines.append(f'  ignored {len(state["other_layouts"])} log(s) from a different scale or offset')
    return '\n'.join(lines)


def resume_start(robot_dir, color, strokes_path=None, *, profile_id=None, layout=None):
    """Return the first contiguous range of unfinished strokes as (start, stop)."""
    state = status(robot_dir, color, strokes_path, profile_id=profile_id)
    previous = state['layout']
    if state['last'] is not None and layout is not None and previous != layout:
        raise ValueError(f'the last batch used scale {previous["scale"]:g}, offset {previous["offset_mm"]} mm. '
                         'Pass the same --scale/--offset to keep the drawing aligned.')
    print(describe(state))
    if state['next'] is None:
        raise ValueError(f'all {state["total"]} {color} strokes are logged as finished; pass --start to redraw one')
    stop = next((index for index in state['done'] if index > state['next']), state['total'])
    return state['next'], stop


def report(args):
    from .hardware import profile_path
    for color in ([args.color] if args.color else COLORS):
        robot_dir = profile_path(SimpleNamespace(id=args.id, color=color)).parent
        print(describe(status(robot_dir, color, args.strokes)))
