"""A saved drawing, its paper layout, and its own batch logs."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace

from .path import COLORS, resolve_layout, resolve_size, strokes, strokes_digest


def _directory(robot_id, name):
    from .hardware import profile_path

    if not name or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', name):
        raise ValueError('use a job name of 1–64 ASCII letters, digits, dashes or underscores')
    return profile_path(SimpleNamespace(id=robot_id, color='black')).parent / 'jobs' / name


@dataclass(frozen=True)
class DrawingJob:
    directory: Path
    paper_mm: tuple[float, float]
    scale: float
    offset_mm: tuple[float, float]
    digest: str

    @property
    def artwork(self):
        return self.directory / 'strokes.json'

    def apply(self, args):
        if any(getattr(args, key, None) is not None for key in ('strokes', 'paper_size', 'scale', 'offset')):
            raise ValueError('--job supplies the strokes, paper size, scale and offset')
        args.strokes = str(self.artwork)
        args.paper_size = self.paper_mm
        args.scale = self.scale
        args.offset = self.offset_mm

    def logged_profile(self, color):
        """The first written draw header pins this colour to its taught profile."""
        for log in sorted((self.directory / 'logs').glob(f'*-{color}-draw-*.jsonl')):
            with log.open() as stream:
                try:
                    header = json.loads(stream.readline())
                except json.JSONDecodeError:
                    continue
            if isinstance(header, dict) and header.get('strokes_sha256') == self.digest and header.get('profile_id'):
                return header['profile_id']
        return ''

    def status(self, color):
        from .progress import status

        return status(self.directory, color, str(self.artwork), profile_id=self.logged_profile(color))


def profile_key(record):
    """Include the taught geometry in the identity, even for profiles made before profile IDs."""
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def create(args):
    directory = _directory(args.id, args.name)
    paper = resolve_size(args.paper_size)
    scale, offset = resolve_layout(args.scale, args.offset)
    source = Path(args.strokes).read_text(encoding='utf-8')
    digest = hashlib.sha256(source.encode()).hexdigest()
    directory.parent.mkdir(parents=True, exist_ok=True)
    try:
        directory.mkdir()
    except FileExistsError:
        raise ValueError(f'job {args.name!r} already exists for {args.id}') from None
    job = DrawingJob(directory, tuple(paper.tolist()), scale, tuple(offset.tolist()), digest)
    manifest = directory / 'job.json'
    draft = manifest.with_suffix('.tmp')
    try:
        job.artwork.write_text(source, encoding='utf-8')
        plan = strokes(job.artwork, size_mm=paper, scale=scale, offset_mm=offset)
        if not plan or any(color not in COLORS for color, _, _ in plan):
            raise ValueError('job artwork must contain strokes in the supported marker colours')
        draft.write_text(json.dumps({
            'schema': 1, 'paper_mm': paper.tolist(), 'scale': scale,
            'offset_mm': offset.tolist(), 'strokes_sha256': digest,
        }, indent=2) + '\n', encoding='utf-8')
        draft.rename(manifest)
    except BaseException:
        draft.unlink(missing_ok=True)
        manifest.unlink(missing_ok=True)
        job.artwork.unlink(missing_ok=True)
        directory.rmdir()
        raise
    print(f'Created {directory} with {len(plan)} strokes.')


def load(robot_id, name):
    directory = _directory(robot_id, name)
    try:
        data = json.loads((directory / 'job.json').read_text(encoding='utf-8'))
    except FileNotFoundError:
        raise ValueError(f'job {name!r} was not found for {robot_id}') from None
    if data.get('schema') != 1:
        raise ValueError('unsupported drawing job format')
    paper = resolve_size(data['paper_mm'])
    scale, offset = resolve_layout(data['scale'], data['offset_mm'])
    job = DrawingJob(directory, tuple(paper.tolist()), scale, tuple(offset.tolist()), data['strokes_sha256'])
    if strokes_digest(job.artwork) != job.digest:
        raise ValueError('job artwork changed; create a new drawing job for the updated strokes')
    return job


def report(args):
    from .progress import describe

    job = load(args.id, args.name)
    print(f'{args.name} · {job.paper_mm[0]:g} × {job.paper_mm[1]:g} mm · scale {job.scale:g} · offset {list(job.offset_mm)} mm')
    for color in ([args.color] if args.color else COLORS):
        print(describe(job.status(color)))
