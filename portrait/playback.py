"""Timeline of how the arm will draw a colour: for the panel's animated stroke preview.

The timing follows the planner (portrait.path.trajectory) and convert.estimate_minutes: one sample
per 2.5 mm of pen-down line or pen-up travel, an 8 mm lift and drop around each stroke, 0.135 s per
sample, starting and ending at the R1C1 corner (sheet coordinate 0, 0). No Tk here, so it is testable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

SAMPLE_S = 0.135
STEP_MM = 2.5
LIFT_MM = 8.0


@dataclass(frozen=True)
class Move:
    kind: str  # 'travel' (pen up across the sheet), 'down', 'draw' (pen on paper) or 'up'
    stroke: int  # index of the stroke within the colour, -1 for the final return
    t0: float  # seconds from the start of the batch
    t1: float
    a: tuple[float, float]  # sheet mm
    b: tuple[float, float]


def _samples(distance_mm: float) -> int:
    return max(1, int(math.ceil(distance_mm / STEP_MM)))


def timeline(strokes_mm, home=(0.0, 0.0)) -> list[Move]:
    """Moves for strokes given as lists of (x, y) sheet-mm points, in drawing order."""
    moves: list[Move] = []
    t = SAMPLE_S  # the planner's first sample is the start pose itself
    cur = (float(home[0]), float(home[1]))

    def add(kind, stroke, b, samples):
        nonlocal t, cur
        dt = samples * SAMPLE_S
        moves.append(Move(kind, stroke, t, t + dt, cur, b))
        t += dt
        cur = b

    lift = _samples(LIFT_MM)
    for i, pts in enumerate(strokes_mm):
        pts = [(float(x), float(y)) for x, y in pts]
        if len(pts) < 2:
            continue
        add('travel', i, pts[0], _samples(math.dist(cur, pts[0])))
        add('down', i, pts[0], lift)
        for p in pts[1:]:
            add('draw', i, p, _samples(math.dist(cur, p)))
        add('up', i, cur, lift)
    add('travel', -1, (float(home[0]), float(home[1])), _samples(math.dist(cur, home)))
    return moves


def total(moves: list[Move]) -> float:
    return moves[-1].t1 if moves else 0.0


def locate(moves: list[Move], t: float) -> tuple[int, tuple[float, float], bool]:
    """(index of the move in progress, pen position in sheet mm, pen on paper) at time t."""
    if not moves:
        return -1, (0.0, 0.0), False
    lo, hi = 0, len(moves) - 1
    while lo < hi:  # first move that ends after t
        mid = (lo + hi) // 2
        if moves[mid].t1 <= t:
            lo = mid + 1
        else:
            hi = mid
    m = moves[lo]
    f = 0.0 if m.t1 <= m.t0 else min(1.0, max(0.0, (t - m.t0) / (m.t1 - m.t0)))
    pos = (m.a[0] + (m.b[0] - m.a[0]) * f, m.a[1] + (m.b[1] - m.a[1]) * f)
    on_paper = m.kind == 'draw' or (m.kind == 'up' and f < 0.5) or (m.kind == 'down' and f >= 0.5)
    return lo, pos, on_paper


def clock(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    return f'{seconds // 60}:{seconds % 60:02d}'
