"""Headless SO-101 servo and nib-contact simulation for the hardware controller."""
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace
from unittest.mock import patch
from xml.etree.ElementTree import SubElement, fromstring, tostring

import mujoco
import numpy as np

from . import hardware
from .model import JOINTS, forward
from .path import selection, trajectory, virtual_grid
from .sim import numbers, scene

DEFAULT_KP = 10.0  # N·m/rad
DEFAULT_FORCE = 1.0  # N·m, approximate stall torque at 5 V
SUBSTEPS = 20
TICK = 1 / 30
DEGREES_PER_COUNT = 360 / 4096


@dataclass(frozen=True)
class ContactSample:
    normal_force_n: float
    penetration_mm: float


@dataclass(frozen=True)
class ServoStep:
    """Contact at the end of a bus tick and peaks across its physics substeps."""

    contact: ContactSample
    peak_force_n: float
    peak_penetration_mm: float


class MujocoBus:
    """A five-joint position bus driven by fixed 30 Hz goal writes.

    The bus starts in position mode with torque enabled at the supplied pose.
    Angles are degrees by default. Raw reads and writes use simulated encoder
    counts with zero degrees at 2048. Reads leave simulation time unchanged.
    The gain is in N·m/rad, and the torque limit and friction loss are in N·m.
    """

    def __init__(self, q, *, kp=DEFAULT_KP, force=DEFAULT_FORCE, frictionloss=0.10,
                 grid=None, board_raise_mm=0.0):
        q = np.asarray(q, dtype=float)
        if q.shape != (len(JOINTS),) or not np.isfinite(q).all():
            raise ValueError('initial pose must contain five finite joint angles')
        if (not np.isfinite([kp, force, frictionloss, board_raise_mm]).all()
                or kp <= 0 or force <= 0 or frictionloss < 0):
            raise ValueError('servo gain and torque must be positive, friction nonnegative, and board height finite')
        grid = virtual_grid() if grid is None else grid
        paper_center = forward(grid[0].reshape(-1, len(JOINTS))).mean(axis=0)
        paper_center[2] += board_raise_mm - 0.5
        root = fromstring(scene(paper_pos_mm=paper_center))
        SubElement(root, 'option', timestep=str(TICK / SUBSTEPS), gravity='0 0 -9.81',
                   integrator='implicitfast')
        world = root.find('worldbody')
        paper = world.find("geom[@name='paper']")
        # The fixed sheet carries the soft contact law. The fixed box below
        # represents its backing; the sheet is the exposed collision surface.
        paper.set('priority', '1')
        paper.set('solref', '0.012 1')
        paper.set('solimp', '0.85 0.95 0.001')
        paper.set('friction', '0.25 0.005 0.0001')
        half_x, half_y, half_z = np.fromstring(paper.get('size'), sep=' ')
        board_center = paper_center.copy()
        board_center[2] -= half_z * 1000 + 5
        # Extend the collision envelope into the backing so deep overlap
        # still resolves against the top face.
        paper.set('size', numbers([half_x, half_y, half_z + 0.005]))
        paper_center[2] -= 5
        paper.set('pos', numbers(paper_center / 1000))
        SubElement(world, 'geom', name='board', type='box', pos=numbers(board_center / 1000),
                   size=numbers([half_x, half_y, 0.005]), contype='0', conaffinity='0')
        actuators = SubElement(root, 'actuator')
        for index, body in enumerate(world.iter('body')):
            joint = body.find('joint')
            name = joint.get('name')
            joint.set('frictionloss', str(frictionloss))
            joint.set('armature', '0.0001')
            capsule = body.find('geom')
            end = np.fromstring(capsule.get('fromto'), sep=' ')[3:]
            capsule.set('mass', str(0.12 * np.linalg.norm(end)))  # kg per metre
            SubElement(body, 'geom', name=f'{name}_servo', type='box', size='0.020 0.010 0.017',
                       mass='0.055', contype='0', conaffinity='0')
            SubElement(actuators, 'position', name=name, joint=name, group=str(index),
                       kp=str(kp), dampratio='0.8', forcerange=numbers([-force, force]))
        self.model = mujoco.MjModel.from_xml_string(tostring(root, encoding='unicode'))
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:] = self.data.ctrl[:] = np.deg2rad(q)
        mujoco.mj_forward(self.model, self.data)
        self._joints = {name: i for i, name in enumerate(JOINTS)}
        self._contact_pair = {self.model.geom(name).id for name in ('paper', 'nib')}
        self._force = np.zeros(6)
        self.steps: list[ServoStep] = []

    def sync_read(self, name, motors, *, normalize=True, num_retry=0):
        if name != 'Present_Position':
            raise KeyError(name)
        degrees = np.rad2deg(self.data.qpos)
        if not normalize:
            return {motor: int(round(degrees[self._joints[motor]] / DEGREES_PER_COUNT + 2048))
                    for motor in motors}
        return {motor: float(degrees[self._joints[motor]]) for motor in motors}

    def read(self, name, motor, *, normalize=True, num_retry=0):
        index = self._joints[motor]
        if name == 'Operating_Mode':
            return 0
        if name == 'Torque_Enable':
            return int(not (self.model.opt.disableactuator & (1 << index)))
        raise KeyError(name)

    def enable_torque(self, motors, num_retry=0):
        for motor in motors:
            self.model.opt.disableactuator &= ~(1 << self._joints[motor])

    def sync_write(self, name, values, *, normalize=True):
        if name != 'Goal_Position':
            raise KeyError(name)
        for motor, value in values.items():
            degrees = value if normalize else (value - 2048) * DEGREES_PER_COUNT
            self.data.ctrl[self._joints[motor]] = np.deg2rad(degrees)
        peak_force = peak_depth = 0.0
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
            contact = self._paper_contact()
            peak_force = max(peak_force, contact.normal_force_n)
            peak_depth = max(peak_depth, contact.penetration_mm)
        # mj_step evaluates contact before integrating. Refresh it at the
        # same end-of-tick pose used by the next encoder read.
        mujoco.mj_forward(self.model, self.data)
        contact = self._paper_contact()
        self.steps.append(ServoStep(contact, max(peak_force, contact.normal_force_n),
                                    max(peak_depth, contact.penetration_mm)))

    def _paper_contact(self):
        force = depth = 0.0
        for index, contact in enumerate(self.data.contact):
            if set(contact.geom) == self._contact_pair:
                depth = max(depth, -float(contact.dist) * 1000)
                mujoco.mj_contactForce(self.model, self.data, index, self._force)
                force += float(self._force[0])
        return ContactSample(force, depth)


class _RunLog:
    """Add contact and post-write tracking data to each hardware sample."""

    def __init__(self, bus, q, log):
        self.bus, self.q, self.log = bus, q, log
        self.max_tracking_error_deg = 0.0
        self.ink_contacts = {}

    def write(self, line):
        row = json.loads(line)
        point = row['point']
        step = self.bus.steps[-1]
        measured = hardware.angles(self.bus)
        error = float(np.max(np.abs(self.q[point] - measured)))
        self.max_tracking_error_deg = max(self.max_tracking_error_deg, error)
        if row['ink']:
            # Keep the last tick for each planned ink point, including any retries.
            self.ink_contacts[point] = step.contact.normal_force_n > 0
        row.update(measured_after_deg=measured.tolist(), tracking_error_deg=error,
                   normal_force_n=step.contact.normal_force_n,
                   penetration_mm=step.contact.penetration_mm, peak_force_n=step.peak_force_n,
                   peak_penetration_mm=step.peak_penetration_mm)
        self.log.write(json.dumps(row) + '\n')


def follow(bus, q, marks, ids, log, *, no_lead_cap=False):
    """Run hardware.follow using elapsed physics time for tracking deadlines."""
    first_step = len(bus.steps)
    recorded = _RunLog(bus, q, log)
    # Goal writes advance the clock, including the controller's 30 Hz interval.
    clock = SimpleNamespace(monotonic=lambda: bus.data.time, sleep=lambda _: None)
    max_lead = hardware.MAX_LEAD
    try:
        if no_lead_cap:
            hardware.MAX_LEAD = 1e9
        with patch.object(hardware, 'time', clock):
            hardware.follow(bus, q, marks, ids, recorded)
    finally:
        hardware.MAX_LEAD = max_lead
    steps = bus.steps[first_step:]
    return {
        'max_tracking_error_deg': recorded.max_tracking_error_deg,
        'max_contact_force_n': max(step.peak_force_n for step in steps),
        'max_penetration_mm': max(step.peak_penetration_mm for step in steps),
        'ink_contact_fraction': sum(recorded.ink_contacts.values()) / max(1, len(recorded.ink_contacts)),
    }


def run(args):
    grid = virtual_grid()
    batch = selection(args.color, args.start, args.count, strokes_path=args.strokes)
    q, _, marks, ids = trajectory(batch, grid)
    kp = DEFAULT_KP if args.kp is None else args.kp
    force = DEFAULT_FORCE if args.force is None else args.force
    bus = MujocoBus(q[0], grid=grid, kp=kp, force=force)
    directory = Path('out/simbus')
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', prefix=f'{args.color}-{args.start}-', suffix='.jsonl',
                            dir=directory, delete=False) as log:
        log.write(json.dumps({'colour': args.color, 'start': args.start, 'labels': [s[1] for s in batch],
                              'kp': kp, 'force': force, 'no_lead_cap': args.no_lead_cap}) + '\n')
        stats = follow(bus, q, marks, ids, log, no_lead_cap=args.no_lead_cap)
        log.write('{"completed":true}\n')
    print(json.dumps({'strokes': len(batch), **stats, 'log': str(Path(log.name).relative_to(Path.cwd()))}))
