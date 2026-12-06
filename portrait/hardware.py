"""Locally taught SO-101 follower path. Hardware imports occur only for USB commands."""
import hashlib
import json
import os
import signal
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4
import numpy as np
from .model import JOINTS, fit_tip, forward, resolve_tip
from .path import (
    build_quick_grid,
    check_grid,
    corners_from_cam_to_grid,
    cross_metrics,
    infer_grid_size,
    resolve_layout,
    resolve_size,
    selection,
    strokes_digest,
    trajectory,
)

ARM=list(JOINTS)
# Largest commanded lead (deg) of a joint over its measured angle. Must exceed 5V gravity sag
# (~1.65 deg) plus the stiction deadband (~1.5 deg) or upward moves stall; it still halves the
# ~8 deg an uncapped trim reached against a blocked nib.
MAX_LEAD=4.0
# Largest joint shortfall (deg) an ink point may end with once the arm has stopped: the page holding
# the nib up is ~1 deg here; more than that is a blocked arm and must time out.
PAPER_SHORTFALL=1.5
STS3215_MODEL_NUMBER=777


def _motor_calibration_state(calibration):
    if not isinstance(calibration, dict) or set(calibration) != {*ARM, 'gripper'}:
        raise ValueError('calibrate this follower and reuse the same robot ID')
    digest = hashlib.sha256(json.dumps(calibration, sort_keys=True).encode()).hexdigest()
    spans = np.array([calibration[j]['range_max'] - calibration[j]['range_min'] for j in ARM], dtype=float)
    if not np.isfinite(spans).all() or np.any(spans <= 0):
        raise ValueError('the saved arm motor ranges are invalid; calibrate the follower again')
    limits = spans * 180 / 4095
    return digest, limits


def _saved_motor_calibration(robot_id):
    """Find the follower's calibration file without importing LeRobot or opening USB."""
    cache = Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache')
    hf_home = Path(os.environ.get('HF_HOME') or cache / 'huggingface').expanduser()
    lerobot_home = Path(os.environ.get('HF_LEROBOT_HOME') or hf_home / 'lerobot').expanduser()
    root = Path(os.environ.get('HF_LEROBOT_CALIBRATION') or lerobot_home / 'calibration').expanduser()
    file = root / 'robots' / 'so_follower' / f'{robot_id}.json'
    try:
        return json.loads(file.read_text())
    except FileNotFoundError:
        return None


def _check_run_calibration(profile, record, digest, limits, q):
    if record['calibration'] != digest:
        raise ValueError(
            f'The motor calibration differs from the one used to teach {profile}. '
            'Re-teach this colour on the same setup using Teach colour or teach --replace.'
        )
    safe_limits = limits - .5
    beyond = np.abs(q) > safe_limits
    if np.any(beyond):
        target, joint = np.argwhere(beyond)[0]
        point = 'R1C1 hover' if target == 0 else f'joint target {target}'
        raise ValueError(
            f'Route exceeds the calibrated range at {point}: {ARM[joint]} needs {q[target, joint]:+.2f}° '
            f'with a safe range of ±{safe_limits[joint]:.2f}°. Check the taught poses and layout.'
        )


def _follower(port, robot_id):
    from lerobot.robots.so_follower import SO101Follower,SO101FollowerConfig

    return SO101Follower(SO101FollowerConfig(port=port,id=robot_id,use_degrees=True,cameras={}))


@contextmanager
def connection(port,robot_id):
    robot=_follower(port,robot_id)
    if not set(ARM+['gripper'])==set(robot.calibration):
        raise ValueError('calibrate this follower and reuse the same robot ID')
    bus=robot.bus
    try:
        bus.connect()
        if not bus.is_calibrated:
            raise ValueError('stored motor calibration does not match the connected arm')
        calibration={j:asdict(c) for j,c in robot.calibration.items()}
        digest,limits=_motor_calibration_state(calibration)
        yield bus,digest,limits
    finally:
        if bus.is_connected:
            bus.disconnect(disable_torque=False)


def _read_positions(bus, *, normalize=True, allow_individual=False):
    try:
        positions = bus.sync_read('Present_Position', ARM, normalize=normalize, num_retry=1)
        if not all(joint in positions for joint in ARM):
            raise ConnectionError('group read returned an incomplete motor position sample')
    except ConnectionError:
        if not allow_individual:
            raise
        # Only use the slower individual reads when the arm is stationary or about to hold.
        positions = {}
        for joint in ARM:
            try:
                positions[joint] = bus.read('Present_Position', joint, normalize=normalize, num_retry=1)
            except ConnectionError as single_error:
                raise ConnectionError(f'Could not read {joint} (motor ID {ARM.index(joint) + 1}). '
                                      'Check motor power and the bus connections before trying again.') from single_error
    if not np.isfinite([positions[joint] for joint in ARM]).all():
        raise RuntimeError('nonfinite motor observation')
    return {joint: positions[joint] for joint in ARM}


def angles(bus, *, allow_individual=False):
    return np.array(list(_read_positions(bus, allow_individual=allow_individual).values()), dtype=float)


def stationary(bus):
    a=angles(bus, allow_individual=True)
    time.sleep(.15)
    b=angles(bus, allow_individual=True)
    if np.max(abs(a-b))>.6: raise ValueError('support the arm and hold the pose still')
    return b


def torque(bus):
    return [bus.read('Torque_Enable',j,normalize=False) for j in ARM]


def _enable_arm_torque(bus):
    bus.enable_torque(ARM, num_retry=1)
    unconfirmed = []
    for joint in ARM:
        try:
            enabled = bus.read('Torque_Enable', joint, normalize=False, num_retry=1) == 1
        except (ConnectionError, RuntimeError):
            enabled = False
        if not enabled:
            unconfirmed.append(f'{joint} (motor ID {ARM.index(joint) + 1})')
    if unconfirmed:
        raise ConnectionError(f'Could not confirm arm torque on {", ".join(unconfirmed)}. '
                              'Check motor power and run check-bus before retrying.')


def profile_path(args):
    if not args.id or any(not(c.isascii() and (c.isalnum() or c in '-_')) for c in args.id):
        raise ValueError('use a short alphanumeric robot ID')
    return Path('local')/args.id/(args.color+'.json')


def _args_tip(args):
    mount = getattr(args, 'mount', None) or 'gripper'
    tip = resolve_tip(
        mount=mount,
        pen_extension_mm=getattr(args, 'pen_extension', None),
        mount_angle=getattr(args, 'mount_angle', 90.0),
        tip=getattr(args, 'tip', None),
    )
    return mount, tip


def _prompt_cross_with_spacer(bus, label_rc, tip, on_phase=None):
    while True:
        if on_phase is not None:
            on_phase('contact')
        input(f'{label_rc}, writing contact. Hold still and press Enter: ')
        c_q = stationary(bus)
        if on_phase is not None:
            on_phase('spacer')
        input(f'{label_rc}, 8 mm spacer on the same cross. Hold still and press Enter: ')
        h_q = stationary(bus)
        dz, drift, d_roll, d_pitch = cross_metrics(c_q, h_q, tip=tip)
        if 3.0 <= dz <= 16.0 and drift <= 9.0:
            print(f'  OK {label_rc}: lift={dz:.1f} mm, drift={drift:.1f} mm')
            return c_q, h_q
        hint = ' (arm did not lift — slide an 8 mm spacer under the pen tip!)' if abs(dz) < 1.5 else ''
        print(
            f'  Retry {label_rc}: measured lift={dz:.1f} mm (need 3..16){hint}, '
            f'drift={drift:.1f} mm (need <=9), tilt delta=(roll {d_roll:.1f} deg, pitch {d_pitch:.1f} deg). '
            'Keep wrist tilt steady (or run calibrate-tip if using a custom grip).'
        )


def _prompt_corner_match(bus, label_rc, ref_q):
    ref_roll = float(ref_q[4])
    ref_pitch = float(ref_q[1:4].sum())
    while True:
        input(f'{label_rc}, writing contact. Hold still and press Enter: ')
        q = stationary(bus)
        d_roll = float(q[4] - ref_roll)
        d_pitch = float(q[1:4].sum() - ref_pitch)
        if abs(d_roll) <= 30.0 and abs(d_pitch) <= 38.0:
            print(f'  OK {label_rc}: delta vs ref=(roll {d_roll:+.1f} deg, pitch {d_pitch:+.1f} deg)')
            return q
        print(
            f'  Retry {label_rc}: wrist tilted too far from ref '
            f'(roll {d_roll:+.1f} deg, pitch {d_pitch:+.1f} deg). Match first hand angle!'
        )


def _save_taught_profile(path, args, mount, tip, recorded_size, digest, grid, source='hand-taught'):
    record = {
        'schema': 1, 'source': source, 'id': args.id, 'color': args.color,
        'profile_id': uuid4().hex,
        'mount': mount, 'tip': tip.tolist(), 'paper_mm': np.round(recorded_size, 2).tolist(),
        'calibration': digest, 'grid': grid.tolist(),
    }
    with path.open('x') as f:
        json.dump(record, f, indent=1)
    print(f'Saved {path} (paper_mm={record["paper_mm"]})')


def _teach_from_cam(args, path, mount, tip, digest):
    from .camera import capture_frame_rgb, detect_paper_quad, find_so101_camera

    cal_path = path.parent / 'cam_calibration.json'
    if not cal_path.is_file():
        raise ValueError(f'{cal_path} missing; run calibrate-cam first')
    cal = json.loads(cal_path.read_text())
    if cal.get('calibration') != digest:
        raise ValueError('motor calibration changed; re-run calibrate-cam')

    saved_tip = resolve_tip(tip=cal['tip'])
    saved_mount = cal.get('mount', 'gripper')
    has_tip = getattr(args, 'tip', None) is not None or (
        mount != 'gripper' and getattr(args, 'pen_extension', None) is not None
    )
    if mount != saved_mount and not has_tip:
        raise ValueError(f'camera calibration used mount={saved_mount}; supply the new --tip or re-run calibrate-cam')
    use_tip = tip if has_tip else saved_tip
    touch_z = getattr(args, 'touch_z', False)
    if (mount != saved_mount or np.max(abs(use_tip - saved_tip)) > 0.5) and not touch_z:
        raise ValueError('camera calibration used a different pen position; pass --touch-z to teach the new height')

    cam_role = getattr(args, 'cam', None) or cal.get('cam_role', 'phone')
    spec = find_so101_camera(explicit_index=getattr(args, 'index', None), cam_role=cam_role)
    if spec is None:
        raise RuntimeError('No camera found for --from-cam')
    if 'cam_index' in cal and spec.index != cal['cam_index']:
        raise ValueError('camera index changed; re-run calibrate-cam')

    input('Move the arm clear off the white sheet so the overhead camera can see all 4 corners, then press Enter: ')
    frame = capture_frame_rgb(spec)
    if 'frame_size_px' in cal and list(frame.shape[1::-1]) != cal['frame_size_px']:
        raise ValueError('camera frame size changed; re-run calibrate-cam')
    dbg = path.parent / 'last_cam_paper.png'
    px_corners = detect_paper_quad(frame, debug_out=dbg)

    H = np.asarray(cal['homography_px_to_xy'], dtype=float)
    pts_h = np.hstack([px_corners, np.ones((4, 1))])
    mapped = (H @ pts_h.T).T
    xy_mm = mapped[:, :2] / mapped[:, 2:3]

    z_plane = list(cal['z_plane_abc'])
    dz_mm = float(cal['dz_mm'])
    seed_q = np.asarray(cal['seed_q'], dtype=float)

    if not touch_z:
        print('Note: reusing the desk height from calibrate-cam. If the board, sheet stack or pen changed, '
              'rerun with --touch-z before drawing.')
    else:
        with connection(args.port, args.id) as (bus, _, _):
            if any(torque(bus)):
                raise ValueError('support the arm, then use release before touching Z height')
            input('Touch the pen gently to the CENTER of the new sheet and press Enter: ')
            q_z = stationary(bus)
            p_z = forward(q_z, tip=use_tip)[0]
            z_plane[2] += float(p_z[2] - (z_plane[0] * p_z[0] + z_plane[1] * p_z[1] + z_plane[2]))
            seed_q = q_z

    margin_mm = float(getattr(args, 'margin', 12.0))
    grid, recorded_size = corners_from_cam_to_grid(
        xy_mm, z_plane, dz_mm, seed_q, margin_mm=margin_mm, tip=use_tip,
    )
    _save_taught_profile(path, args, mount, use_tip, recorded_size, digest, grid)
    print(f'Detected sheet drawable area: {recorded_size.round(1).tolist()} mm (overlay saved: {dbg})')


def teach(args):
    path=profile_path(args)
    backup=None
    if path.exists():
        if not getattr(args,'replace',False):
            raise ValueError(f'{path} exists; pass --replace to back it up and teach a new sheet or mount')
        backup=path.with_suffix(f'.{time.strftime("%Y%m%d-%H%M%S")}.bak.json')
        path.rename(backup)
        print(f'Backed up the old profile to {backup}')
    try:
        _teach(args,path)
    except BaseException:
        # A teach stopped half way leaves no new profile; put the old one back so drawing still works.
        if backup is not None and not path.exists():
            backup.rename(path)
            print(f'Teach did not finish; restored {path}')
        raise


def _teach(args,path):
    mount, tip = _args_tip(args)
    paper_size = getattr(args, 'paper_size', None)
    auto_size = getattr(args, 'auto_size', False)
    quick = getattr(args, 'quick', False)
    from_cam = getattr(args, 'from_cam', False)
    path.parent.mkdir(parents=True,exist_ok=True)
    if from_cam:
        with connection(args.port, args.id) as (_, digest, __):
            pass
        _teach_from_cam(args, path, mount, tip, digest)
        return
    with connection(args.port,args.id) as (bus,digest,limits):
        if any(torque(bus)): raise ValueError('support the arm, then use release before hand teaching')
        size_desc = 'auto' if auto_size else f'{resolve_size(paper_size).round(1).tolist()} mm'
        print(f'Teaching mount={mount} (tip={np.round(tip,2).tolist()} mm, paper={size_desc}). Keep the roll and nib inclination consistent.')
        if quick:
            lift_mm = float(getattr(args, 'lift', 8.0))
            if getattr(args, 'spacer', False):
                c00, h00 = _prompt_cross_with_spacer(bus, 'R1C1 (far-left)', tip)
            else:
                input('R1C1 (far-left), writing contact. Hold still and press Enter: ')
                c00 = stationary(bus)
                h00 = None
            c02 = _prompt_corner_match(bus, 'R1C3 (far-right)', c00)
            c20 = _prompt_corner_match(bus, 'R3C1 (near-left)', c00)
            c22 = _prompt_corner_match(bus, 'R3C3 (near-right)', c00)
            grid = build_quick_grid(c00, h00, c02, c20, c22, tip=tip, size_mm=paper_size, auto_size=auto_size, dz_mm=lift_mm)
            recorded_size = infer_grid_size(grid, tip=tip) if auto_size else resolve_size(paper_size)
        else:
            grid=np.empty((2,3,3,5))
            for row in range(3):
                for col in range(3):
                    label_rc = f'R{row+1}C{col+1}'
                    while True:
                        grid[0, row, col], grid[1, row, col] = _prompt_cross_with_spacer(bus, label_rc, tip)
                        done_count = row * 3 + col + 1
                        completed = np.array([grid[:, r, c, :] for r in range(3) for c in range(3) if r * 3 + c < done_count])
                        roll_sp = float(np.ptp(completed[..., 4]))
                        pitch_sp = float(np.ptp(completed[..., 1:4].sum(axis=-1)))
                        if roll_sp > 32.0 or pitch_sp > 40.0:
                            ref_roll = float(grid[0, 0, 0, 4])
                            ref_pitch = float(grid[0, 0, 0, 1:4].sum())
                            cur_roll = float(grid[0, row, col, 4])
                            cur_pitch = float(grid[0, row, col, 1:4].sum())
                            print(
                                f'  Retry {label_rc}: wrist angle drifted too far from R1C1 '
                                f'(roll {cur_roll - ref_roll:+.1f} deg, pitch {cur_pitch - ref_pitch:+.1f} deg; '
                                f'spread roll={roll_sp:.1f}/32, pitch={pitch_sp:.1f}/40). Match R1C1 hand angle!'
                            )
                            continue
                        print(f'  OK {label_rc}: wrist spread=(roll {roll_sp:.1f} deg, pitch {pitch_sp:.1f} deg)')
                        break
            check_grid(grid, tip=tip, size_mm=paper_size, auto_size=auto_size)
            recorded_size = infer_grid_size(grid, tip=tip) if auto_size else resolve_size(paper_size)
        if np.any(abs(grid)>limits-.5):raise ValueError('a taught point is too close to a motor stop')
        _save_taught_profile(path, args, mount, tip, recorded_size, digest, grid)


def hold(bus):
    # A second Ctrl-C (or a double-clicked GUI Stop) arriving here would abort the hold and leave the
    # servos chasing the last goal, up to MAX_LEAD ahead. Defer SIGINT until the hold is written.
    deferred=[]
    main=threading.current_thread() is threading.main_thread()
    previous=signal.signal(signal.SIGINT,lambda *_a:deferred.append(True)) if main else None
    try:
        measured=_read_positions(bus, normalize=False, allow_individual=True)
        bus.sync_write('Goal_Position',measured,normalize=False)
    finally:
        if main:
            signal.signal(signal.SIGINT,previous)
    if deferred:
        # Deliver the deferred Ctrl-C now that the pose is held; SIG_IGN means it was meant to be dropped.
        if callable(previous):
            previous(signal.SIGINT,None)
        elif previous==signal.SIG_DFL:
            signal.raise_signal(signal.SIGINT)


def _slew_to_start(bus, target_q, rate=30.):
    if any(bus.read('Operating_Mode', j, normalize=False) != 0 for j in ARM):
        raise ValueError('configure the follower motors for position control')
    input('Make sure the pen is lifted clear above the sheet, then press Enter to move gently to R1C1 hover: ')
    states = torque(bus)
    if len(set(states)) != 1:
        raise ValueError('unexpected mix of enabled and disabled arm joints')
    start_q = stationary(bus)
    hold(bus)
    max_delta = float(np.max(abs(target_q - start_q)))
    n_steps = max(1, int(np.ceil(max_delta / 0.8)))
    try:
        if not all(states):
            _enable_arm_torque(bus)
        for step in range(1, n_steps + 1):
            alpha = step / n_steps
            goal = start_q + alpha * (target_q - start_q)
            # Closed-loop guard: a growing gap means the arm or nib is blocked, so stop marching the goal.
            lag = float(np.max(abs(goal - angles(bus))))
            if lag > 2 * MAX_LEAD:
                raise RuntimeError(f'slew blocked ({lag:.1f} deg behind); clear the arm path and retry')
            bus.sync_write('Goal_Position', dict(zip(ARM, goal.tolist())))
            time.sleep(1.0 / rate)
        # Keep commanding target_q (don't overwrite Goal_Position with sagged Present_Position) and let 5V servos settle
        bus.sync_write('Goal_Position', dict(zip(ARM, target_q.tolist())))
        settle_end = time.monotonic() + 0.6
        while time.monotonic() < settle_end:
            if np.max(abs(angles(bus) - target_q)) < 2.0:
                break
            time.sleep(1.0 / rate)
        off = float(np.max(abs(angles(bus) - target_q)))
        if off > 3.0:
            raise RuntimeError(f'slew ended {off:.1f} deg from R1C1 hover; support the arm and re-teach or retry')
    except BaseException as exc:
        _hold_after_failure(bus, exc)
        raise


def _hold_after_failure(bus, original_error):
    try:
        hold(bus)
    except (OSError, RuntimeError) as exc:
        reason = str(original_error).rstrip('.') or type(original_error).__name__
        raise ConnectionError(f'{reason}. Could not verify a hold: {exc} '
                              'Support the arm and switch off motor power.') from original_error


def settled(bus,attempts=12):
    """stationary(), allowing ~2 s for a just-slewed, powered arm to stop ringing."""
    for attempt in range(attempts):
        try:
            return stationary(bus)
        except ValueError:
            if attempt==attempts-1:
                raise


def follow(bus,q,marks,ids,log,rate=30.):
    # Right after --go-start the servos are still settling; a single 0.15 s check failed every first batch.
    current=settled(bus)
    if np.max(abs(current-q[0]))>3.0:
        off = {j: round(float(c - t), 1) for j, c, t in zip(ARM, current, q[0]) if abs(c - t) > 3.0}
        raise ValueError(
            f'start with the nib at taught R1C1 hover within 3 degrees of the recorded pose (off={off}; or pass --go-start)'
        )
    if any(bus.read('Operating_Mode',j,normalize=False)!=0 for j in ARM):
        raise ValueError('configure the follower motors for position control')
    states=torque(bus)
    if len(set(states))!=1:
        raise ValueError('unexpected mix of enabled and disabled arm joints')
    if not all(states):
        hold(bus)
    start=time.monotonic()
    trim = np.zeros(len(ARM), dtype=float)
    prev_goal = current.copy()
    try:
        if not all(states):
            _enable_arm_torque(bus)
        for i,target in enumerate(q):
            deadline=time.monotonic()+3.
            prev_q = None
            stalled = 0
            iters = 0
            trim *= 0.96
            while True:
                current=angles(bus)
                error=target-current
                if np.max(abs(error))>12:
                    raise RuntimeError('arm is too far from the planned path')
                if prev_q is not None and np.max(abs(current - prev_q)) < 0.15:
                    stalled += 1
                else:
                    stalled = 0
                prev_q = current
                # Cancel 5V gravity sag whenever a step takes >1 tick so moving strokes stay lifted above the page
                trim_before = trim.copy()
                # Not on ink points: the paper blocks the nib, so the integrator only wound trim into the
                # sheet, pressing harder and pushing the nib sideways until stiction let go (the shake).
                if iters >= 1 and not marks[i]:
                    gain = 0.22 if stalled >= 2 else 0.10
                    trim = np.clip(trim + gain * error, -5.0, 5.0)
                step_cap = min(4.5, 0.8 + 0.35 * stalled)
                aim = (target + trim) - prev_goal
                goal = prev_goal + aim * min(1.0, step_cap / max(np.max(abs(aim)), 1e-9))
                # Anti-windup: a goal far beyond the measured pose means something (paper, board, a hand)
                # is blocking that joint. Cap each joint's lead so its servo never presses harder than
                # MAX_LEAD degrees of position error, and stop integrating trim on that joint only
                # (conditional integration) so it cannot keep growing. Other joints keep their trim.
                lead = goal - current
                saturated = abs(lead) > MAX_LEAD
                if saturated.any():
                    goal = np.where(saturated, current + np.clip(lead, -MAX_LEAD, MAX_LEAD), goal)
                    trim = np.where(saturated, trim_before, trim)
                prev_goal = goal
                bus.sync_write('Goal_Position',dict(zip(ARM,goal.tolist())))
                log.write(json.dumps({'s':round(time.monotonic()-start,3),'point':i,'stroke':int(ids[i]),
                                      'ink':bool(marks[i]),'goal_deg':goal.tolist(),'measured_deg':current.tolist()})+'\n')
                if time.monotonic()>deadline:
                    blocked = ', '.join(f'{j} {e:+.1f} deg' for j, e in zip(ARM, goal - current) if abs(e) > 1.0)
                    hint = f' ({blocked} commanded past the measured angle, {MAX_LEAD:g} deg lead cap: blocked, snagged or under-torqued)' if blocked else ''
                    raise RuntimeError(f'tracking timeout at point {i}{hint}; inspect the sheet before resuming')
                time.sleep(1/rate)
                tol = 0.65 if (iters < 15 or i == len(q) - 1) else 0.95
                if np.max(abs(error)) < tol:
                    break
                # Without trim a nib resting on the paper may stay short of the goal; once the goal has
                # arrived and the arm has stopped, move on instead of waiting for the timeout. Only for a
                # paper-sized shortfall: a blocked or frozen arm still times out.
                if (marks[i] and stalled >= 2 and np.max(abs(error)) < PAPER_SHORTFALL
                        and not saturated.any() and np.allclose(goal, target + trim)):
                    break
                iters += 1
    except BaseException as exc:
        _hold_after_failure(bus, exc)
        raise
    else:
        hold(bus)


def run(args):
    path=profile_path(args)
    record=json.loads(path.read_text())
    if (record['schema'],record['source'],record['id'],record['color'])!=(1,'hand-taught',args.id,args.color):
        raise ValueError('wrong arm or marker profile')
    job_dir=path.parent
    profile_id=record.get('profile_id','')
    if getattr(args,'job',None):
        from .jobs import load, profile_key
        job=load(args.id,args.job)
        job.apply(args)
        job_dir=job.directory
        profile_id=profile_key(record)
        if not np.allclose(job.paper_mm,resolve_size(record.get('paper_mm')),rtol=0.0,atol=1.0):
            raise ValueError('marker profile paper size differs from the job; teach the marker on the job sheet')
        bound=job.logged_profile(args.color)
        if bound and bound!=profile_id and args.mode!='swatch':
            raise ValueError('the taught profile changed for this job colour; restore that profile or start a new job')
    record_mount=record.get('mount','gripper')
    requested_mount=getattr(args,'mount',None)
    if requested_mount is not None and requested_mount!=record_mount:
        raise ValueError(f'{path} was taught for mount={record_mount!r}, not {requested_mount!r}; use a matching --id')
    if 'tip' in record:
        tip=resolve_tip(tip=record['tip'])
    else:
        tip=resolve_tip(record_mount)
    requested_tip=getattr(args,'tip',None)
    pen_extension=getattr(args,'pen_extension',None)
    if requested_tip is not None or pen_extension is not None:
        asked=resolve_tip(record_mount,pen_extension,getattr(args,'mount_angle',90.0),tip=requested_tip)
        if np.max(abs(asked-tip))>0.5:
            raise ValueError(f'{path} was taught with tip {tip.tolist()} mm; requested tip is {asked.round(1).tolist()} mm. '
                             'Re-teach with --replace after moving the pen.')
    paper_mm=getattr(args,'paper_size',None) or record.get('paper_mm',None)
    z_offset_mm = float(getattr(args, 'z_offset', 0.0) or 0.0)
    scale=getattr(args,'scale',None)
    offset=getattr(args,'offset',None)
    fraction,shift=resolve_layout(scale,offset)
    layout={'scale':fraction,'offset_mm':shift.tolist()}
    resume=getattr(args,'resume',False) or (job_dir!=path.parent and args.mode=='draw' and getattr(args,'start',None) is None)
    if resume:
        if args.mode=='swatch':raise ValueError('--resume applies to draw and air batches')
        if getattr(args,'start',None) is not None:raise ValueError('pass either --start or --resume')
        from .progress import resume_start
        args.start,stop=resume_start(job_dir,args.color,getattr(args,'strokes',None),
                                      profile_id=profile_id,layout=layout)
        args.count=min(args.count,stop-args.start)
    elif getattr(args,'start',None) is None:
        args.start=0
    batch=selection(args.color,args.start,args.count,args.mode=='swatch',strokes_path=getattr(args,'strokes',None),size_mm=paper_mm,
                    scale=None if args.mode=='swatch' else scale,offset_mm=None if args.mode=='swatch' else offset)
    q,_,marks,ids=trajectory(batch,np.array(record['grid']),air=args.mode=='air',tip=tip,size_mm=paper_mm,z_offset_mm=z_offset_mm)
    print(f'{len(batch)} strokes, {len(q)} joint targets (mount={record_mount}, paper_mm={resolve_size(paper_mm).round(1).tolist()}). From R1C1 hover back to R1C1 hover.')
    print('Starting arm angles in degrees:', dict(zip(ARM, q[0].round(2).tolist())))
    if not args.execute:
        try:
            calibration = _saved_motor_calibration(args.id)
            if calibration is not None:
                digest, limits = _motor_calibration_state(calibration)
                _check_run_calibration(path, record, digest, limits, q)
                print('Offline preflight: saved motor calibration and route limits pass.')
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f'Offline preflight: {exc}')
        return
    if not args.port:raise ValueError('provide --port to execute')
    with connection(args.port,args.id) as (bus,digest,limits):
        _check_run_calibration(path, record, digest, limits, q)
        if getattr(args, 'go_start', False) and np.max(abs(angles(bus, allow_individual=True) - q[0])) > 3.0:
            _slew_to_start(bus, q[0])
        folder=job_dir/'logs';folder.mkdir(exist_ok=True)
        logfile=folder/f'{time.time_ns()}-{args.color}-{args.mode}-{args.start}.jsonl'
        print('Motor log',logfile,flush=True)
        strokes_path=getattr(args,'strokes',None)
        with logfile.open('x',buffering=1) as log:
            log.write(json.dumps({'mode':args.mode,'colour':args.color,'start':args.start,'labels':[s[1] for s in batch],
                                  'strokes':strokes_path,'strokes_sha256':strokes_digest(strokes_path),'layout':layout,
                                  'profile_id':profile_id})+'\n')
            try:
                follow(bus,q,marks,ids,log)
            except BaseException as exc:
                # Ctrl-C, a serial fault and a tracking timeout look identical in the motor trace; keep the reason.
                log.write(json.dumps({'stopped':type(exc).__name__,'reason':str(exc)})+'\n')
                raise
            log.write('{"completed":true}\n')


def check_bus(args):
    """Sample each SO-101 motor without changing its torque, position or configuration."""
    bus = _follower(args.port, args.id).bus
    joints = [*ARM, 'gripper']
    rounds = 5
    models = {joint: [] for joint in joints}
    position_reads = dict.fromkeys(joints, 0)
    try:
        # Skip the all-or-nothing handshake so every motor gets a result.
        bus.connect(handshake=False)
        for _ in range(rounds):
            for joint in joints:
                models[joint].append(bus.ping(joint))
                try:
                    bus.read('Present_Position', joint, normalize=False)
                except (ConnectionError, RuntimeError):
                    continue
                position_reads[joint] += 1
    finally:
        if bus.is_connected:
            bus.disconnect(disable_torque=False)

    failed = []
    for joint in joints:
        name = f'{joint} (motor ID {bus.motors[joint].id})'
        model_matches = models[joint].count(STS3215_MODEL_NUMBER)
        unexpected = sorted({model for model in models[joint] if model not in (None, STS3215_MODEL_NUMBER)})
        model_note = f'; unexpected models {unexpected}' if unexpected else ''
        print(f'{name}: model {STS3215_MODEL_NUMBER} {model_matches}/{rounds}, '
              f'position {position_reads[joint]}/{rounds}{model_note}', flush=True)
        if model_matches != rounds or position_reads[joint] != rounds:
            failed.append(name)
    if failed:
        raise ConnectionError(f'Unreliable motor bus response from {", ".join(failed)}. '
                              'Support the arm, switch off motor power, and check the motor cables and power connection.')
    print('All six motors answered every read. This check applies no motion or torque changes.')


def release(args):
    if not args.supported:
        raise ValueError('physically support the arm first; then pass --supported')
    robot = _follower(args.port, args.id)
    calibration = robot.calibration
    _motor_calibration_state({joint: asdict(cal) for joint, cal in calibration.items()})
    bus = robot.bus
    verified, unavailable, released = [], [], []
    try:
        # A missing motor prevents movement, but supported torque release can verify each
        # responding joint individually. The gripper is never written by this command.
        bus.connect(handshake=False)
        for joint in ARM:
            saved = calibration[joint]
            motor = bus.motors[joint]
            name = f'{joint} (motor ID {motor.id})'
            model = bus.ping(joint, num_retry=1)
            if model is None:
                unavailable.append(name)
                continue
            if motor.model != 'sts3215' or model != STS3215_MODEL_NUMBER or motor.id != saved.id:
                raise ValueError(f'{name} does not match the saved SO-101 configuration. Check the robot ID and USB port.')
            try:
                actual = tuple(bus.read(register, joint, normalize=False, num_retry=1) for register in
                               ('Min_Position_Limit', 'Max_Position_Limit', 'Homing_Offset'))
            except ConnectionError:
                unavailable.append(name)
                continue
            if actual != (saved.range_min, saved.range_max, saved.homing_offset):
                raise ValueError(f'{name} calibration does not match the selected follower. Check the robot ID and USB port.')
            verified.append((joint, name))
        for joint, name in verified:
            try:
                bus.disable_torque(joint, num_retry=1)
                off = bus.read('Torque_Enable', joint, normalize=False, num_retry=1) == 0
            except (ConnectionError, RuntimeError):
                off = False
            if off:
                released.append(name)
            else:
                unavailable.append(name)
    finally:
        if bus.is_connected:
            bus.disconnect(disable_torque=False)
    if unavailable:
        confirmed = ', '.join(released) if released else 'none'
        raise ConnectionError(f'Torque off confirmed for {confirmed}. Could not confirm release on '
                              f'{", ".join(unavailable)}. Keep the arm supported and switch off motor power.')
    print('Five arm joints released. The gripper setting is untouched.')


def grip(args):
    """Tighten (or --open / --release) the SO-101 gripper motor without moving the 5 arm joints."""
    with connection(args.port, args.id) as (bus, _, __):
        if getattr(args, 'release', False):
            bus.write('Torque_Enable', 'gripper', 0, normalize=False)
            print('Gripper torque disabled.')
            return
        cur = float(bus.read('Present_Position', 'gripper'))
        torque_limit = max(100, min(1000, int(getattr(args, 'torque', 750))))
        if getattr(args, 'pos', None) is not None:
            target = float(args.pos)
        elif getattr(args, 'open', False):
            squeeze = getattr(args, 'squeeze', None)
            target = min(100.0, cur + float(25.0 if squeeze is None else squeeze))
        else:
            squeeze = getattr(args, 'squeeze', None)
            target = max(0.0, cur - float(6.0 if squeeze is None else squeeze))
        target = float(np.clip(target, 0.0, 100.0))
        holding = bool(bus.read('Torque_Enable', 'gripper', normalize=False))
        if holding:
            # Already gripping a marker: never drop torque (the pen could fall onto the sheet).
            # Torque_Limit is a RAM register and can change while torque stays on.
            bus.write('Torque_Limit', 'gripper', torque_limit, normalize=False)
            bus.write('Goal_Position', 'gripper', target)
        else:
            # Re-apply torque ceiling before enabling so LeRobot's 25% overload/50% limit doesn't let the pen slip
            bus.write('Max_Torque_Limit', 'gripper', torque_limit, normalize=False)
            bus.write('Torque_Limit', 'gripper', torque_limit, normalize=False)
            bus.write('Protection_Current', 'gripper', min(500, max(250, torque_limit // 2)), normalize=False)
            bus.write('Overload_Torque', 'gripper', 60, normalize=False)
            # Goal first, so enabling torque cannot snap the jaws toward a stale goal register.
            bus.write('Goal_Position', 'gripper', target)
            bus.write('Torque_Enable', 'gripper', 1, normalize=False)
        print(
            f'Gripper locked tight: present={cur:.1f}% -> goal={target:.1f}% '
            f'(Max_Torque_Limit={torque_limit}/1000). Arm joints 1..5 unchanged.'
        )


def calibrate_tip(args):
    """Measure custom tool tip [x, y, z] mm by pivoting on one dot across 4 wrist tilts."""
    n_poses = getattr(args, 'poses', 4)
    if n_poses < 3:
        raise ValueError('need at least 3 pivot poses')
    with connection(args.port, args.id) as (bus, _, _):
        if any(torque(bus)):
            raise ValueError('support the arm, then use release before calibrating tip')
        poses = []
        print(f'Keep the pen tip pressed on ONE single dot (R2C2) while tilting/rolling wrist differently for {n_poses} poses.')
        for k in range(n_poses):
            input(f'Pivot pose {k+1}/{n_poses}: hold tip on same dot with a new wrist angle and press Enter: ')
            poses.append(stationary(bus))
        tip_est, err_mm = fit_tip(poses)
        rounded = [round(float(v), 2) for v in tip_est]
        print(f'Measured TIP (mm): {rounded}  (pivot spread residual={err_mm:.2f} mm)')
        print(f'Pass this to teach/sim: --tip {rounded[0]} {rounded[1]} {rounded[2]}')


def check_touched_sheet(pts_3d, diag_tol_mm=6.0, plane_tol_mm=1.0):
    """Validate 4 touched paper corners and return the desk plane [a, b, c] with Z = a*X + b*Y + c.

    Points must be in touch order C1, C2, C3, C4, which runs around the sheet like the camera's
    corner labels; the homography pairs them with the pixel corners in that same order.

    A 4-point homography fits exactly, so it cannot reveal a bad touch on its own. The paper is a
    flat rectangle: touched in order it is a convex quad with equal opposite sides and equal
    diagonals, and all four corners lie on one plane. With 4 points a single bad corner shows up as
    1/4 of its height error, so 1 mm catches a >=4 mm lift. Two corners lifted by the same amount
    still look like a tilted flat board; the later grid checks and a test stroke must catch that.
    """
    pts = np.asarray(pts_3d, dtype=float).reshape(4, 3)
    if not np.isfinite(pts).all():
        raise ValueError('touched corners must be finite')
    xy = pts[:, :2]
    edges = np.roll(xy, -1, axis=0) - xy
    sides = np.linalg.norm(edges, axis=1)
    if sides.min() < 30.0:
        raise ValueError(
            f'touched corners are too close together (shortest side {sides.min():.1f} mm); '
            'touch the four different corner dots'
        )
    turns = edges[:, 0] * np.roll(edges, -1, axis=0)[:, 1] - edges[:, 1] * np.roll(edges, -1, axis=0)[:, 0]
    if not (np.all(turns > 0) or np.all(turns < 0)):
        raise ValueError('touched corners are out of order; touch C1, C2, C3, C4 around the sheet as labelled')
    d1 = float(np.linalg.norm(xy[2] - xy[0]))
    d2 = float(np.linalg.norm(xy[3] - xy[1]))
    tol = max(diag_tol_mm, 0.04 * max(d1, d2))
    if abs(d1 - d2) > tol or abs(sides[0] - sides[2]) > tol or abs(sides[1] - sides[3]) > tol:
        raise ValueError(
            f'touched corners are not a rectangle (diagonals {d1:.1f}/{d2:.1f} mm, '
            f'sides {sides.round(1).tolist()} mm); re-touch each corner dot at writing contact'
        )
    A = np.column_stack([pts[:, :2], np.ones(4)])
    z_abc, _, _, _ = np.linalg.lstsq(A, pts[:, 2], rcond=None)
    plane_err = float(np.max(abs(A @ z_abc - pts[:, 2])))
    if plane_err > plane_tol_mm:
        raise ValueError(
            f'touched corners are not on one flat sheet (off-plane {plane_err:.1f} mm); '
            'one corner was probably lifted or pressed too hard'
        )
    return z_abc


def calibrate_cam(args):
    """Calibrate pixel->robot homography & desk Z plane once using 4 detected paper corners."""
    from .camera import _cv2, capture_frame_rgb, detect_paper_quad, find_so101_camera, live_corner_monitor

    cv2 = _cv2()
    mount, tip = _args_tip(args)
    cam_role = getattr(args, 'cam', None) or 'phone'
    spec = find_so101_camera(explicit_index=getattr(args, 'index', None), cam_role=cam_role)
    if spec is None:
        raise RuntimeError('No camera found; pass --index or check aso104.json')

    profile_dir = Path('local') / args.id
    profile_dir.mkdir(parents=True, exist_ok=True)
    input(f'Move the arm clear off the white sheet so {spec.name} (/dev/video{spec.index}) sees all 4 corners, then press Enter: ')
    frame = capture_frame_rgb(spec)
    dbg = profile_dir / 'cam_calibration_corners.png'
    px_corners = detect_paper_quad(frame, debug_out=dbg)
    print(f'Detected 4 corners (C1..C4) — live OpenCV window opening (also saved {dbg})')

    lift_mm = float(getattr(args, 'lift', 8.0))
    if not (3.0 <= lift_mm <= 16.0):
        raise ValueError(f'--lift must be 3..16 mm (got {lift_mm:.1f})')
    use_spacer = bool(getattr(args, 'spacer', False))

    with live_corner_monitor(spec, px_corners) as monitor:
        with connection(args.port, args.id) as (bus, digest, limits):
            if any(torque(bus)):
                raise ValueError('support the arm, then use release before calibrating camera')
            if use_spacer:
                c0, h0 = _prompt_cross_with_spacer(
                    bus,
                    'C1 (red dot labeled C1)',
                    tip,
                    on_phase=lambda phase: monitor.set_step(
                        0,
                        'Step 1a: Touch pen tip to yellow C1 dot -> Enter'
                        if phase == 'contact'
                        else 'Step 1b: Lift onto 8 mm spacer above C1 -> Enter',
                    ),
                )
                dz_mm, _, _, _ = cross_metrics(c0, h0, tip=tip)
            else:
                monitor.set_step(0, 'Step 1/4: Touch pen tip to yellow C1 dot -> Enter')
                input('C1 (red dot labeled C1), writing contact. Hold still and press Enter: ')
                c0 = stationary(bus)
                dz_mm = lift_mm
            monitor.set_step(1, 'Step 2/4: Touch pen tip to yellow C2 dot -> Enter')
            c1 = _prompt_corner_match(bus, 'C2 (corner labeled C2)', c0)
            monitor.set_step(2, 'Step 3/4: Touch pen tip to yellow C3 dot -> Enter')
            c2 = _prompt_corner_match(bus, 'C3 (corner labeled C3)', c0)
            monitor.set_step(3, 'Step 4/4: Touch pen tip to yellow C4 dot -> Enter')
            c3 = _prompt_corner_match(bus, 'C4 (corner labeled C4)', c0)

    corner_qs = np.array([c0, c1, c2, c3], dtype=float)
    pts_3d = forward(corner_qs, tip=tip)
    z_abc = check_touched_sheet(pts_3d)
    H, _ = cv2.findHomography(px_corners.astype(np.float32), pts_3d[:, :2].astype(np.float32))
    if H is None:
        raise RuntimeError('Could not fit camera-to-robot homography')

    cal_path = profile_dir / 'cam_calibration.json'
    cal_data = {
        'schema': 1, 'id': args.id, 'cam_role': cam_role, 'cam_index': spec.index,
        'frame_size_px': list(frame.shape[1::-1]),
        'mount': mount, 'tip': tip.tolist(), 'calibration': digest,
        'homography_px_to_xy': H.tolist(), 'z_plane_abc': [float(v) for v in z_abc],
        'dz_mm': float(dz_mm), 'seed_q': c0.tolist(),
    }
    cal_path.write_text(json.dumps(cal_data, indent=1) + '\n')
    print('Saved camera homography:', cal_path)

    # Also build & save the drawing grid for the current sheet if --color was supplied
    if getattr(args, 'color', None):
        out_profile = profile_path(args)
        # Build and check the grid before touching the old profile, so a failure leaves it in place.
        grid, recorded_size = corners_from_cam_to_grid(
            pts_3d[:, :2], z_abc, dz_mm, c0, margin_mm=float(getattr(args, 'margin', 12.0)), tip=tip,
        )
        if np.any(abs(grid) > limits - 0.5):
            raise ValueError('sheet corners leave motor calibrated range')
        if out_profile.exists():
            backup = out_profile.with_suffix(f'.{int(time.time())}.bak.json')
            out_profile.rename(backup)
            print('Backed up old profile to', backup)
        _save_taught_profile(out_profile, args, mount, tip, recorded_size, digest, grid)
