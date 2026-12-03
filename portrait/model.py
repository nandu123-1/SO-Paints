"""SO-101 forward kinematics and fixed-wrist-inclination inverse kinematics, in mm."""
import numpy as np

JOINTS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll')
# XYZ in mm, roll/pitch/yaw in radians. Rounded fixed transforms from SO101 new-calib URDF.
ORIGINS = [
    ((38.8353, 0, 62.4), (np.pi, 0, -np.pi)),
    ((-30.3992, -18.2778, -54.2), (-np.pi/2, -np.pi/2, 0)),
    ((-112.57, -28, 0), (0, 0, np.pi/2)),
    ((-134.9, 5.2, 0), (0, 0, -np.pi/2)),
    ((0, -61.1, 18.1), (np.pi/2, 0.0486795, np.pi)),
]
LIMITS = np.array([[-110,110],[-100,100],[-96.8,96.8],[-95,95],[-157,162.7]])
# Nominal mounted tips in the wrist-roll (gripper) link frame, in mm.
MOUNTS = ('gripper', 'pen-holder', 'gripper-adapter')
TIP = np.array([-10., -107.5, -137.])
PEN_HOLDER_SLEEVE_CENTER_Z = 34.0
PEN_HOLDER_SLEEVE_HALF_H = 15.0
# cad/build_so101_gripper_pen_adapter.py: pen axis parallel to the fingers, sleeve mouth at this Z.
GRIPPER_ADAPTER_PEN_XY = (0.0, 34.0)
GRIPPER_ADAPTER_SLEEVE_BOTTOM_Z = -107.1
_FOLLOWER_GRIPPER_OFFSET_Y = -0.218214
_FOLLOWER_GRIPPER_OFFSET_Z = 0.949706


def resolve_tip(mount='gripper', pen_extension_mm=None, mount_angle=90.0, tip=None):
    """Return the 3D tool tip offset [x, y, z] in mm in the wrist_roll link frame."""
    if tip is not None:
        arr = np.asarray(tip, dtype=float)
        if arr.shape != (3,) or not np.isfinite(arr).all():
            raise ValueError('tip must be 3 finite mm offsets [x, y, z]')
        return arr
    if mount == 'gripper':
        return TIP.copy()
    if mount == 'pen-holder':
        pen_extension_mm = 70.0 if pen_extension_mm is None else pen_extension_mm
        if not np.isfinite(pen_extension_mm) or pen_extension_mm <= 0:
            raise ValueError('pen_extension_mm must be positive')
        reach = PEN_HOLDER_SLEEVE_HALF_H + float(pen_extension_mm)
        rad = np.deg2rad(float(mount_angle))
        return np.array([
            -reach * np.sin(rad),
            reach * np.cos(rad) + _FOLLOWER_GRIPPER_OFFSET_Y,
            -PEN_HOLDER_SLEEVE_CENTER_Z + _FOLLOWER_GRIPPER_OFFSET_Z,
        ], dtype=float)
    if mount == 'gripper-adapter':
        if pen_extension_mm is None:
            # The pen-holder's 70 mm default would put the nib ~50 mm past a typical 15-30 mm adapter setup.
            raise ValueError('pass --pen-extension: mm the pen sticks out of the adapter sleeve (or --tip)')
        if not np.isfinite(pen_extension_mm) or pen_extension_mm <= 0:
            raise ValueError('pen_extension_mm must be positive')
        return np.array([*GRIPPER_ADAPTER_PEN_XY, GRIPPER_ADAPTER_SLEEVE_BOTTOM_Z - float(pen_extension_mm)])
    raise ValueError(f'unknown mount {mount!r}; expected one of {MOUNTS}')


def fixed(xyz, rpy):
    a,b,c = rpy
    ca,cb,cc = np.cos(rpy)
    sa,sb,sc = np.sin(rpy)
    matrix = np.eye(4)
    matrix[:3,:3] = [[cc*cb,cc*sb*sa-sc*ca,cc*sb*ca+sc*sa],
                     [sc*cb,sc*sb*sa+cc*ca,sc*sb*ca-cc*sa],[-sb,cb*sa,cb*ca]]
    matrix[:3,3] = xyz
    return matrix


BASE = [fixed(*origin) for origin in ORIGINS]


def forward(q, links=False, tip=None):
    """Evaluate one or more 5-joint poses. Input angles are degrees."""
    active_tip = TIP if tip is None else np.asarray(tip, dtype=float)
    q = np.atleast_2d(np.asarray(q,dtype=float))
    t = np.broadcast_to(np.eye(4), (len(q),4,4)).copy()
    pivots = []
    for i, origin in enumerate(BASE):
        t = t @ origin
        pivots.append(t[:,:3,3].copy())
        x,y = t[:,:,0].copy(),t[:,:,1].copy()
        angle = np.deg2rad(q[:,i,None])
        t[:,:,0] = x*np.cos(angle) + y*np.sin(angle)
        t[:,:,1] = y*np.cos(angle) - x*np.sin(angle)
    tip_world = t[:,:3,:3] @ active_tip + t[:,:3,3]
    return np.stack([*pivots,tip_world],axis=1) if links else tip_world


def inverse(target, seed, tip=None):
    """Solve XYZ with the seed's roll and shoulder+elbow+wrist pitch sum held fixed."""
    q = np.asarray(seed,dtype=float).copy()
    target = np.asarray(target,dtype=float)
    if q.shape != (len(target),5) or not np.isfinite(q).all() or not np.isfinite(target).all():
        raise ValueError('invalid starting pose or target')
    inclination = q[:,1:4].sum(axis=1)
    for _ in range(45):
        xyz = forward(q, tip=tip)
        err = target-xyz
        if np.max(np.linalg.norm(err,axis=1)) < .04:
            break
        jac = []
        for joint in range(3):
            trial = q.copy()
            trial[:,joint] += .02
            if joint in (1,2):
                trial[:,3] -= .02
            jac.append((forward(trial, tip=tip)-xyz)/.02)
        jac = np.stack(jac,axis=2)
        try:
            step = np.linalg.solve(jac,err[...,None])[...,0]
        except np.linalg.LinAlgError as e:
            raise ValueError('singular arm pose; move the working rectangle') from e
        q[:,:3] += step * np.minimum(1., 8./np.maximum(np.abs(step).max(axis=1,keepdims=True),1e-12))
        q[:,3] = inclination-q[:,1]-q[:,2]
    if np.any(np.linalg.norm(forward(q, tip=tip)-target,axis=1)>.15):
        raise ValueError('unreachable marker target; move or reduce the working rectangle')
    if np.any(q < LIMITS[:,0]+.5) or np.any(q > LIMITS[:,1]-.5):
        raise ValueError('planned route leaves the SO-101 joint limits')
    return q


def fit_tip(poses):
    """Estimate 3D tool tip [x, y, z] (mm) in wrist_roll frame from pivot poses on one stationary dot."""
    q = np.atleast_2d(np.asarray(poses, dtype=float))
    if len(q) < 3 or q.shape[1] != 5 or not np.isfinite(q).all():
        raise ValueError('need at least 3 finite 5-joint pivot poses on the same stationary cross')
    p = forward(q, tip=np.zeros(3))
    cols = [forward(q, tip=axis) - p for axis in np.eye(3)]
    R = np.stack(cols, axis=2)  # (N, 3, 3)
    R_mean = R.mean(axis=0)
    p_mean = p.mean(axis=0)
    A = (R - R_mean).reshape(-1, 3)
    b = (p_mean - p).reshape(-1)
    if np.linalg.matrix_rank(A) < 3:
        raise ValueError('pivot poses need at least two different wrist tilt/roll directions around the dot')
    tip_est, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    dots = np.einsum('nij,j->ni', R, tip_est) + p
    residual_mm = float(np.max(np.linalg.norm(dots - dots.mean(axis=0), axis=1)))
    return tip_est, residual_mm
