"""Optional neural models for picture conversion: where they come from and how to fetch them.

The small YuNet face detector ships in the package. The two larger models are downloaded once with
`python -m portrait fetch-models`; every style still works without them, with its classic method.
All run on the CPU through OpenCV's DNN module, so no extra Python packages are needed.
"""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

DIR = Path(__file__).with_name('models')


@dataclass(frozen=True)
class Model:
    file: str
    url: str
    sha256: str
    size: int
    about: str


MODELS = {
    'lineart': Model(
        'lineart_informative_drawings.onnx',
        'https://huggingface.co/rocca/informative-drawings-line-art-onnx/resolve/main/model.onnx',
        '1fef40b8f7126d827e30fbebccf95ae9b0b391795df926bf9366a821bad4f498',
        17_193_338,
        'Informative Drawings line art (Chan et al., CVPR 2022; code MIT), ONNX export by rocca on Hugging Face',
    ),
    'face_parsing': Model(
        'face_parsing_bisenet_resnet18.onnx',
        'https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18.onnx',
        '0d9bd318e46987c3bdbfacae9e2c0f461cae1c6ac6ea6d43bbe541a91727e33f',
        53_205_364,
        'BiSeNet face parsing, ResNet18 (yakhyo/face-parsing, MIT; trained on CelebAMask-HQ, '
        'whose data terms are non-commercial research use)',
    ),
}


def path(name: str) -> Path:
    return DIR / MODELS[name].file


def available(name: str) -> bool:
    p = path(name)
    return p.is_file() and p.stat().st_size == MODELS[name].size


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def static_path(name: str) -> Path:
    """Where the import-friendly copy of a model lives (see fold_constant_pads)."""
    return path(name).with_name(path(name).stem + '_static.onnx')


def fold_constant_pads(src: Path, dst: Path) -> bool:
    """Write a copy of an ONNX model whose Pad sizes are plain constants; False without `onnx`.

    PyTorch exports reflection padding as a ConstantOfShape/Concat/Reshape/Slice chain that only
    depends on constants. OpenCV 5 folds it while importing; OpenCV 4 (the LeRobot environment has
    4.13) stops at the first Reshape. Evaluating the chain once gives the same network for both.
    """
    try:
        import numpy as np
        import onnx
        from onnx import helper, numpy_helper
        from onnx.reference import ReferenceEvaluator
    except ImportError:
        return False
    model = onnx.load(str(src))
    graph = model.graph
    pads = [n.input[1] for n in graph.node if n.op_type == 'Pad' and len(n.input) > 1]
    if not pads:
        return False
    probe = onnx.ModelProto()
    probe.CopyFrom(model)
    for name in pads:
        probe.graph.output.append(helper.make_tensor_value_info(name, onnx.TensorProto.INT64, None))
    feed = {graph.input[0].name: np.zeros((1, 3, 64, 64), np.float32)}
    for name, value in zip(pads, ReferenceEvaluator(probe).run(pads, feed)):
        graph.initializer.append(numpy_helper.from_array(np.asarray(value, np.int64), name))
    produced = {o: n for n in graph.node for o in n.output}
    init = {i.name for i in graph.initializer}
    needed, stack = set(), [o.name for o in graph.output]
    while stack:
        t = stack.pop()
        if t in init or t not in produced or produced[t].name in needed:
            continue
        needed.add(produced[t].name)
        stack.extend(produced[t].input)
    keep = [n for n in graph.node if n.name in needed]
    del graph.node[:]
    graph.node.extend(keep)
    onnx.checker.check_model(model)
    onnx.save(model, str(dst))
    return True


def fetch(names=None, *, log=print) -> None:
    """Download missing models, refusing any file whose SHA-256 differs from the pinned value."""
    DIR.mkdir(parents=True, exist_ok=True)
    for name in names or MODELS:
        m = MODELS[name]
        dest = path(name)
        if available(name) and _sha256(dest) == m.sha256:
            log(f'{name}: present ({dest})')
            continue
        log(f'{name}: downloading {m.size / 1e6:.1f} MB from {m.url}')
        part = dest.with_suffix('.part')
        try:
            with urllib.request.urlopen(m.url, timeout=120) as r, part.open('wb') as f:
                while block := r.read(1 << 20):
                    f.write(block)
            digest = _sha256(part)
            if digest != m.sha256:
                raise RuntimeError(f'{name}: checksum {digest} does not match {m.sha256}; file discarded')
            part.replace(dest)
        finally:
            part.unlink(missing_ok=True)
        log(f'{name}: saved {dest}')
    if 'lineart' in (names or MODELS) and available('lineart') and not static_path('lineart').is_file():
        if fold_constant_pads(path('lineart'), static_path('lineart')):
            log(f'lineart: wrote {static_path("lineart")} (loads in OpenCV 4 as well as 5)')
        else:
            log('lineart: OpenCV 4 cannot load this model as downloaded; `pip install onnx` and run fetch-models again '
                '(OpenCV 5 works without it)')


_NETS: dict = {}


def net(name: str):
    """Cached OpenCV DNN network, or None when the model is missing or this OpenCV cannot load it.

    None makes the caller use its classic method, so a model problem never stops a conversion.
    """
    if name not in _NETS:
        _NETS[name] = None
        if available(name):
            from .convert import _cv2
            cv2 = _cv2()
            for candidate in (static_path(name), path(name)):
                if not candidate.is_file():
                    continue
                try:
                    _NETS[name] = cv2.dnn.readNetFromONNX(str(candidate))
                    break
                except cv2.error:
                    continue
            if _NETS[name] is None:
                warn(f'{name} model does not load in OpenCV {cv2.__version__}; using the classic method. '
                     'Run `python -m portrait fetch-models` with `onnx` installed to fix.')
    return _NETS[name]


def warn(message: str) -> None:
    import sys
    print(f'warning: {message}', file=sys.stderr)


def forward(name: str, blob):
    """Run a model; None (with a warning) when it is missing or fails, so callers fall back."""
    model = net(name)
    if model is None:
        return None
    from .convert import _cv2
    cv2 = _cv2()
    try:
        model.setInput(blob)
        return model.forward()
    except cv2.error as exc:
        warn(f'{name} model failed ({str(exc).strip().splitlines()[-1][:120]}); using the classic method')
        _NETS[name] = None
        return None
