# Models

| File | Fetched by | Source | Licence |
|---|---|---|---|
| `face_detection_yunet_2023mar.onnx` (227 KB) | ships in the repo | [OpenCV model zoo, YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | [MIT](YuNet-LICENSE.txt) |
| `lineart_informative_drawings.onnx` (17 MB) | `python -m portrait fetch-models` | [rocca/informative-drawings-line-art-onnx](https://huggingface.co/rocca/informative-drawings-line-art-onnx), an ONNX export of [Informative Drawings](https://github.com/carolineec/informative-drawings) (Chan et al., CVPR 2022) | original code MIT; the ONNX repo names no licence |
| `face_parsing_bisenet_resnet18.onnx` (53 MB) | `python -m portrait fetch-models` | [yakhyo/face-parsing](https://github.com/yakhyo/face-parsing) release `weights` | MIT code; trained on CelebAMask-HQ (non-commercial research data terms) |

SHA-256 values are pinned in `portrait/models.py`; a download that does not match is discarded.
YuNet: `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`.
