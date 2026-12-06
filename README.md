# SO-Paints

**Turn a photo into a real pen drawing with a LeRobot SO-101 follower.**

Choose a style, preview the strokes on a virtual sheet, and rehearse the motion in MuJoCo. On a calibrated follower, SO-Paints uses LeRobot's SO-101 driver to follow the same path with a pencil or marker.

| Pixel-art preview | Bundled drawing in MuJoCo |
| --- | --- |
| ![Four-colour pixel-art portrait preview](assets/roscon-pixel.png) | ![Simulated four-colour portrait drawn by an SO-101](assets/original/simulation.png) |

## Try it without a robot

Start in the project directory with Python 3.12. The desktop app uses Tk. On Ubuntu or Debian, install the Tk package for your Python if `python3.12 -m tkinter` cannot open a window.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[vision]'
so-paints gui
```

1. In **Artwork**, choose **Cartoon** for a portrait or **Pixel** for a pixel-art drawing, then select **Choose image and convert…**.
2. Inspect the drawing in the preview. Use **Size %**, **X mm**, and **Y mm** to place it on the sheet. **Play strokes** animates the ink colour selected in **Drawing**.
3. Choose **Simulate in MuJoCo** to render the finished sheet and a replay in `out/gui_sim/`. The bundled example is ready to simulate as soon as the app opens.

The CLI can do the same work on a machine without a display.

```sh
so-paints convert photo.jpg --style cartoon --out out/portrait/strokes.json --preview out/portrait/preview.png
so-paints sim --strokes out/portrait/strokes.json --out out/portrait/sim
```

`python -m portrait` also works for every command. Start the app and CLI from the same project directory so they share `out/` and `local/`.

## Draw with a real SO-101

You need a powered SO-101 follower, a fixed base and drawing surface, and a pencil or fine marker. The printable gripper adapter fits the stock jaws. A second design replaces the gripper mechanically. [Pen mounts and print files](cad/README.md)

```sh
python -m pip install -e '.[vision,hardware]'
lerobot-find-port
lerobot-calibrate --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=my-follower
```

Use your follower's port in place of `/dev/ttyACM0`. Follow the official motor setup before calibrating a new arm. [LeRobot SO-101 setup](https://huggingface.co/docs/lerobot/en/so101)

1. In **Arm setup**, enter the same robot ID and port. Choose the mount, measure the pen extension if applicable, and run **Check motor bus**.
2. Teach the writing surface with **Teach paper (4 corners)** or **Teach colour**. Follow the prompts in **Activity** with **Answer prompt**.
3. In **Drawing**, leave **Enable physical motion** off for the offline route check. Start with one stroke in **Air** mode. Once the offline check succeeds, confirm one powered air stroke and make a swatch on scrap at the same height before drawing a batch.

The [hardware guide](docs/hardware.md) covers mounting, calibration, swatches, saved jobs, and recovering from a stopped stroke. A saved job keeps its artwork, paper layout, and per-colour progress together.

## Choose a drawing style

| Artwork | Start with |
| --- | --- |
| A portrait | `cartoon` for a single-colour outline, or `sketch` for shading |
| A pet or detailed illustration | `pro` for smooth curves, or `fine` for lighter details |
| A pixel portrait or full composition | `pixel` with Portrait or Whole framing |
| Existing ink or line art | `trace` to extract drawable lines |

Local styles run without an API key. Optional modes include Gemini, Claude, remote illustration services, and VectorPD. The service modes upload the source image to the selected provider. [Style and model options](docs/hardware.md#conversion-quality)

## How it works

SO-Paints converts images into ordered, colour-labelled paths. The planner fits those paths to the taught page and generates five-joint motion, including pen lifts between strokes. MuJoCo checks simulated nib contact. On a physical arm, the controller uses the pinned [LeRobot SO-101 follower and Feetech bus code](https://github.com/huggingface/lerobot/tree/fe1c54594f6ba275fccf210b9f7b11f0e2324b89) for motor calibration, feedback, and commands. The drawing motion is planned from strokes and the paper profile.

| Directory | Contents |
| --- | --- |
| [`portrait/`](portrait/) | Desktop app, image conversion, motion planner, MuJoCo, LeRobot integration |
| [`cad/`](cad/) | FreeCAD sources, print plates, and mount exports |
| [`docs/`](docs/) | Operator instructions, registration sheets, and credits |
| [`assets/`](assets/) | Demo artwork and simulator media |
| [`scripts/`](scripts/) | Isaac Sim replay and optional remote illustration server |
| [`tests/`](tests/) | Conversion, planning, and simulated motor tests |

```sh
python -m pip install -e '.[vision,claude]'
python -m unittest discover -s tests -v
```

## Credits and licensing

SO-Paints builds on `vlongle/claude-paints-jensen` and uses Hugging Face LeRobot and The Robot Studio's SO-101 model. See [credits and licensing](docs/credits.md) for the status of the inherited code, artwork, and model files.
