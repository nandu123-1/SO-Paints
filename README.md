# Claude paints Jensen

Give Claude Code an SO-101 follower, four markers, and a sheet of paper. The arm draws Jensen Huang in black, hatches the green heart, shades his hair in grey, and signs the sheet in orange. This repository contains the 271 original stroke paths, a headless MuJoCo simulation, and a controller you can teach to your own desk.

![The SO-101 draws Jensen and a green heart. Fable calls grey hair shading “extra dark scribble.” The operator replies “no go shade gray!” The arm shades the hair and signs in orange.](assets/drawing.gif)

| The original physical drawing | The same strokes in simulation |
| --- | --- |
| ![Photograph of the signed four-marker drawing](assets/physical-result.png) | ![Ink left by simulated nib contact](assets/simulation.png) |

[Try it in simulation](#draw-it-in-simulation) with just a computer, or use the shopping list below to draw it on paper.

## Get the code

Install Git and Python 3.12, then open a terminal and run the two commands below. To follow the guided setup, install [Claude Code](https://code.claude.com/docs/en/quickstart) and start it with `claude` in the project folder.

```sh
git clone https://github.com/vlongle/claude-paints-jensen.git
cd claude-paints-jensen
```

## What to buy

| Item | What you need it for | Where to buy |
| --- | --- | --- |
| Seeed Studio SO-ARM101 Pro assembled kit | The **follower** holds the marker. One powered, calibrated follower with a USB cable and base clamp is enough. | [Micro Center](https://www.microcenter.com/product/713942/so-arm101-pro-assembled-kit-lerobot-compatible-6dof-robotic-arm) |
| Crayola broad-line markers, 12-count | Use **black, green, grey (Dolphin Gray), and orange**, one at a time. | [Amazon](https://www.amazon.com/dp/B003HGGPLW) |
| White US Letter printer paper, 8½ × 11 inches | Use one sheet for the printed guide, one for the portrait, and a few for test marks. | [Amazon](https://www.amazon.com/dp/B01FV0F8H8) |
| ScotchBlue painter’s tape | Tape the sheet to a flat board and secure the marker to the fixed gripper jaw. | [Amazon](https://www.amazon.com/dp/B00004Z4DU) |
| Logitech C920 USB webcam | Optional. It gives you a fixed overhead view for checking marks between passes. | [Amazon](https://www.amazon.com/dp/B006JH8T3S) |
| NEEWER desk-clamp camera arm | Optional with the webcam. Choose a mount with a desk clamp and a ¼-inch screw for the C920. | [Amazon](https://www.amazon.com/dp/B0B4B314CG) |

![SO-101 drawing desk with the follower facing the taped sheet and the webcam on a separate desk clamp](assets/drawing-desk.jpg)

## Draw it on paper

1. Clamp the follower to a sturdy desk. Secure a flat board within reach. If you use the webcam, frame the whole page as shown above.
2. Print the [US Letter registration guide](assets/registration-letter.pdf) in **landscape at 100% (Actual Size)**. With a ruler, check that the outer crosses are **136 mm apart horizontally and 108 mm vertically**. Have an **8 mm spacer** ready for teaching the lifted marker position.
3. Open Claude Code in this checkout and paste the prompt below. The [hardware guide](docs/hardware.md) covers calibration, fitting the black marker, and checking a stroke on scrap before switching to the final sheet.

   > Help me draw this portrait on my SO-101 follower. Read AGENTS.md and docs/hardware.md. Start with the simulation, then walk me through desk setup and the first black test mark.

## Draw it in simulation

Use Python 3.12 and a terminal in this checkout. The first install needs internet access. The simulation then runs locally on a CPU, including on a machine without a display.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m portrait sim
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell. Open **out/sim/replay.gif** to watch the arm, or **out/sim/portrait.png** for the final sheet. The run also writes the MuJoCo scene, the joint trajectory, contact samples and a JSON report.

![Simulation replay with the accumulating drawing and a side view of the moving arm](assets/replay.gif)

## Run it with Claude Code

Start `claude` in this checkout and paste:

> Reproduce the four-marker portrait. Read AGENTS.md. Run the simulation, inspect the drawing, and tell me how many strokes each marker makes. I’ll tell you when I’m ready to set up my follower.

You can also run each command directly from a terminal.

## What is being reproduced?

| Stage | Original stroke paths | Subject |
| --- | ---: | --- |
| Black | 153 | Jacket, hair, glasses and face |
| Green | 45 | Heart |
| Grey (`gray` in commands) | 28 | Hair shading |
| Orange | 45 | Handwritten “FABLE 5.2 / MARTINGALE” |

The photographed run used 18 drawing passes and about 44 minutes of arm movement. Some strokes were retraced when a marker barely touched. The default simulation draws each path once. The portable controller fits the artwork inside a 136 × 108 mm teaching rectangle and preserves its proportions. The signed picture on another arm will vary with nib width, compliance and registration. [Original pass counts and timings](assets/original-passes.csv)

Both modes use the same page coordinates, pen lifts, five-joint kinematics and path planner. MuJoCo positions the joints and checks nib–paper contact at each planned pose. It models ideal joint tracking and a rigid nib. Ink flow, servo lag, flex and grasping a new marker are physical variables you check at the desk. The original robot produced the photograph. The portable hardware adapter in this release has been exercised with a simulated motor bus and still needs a fresh physical run on a reader’s setup.

The exact input is [strokes.json](portrait/strokes.json). The original canvas extends beyond both zero and one. The loader fits its complete bounding box in physical units so the heart and the signature both fit on the page. The [run notes](docs/run-notes.md) explain the marker and pressure decisions behind the film.

```sh
python -m unittest discover -s tests -v
```

## Custom Pen Holder, Photo-to-Sketch & USB Camera

**High** is the default conversion quality in the CLI and desktop panel. It keeps finer features and uses longer stroke budgets where the image has detail worth drawing. Select **Standard** or pass `--quality standard` for the original rendering. See the [style guide](docs/hardware.md#conversion-quality) for the stroke and marker choices.

Built on top of the original SO-101 follower workflow:

- **3D-Printed Quick-Swap Pen Holder (`cad/`)**: Print [`cad/SO101_PenHolder_PrintPlate.3mf`](cad/SO101_PenHolder_PrintPlate.3mf) (`SO101_PenHolder_Body` + `SO101_Thumbscrew_M8`) and swap it onto the `wrist_roll` horn using the same 4 screws (leaving the unbolted gripper servo plugged into the bus cable for `SO101Follower` connection).
- **Dual-Mount Kinematics (`--mount gripper | pen-holder`)**:
  ```sh
  # Simulate with the custom pen holder (pen sticking 70 mm past bottom rim, 90°-indexed on horn)
  .venv/bin/python -m portrait sim --mount pen-holder --pen-extension 70 --out out/sim_pen

  # Teach & run real hardware under separate profile IDs for each mount
  .venv/bin/python -m portrait teach --id so101_pen --port /dev/ttyACM0 --color black --mount pen-holder --pen-extension 70
  .venv/bin/python -m portrait run   --id so101_pen --port /dev/ttyACM0 --color black --mode draw --strokes out/my_sketch.json --execute
  ```
- **Photo-to-Sketch Stroke Converter (`portrait convert`)**:
  ```sh
  .venv/bin/python -m portrait convert photo.jpg --style sketch --out out/my_sketch.json --preview out/my_sketch.png
  .venv/bin/python -m portrait sim --mount pen-holder --strokes out/my_sketch.json --nib-width 2 --out out/sim_my_sketch
  ```
- **Pixel Art Style (`--style pixel`)**:
  **Portrait** crops around a detected face. **Whole** keeps the composition and uses ink coverage to retain thin outlines and colour accents. Both use the four supported markers and blank paper. Grid size is adjustable from 8 to 72 cells on the long edge. High defaults to 40 for portrait and 64 for whole, with a 45-minute motor-time target. Motor time excludes marker swaps and registration.
  ```sh
  .venv/bin/python -m portrait convert assets/simulation.png --style pixel --pixel-mode whole \
    --pixel-grid 72 --pixel-minutes 38 --out out/roscon-demo/strokes.json --preview out/roscon-demo/preview.png
  .venv/bin/python -m portrait job create --id roscon-demo --name jensen-pixel --strokes out/roscon-demo/strokes.json
  .venv/bin/python -m portrait sim --id roscon-demo --job jensen-pixel --nib-width 10 --out out/roscon-demo/sim
  ```
  [ROSCon pixel-art preview](assets/roscon-pixel.png)
- **USB Camera & Auto Paper Detection (`portrait cam`, `calibrate-cam`, `teach --from-cam`)**: named camera roles (`--cam phone|wrist`) come from a LeRobot robot JSON, by default `~/.cache/huggingface/lerobot/robots/aso104.json`; point `PORTRAIT_CAM_PROFILE` at your own file or pass `--index N`. `calibrate-cam` rejects corner touches that do not form a flat rectangle. Add `--touch-z` to `teach --from-cam` whenever the board, sheet stack or pen changed.
  ```sh
  .venv/bin/python -m portrait cam --list
  .venv/bin/python -m portrait cam --cam phone --detect-paper --snapshot out/desk.png

  # Custom gripped pen tip pivot calibration + fast 5-pose or overhead-camera sheet calibration
  .venv/bin/python -m portrait calibrate-tip --id aso104 --port /dev/ttyACM0
  .venv/bin/python -m portrait calibrate-cam --id aso104 --port /dev/ttyACM0 --color black --mount gripper --tip 57.53 12.88 -130.26
  .venv/bin/python -m portrait teach         --id aso104 --port /dev/ttyACM0 --color black --mount gripper --tip 57.53 12.88 -130.26 --from-cam
  .venv/bin/python -m portrait teach         --id aso104 --port /dev/ttyACM0 --color black --mount gripper --tip 57.53 12.88 -130.26 --auto-size --quick
  ```

## Save a drawing job

In the desktop panel, upload or select artwork, set its size and position, then click **Save job**. **Open job** restores the planned drawing and per-colour progress. The job owns a copy of the strokes and the chosen page layout. Use a separate job for each physical sheet.

For a live demo, create the job with your calibrated follower ID and leave the sheet fixed across marker changes. Teach each marker against the same registration crosses. Use **Simulate**, then rehearse in air and check a swatch before the first drawing batch. [Drawing job commands and marker changes](docs/hardware.md#saved-drawing-jobs)
