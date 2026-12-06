# From a calibrated follower to the first stroke

## Install and identify the arm

Use a Python 3.12 environment. Start from a supported resting pose. Check the motor IDs and calibration using the official follower setup. Keep using the same robot ID on this machine. The simulation and template commands do not open a serial port. [SO-101 setup and calibration](https://huggingface.co/docs/lerobot/en/so101)

```sh
python -m pip install -e '.[hardware]'
lerobot-find-port
# Set these for your own arm. The port below is an example on Linux.
export PORT=/dev/ttyACM0
export ARM=portrait_follower
lerobot-calibrate --robot.type=so101_follower --robot.port="$PORT" --robot.id="$ARM"
```

## Control panel

Open the Tk desktop panel with `so-paints gui` or `python -m portrait gui`. Start it from this checkout so the app and CLI use the same `local/<id>` folder. Use **Arm setup** to select a follower, teach its paper profile, or check the motor bus. **Answer prompt** confirms the current instruction in **Activity**. **Stop** interrupts a running command. During a powered draw, the controller attempts to hold its measured pose on interruption.

In **Artwork**, **Choose image and convert…** uses the selected style, line limit and paper size. Each conversion writes a new `out/<name>/strokes.json` and `preview.png` so its progress stays tied to that artwork. New artwork opens in Air mode with physical motion disabled. **Simulate in MuJoCo** writes an image and replay without opening the USB port. Install the vision extra for local image conversion with `pip install -e '.[vision]'`.

Use **Drawing** to set the colour, mode and batch range or select a saved job. Select **Show batch overlay** to see finished strokes in grey and the selected batch in red. **Progress** shows completion by colour. **Enable physical motion** enables the confirmation for a powered batch.

Choose **pixel** to enable the pixel options. In High quality, **Portrait** crops around the subject and defaults to 40 cells. **Whole** keeps the composition and defaults to 64 cells. Use a finer nib for small cells. **Minutes** sets the approximate motor-time target. The default is 45 minutes in High and 35 in Standard. Transparent areas of the image become blank paper.

### Conversion quality

`convert --quality high` is the default. Use the preview at your intended paper size to judge spacing before drawing. The estimate reports motor time and varies by image.

For a person photo, upload JPEG, PNG, or WebP and choose **Pro** for a faithful line drawing, **Jensen** for a stylized portrait with the green heart, or **Pixel → Portrait** for pixel art. High quality applies phone orientation, searches for off-centre faces, and lifts shadows in strongly underexposed portraits. If face detection is inconclusive, Cartoon and Jensen use source contours. Crop a group photo first if you want a specific person.

| Style | High-quality rendering |
| --- | --- |
| Sketch | Finer pencil lines and light gray tonal strokes, with tighter hair detail in the local fallback |
| Fine | Local contrast around facial features, finer line tracing, and more hair and fabric detail |
| Marker | Single centrelines for broad strokes and a denser gray pass in jacket midtones |
| Pro | Fainter contour detail, more precise curves, and closer hatching in dark regions |
| Cartoon | Closer single-colour hatching in deep shadows and clothing |
| Jensen | Denser green heart and gray hair hatching, with finer jacket contours |
| EHSV | Finer facial edges from brightness and hue, with deeper black shading |
| Trace | Higher-resolution centreline tracing and distinct black, green, gray, and orange ink |
| Gemini and Remote | A detailed illustration prompt for the four-ink palette, followed by the high-quality Trace pipeline |
| Pixel | Higher grid defaults and a longer time target for retaining dense detail |

In Trace, Gemini, and Remote, `--max-gray` limits each accent colour. `--quality standard` restores the black-and-green trace. VectorPD uses its own conversion settings.

**Models.** Run `python -m portrait fetch-models` once (about 70 MB). It downloads two models into `portrait/models/` and checks their SHA-256: Informative Drawings line art (17 MB) and BiSeNet face parsing (53 MB). With them, sketch and pro draw the model's artist-style lines instead of traced photo edges, and cartoon uses the person's own hair, face, brows, eyes, glasses, nose and lips. Everything still works without them, using the older methods. The face-parsing weights come from the CelebAMask-HQ dataset, whose terms allow non-commercial research use only. `portrait/models/README.md` lists the sources and licences.

**Colour space.** Picture analysis uses HSV: brightness is V, and hue is stored as a point on a circle, so reds on either side of the hue wrap stay together. The skin model, the subject cut-out, brows, pupils and hatching all use it. The neural models still get RGB, which they were trained on. Set `PORTRAIT_COLOUR=lab` to go back to LAB.

For a photo of a person, use the **cartoon** style (`convert --style cartoon`), which is the panel's default. It finds the face with the bundled YuNet detector and redraws the person like the original Jensen cartoon. The cartoon has a bold head outline, hair outline and strands, rectangle glasses when the person wears them, eyes with pupils, brows, nose, mouth, ears, neck, and collar lines. Dark clothes are hatched. A full-length photo is cropped to head and shoulders. Every stroke is black, so one pencil draws the whole picture. Typical pictures need 80–140 strokes, about 5–7 minutes. Use a clear, front or three-quarter view of one face. Without a detectable face, the result prints `face: estimated` and the features are guessed from the silhouette.

The **vectorpd** style (`convert --style vectorpd`) follows VectorPD (Liang et al., arXiv 2410.04182). It fits black cubic Bézier strokes to the photo in two rounds of optimization against the CLIP RN101 model. Round 1 starts face strokes at feature points from face parsing. Round 2 adds contour strokes and uses the paper's 16-block shadow loss. It needs torch and `open_clip_torch` in the converter's environment. The CLIP weights (about 290 MB) download on first use. On the laptop GPU it takes about 2 minutes per picture. A CPU takes much longer. The converter defaults to 160 strokes and uses a minimum of 150 with `--max-black`. Round 1 uses about 35% of the strokes. The implementation uses a PyTorch renderer and a small stroke-length penalty that keeps curves from looping.

**Gemini, Remote, and Trace.** Gemini and Remote send the source photo to their configured providers. They save the returned illustration next to the strokes as `<out>_gemini.png` or `<out>_remote.png`. The key for Gemini comes from `GEMINI_API_KEY` or `local/gemini_api_key`. Trace runs locally and can use an illustration you already have. Teach each colour shown in the conversion result before drawing its strokes.

**Claude quality.** Install the SDK with `pip install -e '.[vision,claude]'`. Choose Claude in the Quality menu or use `convert --quality claude`. The Claude API receives the photo and returns strokes as structured JSON. Configure `ANTHROPIC_API_KEY` or a key in `local/anthropic_api_key`. Set `CLAUDE_ART_MODEL` to choose the model. The style selector is disabled for this mode.

For other presentation drawings, use the **pro** style (`convert --style pro`). It draws smooth single-line contours with joined endpoints, keeps strokes at about 4 mm or longer, and orders them to keep pen-up travel short. High quality uses closer hatching in dark regions. Convert with `--paper-size` set to the taught sheet so the detail matches the real drawing size.

**Size and position.** `--scale 0.1..1.0` sets the drawing's size as a fraction of the largest fit, and `--offset DX DY` shifts it in mm from the sheet centre (+x toward C3, +y toward R3). Both apply to `run` and `sim`, and the panel has **Size %**, **X** and **Y** controls with a live preview. A drawing that would leave the taught sheet is refused. Every batch logs its layout, and `--resume` refuses a different scale or offset, so a drawing cannot shift halfway through.

## Optional: gripper pen adapter

Instead of taping the marker to the fixed jaw, print the adapter in `cad/`. It slides over the fixed jaw finger, and the moving jaw closes into a matching pocket, so the gripper holds it in the same pose every time. A side sleeve holds pencils (about 7.5 mm) up to broad markers (about 12 mm) parallel to the fingers. An M8 thumbscrew presses the pen into a V-groove.

1. Print `cad/SO101_GripperPenAdapter_PrintPlate.3mf` (adapter and thumbscrew) in PETG or PLA with 4 walls. Print it as placed: the closed sock floor goes on the bed, and no supports are needed.
2. Open the jaws. Slide the adapter up the fixed finger until its tip rests on the sock floor. Close and squeeze with `python -m portrait grip --port "$PORT" --id "$ARM"`.
3. Push the pen through the sleeve so it sticks out E mm, about 15–30 mm, then tighten the thumbscrew. Measure E from the bottom face of the sleeve.
4. Teach with `--mount gripper-adapter --pen-extension E`. If you have the pen in hand, use the measured value from `calibrate-tip` instead: pass `--tip X Y Z`. The nominal tip is `0 34 -107.1-E` mm in the wrist-roll frame. Hold the wrist so the pen stands upright while teaching.

Try it in simulation first with `python -m portrait sim --mount gripper-adapter --pen-extension 25`. To change the clamp angle, the clearances or the sleeve size, edit the constants at the top of `cad/build_so101_gripper_pen_adapter.py`. Then rebuild with `freecadcmd -c "import runpy; runpy.run_path('cad/build_so101_gripper_pen_adapter.py', run_name='__main__')"`. The build cuts the jaw pockets from the upstream SO-101 meshes in `out/so_arm100`. It stops if the adapter intersects either jaw or the gripper motor anywhere from the clamped pose to fully open.

## Teach the writing surface

1. Print the [US Letter registration guide](templates/registration-letter.pdf) in landscape at **100% / actual size**. For A4, run `python -m portrait template` and print `out/registration.svg` on landscape A4 at the same scale. Check that the outside crosses are 136 mm apart horizontally and 108 mm vertically. Place the guide at the height the final paper will occupy. Use tape or registration stops so you can exchange it for clean paper without shifting the board.
2. Clamp the base. Put the entire rectangle in comfortable reach, with the top row on the far side. Keep tape, clips and other objects outside the travel area. Tape the uncapped marker to the fixed jaw so it stays mounted when torque is off. Use a small amount of nib compliance. Keep fingers outside the sweep during powered motion.
3. With the arm supported and its joints unpowered, hand-guide the nib to each of the nine crosses. The program asks for two readings per cross. Take the first with the nib just touching at writing pressure. Put an 8 mm spacer on the same spot for the second. Keep the wrist roll and marker inclination similar at every reading. A faint dot on the template confirms contact.
4. If the software rejects the grid, check the row/column order, spacer, wrist posture and print scale. Completion writes `local/<id>/black.json`. Retaping the marker or moving the board invalidates that measurement. To teach again, move the old colour profile to a backup filename.

```sh
python -m portrait teach --port "$PORT" --id "$ARM" --color black
```

## Rehearse and check ink

Start each batch above the top-left cross (R1C1) in its taught hover pose. With torque off, support the arm there and remove the spacer before enabling motion. The controller seeds motor goals from the current pose and holds at the end. Once it is holding, the operator can step away. It leaves the gripper motor alone.

```sh
# Offline route check
python -m portrait run --id "$ARM" --color black --mode air --count 1
# The same route on the arm with the tip raised
python -m portrait run --port "$PORT" --id "$ARM" --color black --mode air --count 1 --execute
# With sacrificial paper in position, make a centred horizontal dash
python -m portrait run --port "$PORT" --id "$ARM" --color black --mode swatch --execute
```

The dash should be about 11 mm long and centred on R2C2. Confirm a continuous line and a clean lift. Put the final sheet against the same registration stops. Start by checking one stroke, then draw small batches. These examples run the first six black strokes.

The offline route check also reads the saved LeRobot motor calibration when available. If the motor calibration has changed since you taught the colour, support the arm and teach the colour again using `teach --replace` or **Teach colour** in the panel. Measure the current pen extension and keep the registration sheet fixed. A route-range error identifies the joint and target that exceeded its calibrated range.

```sh
python -m portrait run --port "$PORT" --id "$ARM" --color black --mode draw --start 0 --count 1 --execute
python -m portrait run --port "$PORT" --id "$ARM" --color black --mode draw --start 1 --count 5 --execute
```

Continue black from index 6 through 152. For green, grey and orange, support the arm and release the five arm joints, change the marker, and teach that colour with the guide in the same position. Repeat the air and scrap checks. Each colour starts at index zero. Green ends at 44, grey at 27 and orange at 44. Use `--color gray` for the grey marker. Draw the orange layer again only if inspection warrants it.

```sh
python -m portrait release --port "$PORT" --id "$ARM" --supported
```

## If a stroke stops

Ctrl-C requests a hold at the measured pose. A serial failure can also prevent a hold command from arriving. Keep the physical power switch accessible. Support the arm before releasing it, particularly if the tip stopped on paper. Each executed batch leaves a JSONL log under `local/<id>/logs/` with the labels, point indices, commanded and observed angles, and a completion record on success. The local stroke index in a log is relative to that batch’s start. Inspect the page before choosing the next `--start`. Clearing a partial mark may require fresh paper.

A `Present_Position` parsing error indicates a failed motor response. Before motion, the controller can retry with individual reads. During motion it stops when feedback is lost. If a motor is missing from the scan, support the arm, turn off motor power, and check the cabling before retrying. Motor ID 3 is `elbow_flex`. **Release arm** can turn off and verify torque on reachable arm motors after you confirm the arm is supported. Any joint without a confirmed release is listed by name. Keep the arm supported and switch off motor power if release is incomplete.

**Check bus** in the panel or the command below polls the model number and position of each motor five times without changing torque. Use it with the arm supported, motor power on and other arm commands closed. If ID 3 drops out, switch off motor power and reseat the three-pin leads at the elbow and their neighboring connections. Repeat the check. If several joints time out when torque comes on even after every idle read succeeds, check the follower power supply and its connection. Start with one air stroke after confirming a stable bus.

```sh
python -m portrait check-bus --port "$PORT" --id "$ARM"
```

`python -m portrait progress --id "$ARM"` reads those logs without opening the port. It lists how many strokes per colour have a finished motor path, the next unfinished `--start`, and the stroke an interrupted batch stopped in. A stroke counts as finished only once the arm moved on to the next stroke or the final return to hover. Air rehearsals never count. Progress uses the current taught profile and the latest drawing layout. Teaching a new profile starts a fresh progress record. To continue from the first unfinished stroke, replace `--start` with `--resume`, for example `python -m portrait run --port "$PORT" --id "$ARM" --color black --mode draw --resume --count 5 --execute`. The count is clipped to the strokes left in that colour. A finished motor path does not prove the marker left ink, so still check the page.

The planner checks the taught grid, joint limits and motor calibration. The physical operator verifies clearance around the arm links and mount, which the portable planner does not model. A whole-page rehearsal can be run by giving the full colour count in air mode.

## Saved drawing jobs

Create a job for one physical sheet. Set `--paper-size W H` to the taught rectangle if it differs from 136 × 108 mm. Optional `--scale` and `--offset DX DY` set the layout at creation. The simulator and controller both read the saved layout.

```sh
python -m portrait job create --id "$ARM" --name roscon --strokes out/roscon-demo/strokes.json
python -m portrait sim --id "$ARM" --job roscon --nib-width 10 --out out/roscon-demo/sim
python -m portrait job status --id "$ARM" --name roscon
python -m portrait run --id "$ARM" --job roscon --color black --mode air --count 1
python -m portrait run --id "$ARM" --job roscon --color black --mode draw --count 1
```

The last two commands plan a batch without USB. For the live run, add `--port "$PORT" --execute` after checking the swatch and starting pose. Draw mode starts at the first unfinished stroke unless you give `--start`. Each colour gets its own progress. A draw batch pins its marker profile for that job, so an existing job requires that same profile after an interruption. Keep the sheet taped down and teach each colour to the same crosses before drawing it. Start a new job when you change sheets or materially change a colour's setup.
