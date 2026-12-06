# What happened on the physical sheet

The run started with the jacket and worked up to the face. The black marker skipped when clamped rigidly. The operator and agent inspected the page and repeated selected strokes. A marker cap left on during an earlier attempt also produced a convincing motor trace and a blank page.

Green established a separate registration check. A replacement marker can shift sideways when mounted in the same jaws. The grey marker looked almost black on scrap. The operator chose to keep it, and the arm shaded the hair in two batches. The first five grey lines landed roughly 4 mm off target. Orange needed a second pass to make the signature legible. You can see the doubled edges on the physical result.

[Physical drawing](../assets/original/physical-result.png) · [Original demo](../assets/original/drawing.gif) · [Pass counts and timings](../assets/original/original-passes.csv)

The portable workflow exposes these decisions. Select a batch, inspect it, then explicitly choose the next index. Keep your own before/after photos. Adjust how the marker sits and teach again if coverage is uneven. The original pressure values were specific to that nib and desk.

The coordinate chain uses the joint origins and axes of the SO-101 new-calibration model at revision `a758567c3978dfeefe282ede0500085a48fe8f78`. The physical and simulated planners use the same five revolute joints and tip offset. Local touch and hover samples anchor the geometry on the real sheet. The serial adapter uses the same LeRobot revision as the original session. [Upstream SO-101 model](https://github.com/TheRobotStudio/SO-ARM100/blob/a758567c3978dfeefe282ede0500085a48fe8f78/Simulation/SO101/so101_new_calib.urdf) · [Pinned LeRobot source](https://github.com/huggingface/lerobot/tree/fe1c54594f6ba275fccf210b9f7b11f0e2324b89) · [MuJoCo Python bindings](https://mujoco.readthedocs.io/en/stable/python.html)
