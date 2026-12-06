# SO-101 pen mounts

| Mount | Print plate | Editable design | CLI option |
| --- | --- | --- | --- |
| Gripper adapter | [Adapter and M8 thumbscrew](SO101_GripperPenAdapter_PrintPlate.3mf) | [FreeCAD project](SO101_GripperPenAdapter.FCStd) | `--mount gripper-adapter --pen-extension MM` |
| Wrist-mounted holder | [Holder and M8 thumbscrew](SO101_PenHolder_PrintPlate.3mf) | [FreeCAD project](SO101_PenHolder.FCStd) | `--mount pen-holder --pen-extension MM` |

The gripper adapter slides over the fixed jaw and uses the moving jaw to lock into place. The wrist-mounted holder attaches to the four-screw wrist-roll horn. Keep the gripper servo connected to the motor bus when using the wrist-mounted holder. Measure pen extension from the sleeve opening to the tip.

The STEP and STL exports are in this directory. The Python build scripts generate the editable models and print geometry. The gripper adapter script uses upstream SO-101 jaw meshes to shape and check its pockets. [Mounting and calibration](../docs/hardware.md#optional-gripper-pen-adapter)
