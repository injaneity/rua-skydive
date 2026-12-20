"""Run Hebbian's unmodified MuJoCo fixture with Apple's software CGL renderer.

Use from the RUA checkout on a headless Mac. Changes only this Python process.
"""

import ctypes
import runpy
import sys
from pathlib import Path

from mujoco.cgl import cgl

choose_format = cgl.CGLChoosePixelFormat


def software_format(_attributes, pixel_format, count):
    # kCGLPFARendererID, kCGLRendererGenericFloatID, RGBA8, depth24, stencil8.
    attributes = (70, 0x00020400, 8, 24, 11, 8, 12, 24, 13, 8, 0)
    return choose_format((ctypes.c_int * len(attributes))(*attributes), pixel_format, count)


if __name__ == "__main__":
    fixture = Path("examples/mujoco_sim/run.py").resolve(strict=True)
    sys.path.insert(0, str(fixture.parent))
    cgl.CGLChoosePixelFormat = software_format
    runpy.run_path(str(fixture), run_name="__main__")
