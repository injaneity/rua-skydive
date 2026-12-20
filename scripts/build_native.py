"""Build the optional C99 kinematics extension in-place for the active Python."""

from __future__ import annotations

import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    src = root / "rua_skydive" / "_fast_kinematics.c"
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    out = root / "rua_skydive" / f"_fast_kinematics{ext_suffix}"
    cc = shutil.which("clang") or shutil.which("cc") or shutil.which("gcc")
    if not cc:
        raise RuntimeError("no C compiler found")
    cmd = [
        cc,
        "-O3",
        "-ffast-math" if False else "-fno-fast-math",  # preserve strict IEEE-754 safety bounds
        "-fPIC",
        "-Wall",
        "-Wextra",
        "-Wno-unused-parameter",
        f"-I{sysconfig.get_path('include')}",
        f"-I{np.get_include()}",
    ]
    if sys.platform == "darwin":
        cmd.extend(["-bundle", "-undefined", "dynamic_lookup"])
    else:
        cmd.append("-shared")
    cmd.extend([str(src), "-lm", "-o", str(out)])
    subprocess.run(cmd, check=True)
    print(f"Built {out}")


if __name__ == "__main__":
    main()
