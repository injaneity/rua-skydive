"""Exhaust the model, then check whether deliberate regressions are caught."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

SPEC = Path(__file__).with_name("RuaCoordinator.tla")
# Replace one transition at a time, keeping the invariants unchanged.
MUTATIONS = (
    ("TypeOK", 'phase\' = "recovering"', 'phase\' = "invalid"'),
    ("NoStaleCellExecution", "p[2] = epoch", "p[2] <= epoch"),
    ("SingleActiveJob", r"active' = active \cup {c}", "active' = {}"),
    ("RevisionMonotonicity", "revision' = revision + 1", "revision' = revision"),
    ("SeqMonotonicity", "seq' = seq + 1", "seq' = seq"),
    ("WorkspaceSafety", "z >= Z_FLOOR", "z >= 0"),
    ("StopDominance", 'phase\' = "recovering"', 'phase\' = "idle"'),
    ("FaultContainment", "fault_latch' = fault", "fault_latch' = FALSE"),
    ("RunnerDrains", r"/\ WF_vars(Finish)", ""),
    ("PlannerDrains", r"/\ WF_vars(DropOne)", ""),
    ("RecoveryEnds", r"/\ WF_vars(Recovered)", ""),
    ("Deadlock", r"\/ Quiescent", ""),
)


def run(binary: str, spec: Path, expected: int) -> dict:
    result = subprocess.run([binary, "-json", str(spec)], capture_output=True, text=True)
    if result.returncode != expected:
        raise RuntimeError(
            f"expected {expected}, got {result.returncode}: {result.stdout[:800]} {result.stderr}"
        )
    return json.loads(result.stdout)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--everystate", default="everystate")
    args = parser.parse_args()
    baseline = run(args.everystate, SPEC, 0)
    if baseline["status"] != "ok" or baseline["queue"] != 0:
        raise RuntimeError(f"incomplete search: {baseline}")
    print(json.dumps(baseline), flush=True)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / SPEC.name
        shutil.copyfile(SPEC.with_suffix(".cfg"), path.with_suffix(".cfg"))
        source = SPEC.read_text()
        for name, original, replacement in MUTATIONS:
            if original not in source:
                raise RuntimeError(f"missing mutation site for {name}")
            path.write_text(source.replace(original, replacement, 1))
            expected = 11 if name == "Deadlock" else (13 if "WF_vars" in original else 12)
            result = run(args.everystate, path, expected)
            if expected == 12 and result.get("name") != name:
                raise RuntimeError(f"wrong invariant for {name}: {result}")
            print(f"{name} regression detected ({result['status']})", flush=True)


if __name__ == "__main__":
    main()
