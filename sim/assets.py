"""Retrieve and verify the pinned Hebbian model without bundling its optional meshes."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
import tomllib
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / ".sim-assets"
MODEL = ROOT / "robot-soft-gripper-camera.xml"
PIN = tomllib.loads((HERE / "assets.toml").read_text())
BASE = f"https://raw.githubusercontent.com/{PIN['repository']}/{PIN['revision']}/{PIN['asset_directory']}"


def verify(name: str, download: bool) -> None:
    path = ROOT / name
    if path.is_file() and sha256(path.read_bytes()).hexdigest() == PIN["files"][name]:
        return
    if not download:
        raise RuntimeError(f"Missing or altered model file {name}. Run python -m sim.assets")
    with urlopen(f"{BASE}/{name}", timeout=45) as response:
        data = response.read(10_000_000)
    if sha256(data).hexdigest() != PIN["files"][name]:
        raise RuntimeError(f"Checksum mismatch for {name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(data)
    Path(temp.name).replace(path)


def prepare(download: bool = False) -> None:
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(lambda name: verify(name, download), PIN["files"]))


if __name__ == "__main__":
    prepare(download=True)
    print(f"Verified {len(PIN['files'])} files for the SO-101 wrist-camera model.")
