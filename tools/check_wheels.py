"""Inspect the public payload and enforce the complete release matrix on CI."""
import os
import re
import sys
import tomllib
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile

from packaging.utils import parse_wheel_filename

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
NOTICES = ("LICENSE", "THIRD_PARTY_NOTICES.md")
MODULES = {p.relative_to(ROOT / "src").as_posix() for p in (ROOT / "src/statphys").rglob("*.py")}
PLATFORMS = {"manylinux_x86_64", "manylinux_aarch64", "macosx_x86_64", "macosx_arm64", "win_amd64"}
TARGETS = {(f"cp3{minor}", platform) for minor in range(10, 15) for platform in PLATFORMS}


def check_wheel(path):
    name, version, _, tags = parse_wheel_filename(path.name)
    if name != "statphys" or str(version) != PROJECT["version"]:
        raise ValueError(f"Unexpected distribution or version in {path}")
    targets = set()
    for tag in tags:
        platform = re.sub(r"^(manylinux|macosx)_\d+_\d+_", r"\1_", tag.platform)
        if tag.interpreter != tag.abi or (tag.interpreter, platform) not in TARGETS:
            raise ValueError(f"Unexpected binary tag {tag}")
        targets.add((tag.interpreter, platform))
    if len(targets) != 1:
        raise ValueError(f"Ambiguous target in {path}")
    target = targets.pop()
    info = f"statphys-{version}.dist-info/"
    suffix = ".pyd" if target[1] == "win_amd64" else ".so"
    with ZipFile(path) as wheel:
        files = [p.filename for p in wheel.infolist() if not p.is_dir()]
        native = [p for p in files if p.startswith("statphys/_native.") and p.endswith(suffix)]
        allowed = MODULES | set(native) | {info + f for f in ("METADATA", "RECORD", "WHEEL", "top_level.txt")}
        allowed.update(info + "licenses/" + filename for filename in NOTICES)
        if len(native) != 1 or set(files) != allowed or len(files) != len(allowed):
            raise ValueError(f"Unexpected wheel contents in {path}: {set(files) ^ allowed}")
        metadata = BytesParser().parsebytes(wheel.read(info + "METADATA"))
        if metadata["Name"] != name or metadata["Version"] != str(version):
            raise ValueError(f"Inconsistent metadata in {path}")
        if (metadata.get_all("License-Expression") != ["MIT"]
                or sorted(metadata.get_all("License-File", [])) != sorted(NOTICES)):
            raise ValueError(f"Incorrect license metadata in {path}")
        for filename in NOTICES:
            shipped = wheel.read(info + "licenses/" + filename).replace(b"\r\n", b"\n")
            if shipped != (ROOT / filename).read_bytes().replace(b"\r\n", b"\n"):
                raise ValueError(f"Stale or modified {filename} in {path}")
        if wheel.testzip() is not None:
            raise ValueError(f"Corrupt wheel {path}")
    return target


def check_release(directory):
    requested = os.environ.get("PUBLISH_VERSION")
    if requested and requested != PROJECT["version"]:
        raise ValueError("The requested version must match pyproject.toml")
    targets = [check_wheel(path) for path in directory.glob("*.whl")]
    if len(targets) != len(TARGETS) or set(targets) != TARGETS:
        raise ValueError(f"Duplicate or incomplete release. Missing {sorted(TARGETS - set(targets))}")
    print(f"Verified {len(targets)} wheels for statphys {PROJECT['version']}")


if __name__ == "__main__":
    check_release(Path(sys.argv[1]))
