"""Verify release references and compare one sdist with the tracked source files."""
import argparse
from email.parser import BytesParser
import os
from pathlib import Path
import subprocess
import tarfile
import tomllib

ROOT = Path(__file__).resolve().parents[1]


def verify(directory=None):
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf8"))["project"]
    version = project["version"]
    source = project["urls"]["Source"]
    requested = os.environ.get("PUBLISH_VERSION")
    if requested and requested != version:
        raise ValueError("Requested version differs from pyproject.toml")
    if project["urls"]["Documentation"] != f"{source}/tree/v{version}/docs":
        raise ValueError("Stale documentation URL")
    install = f"git+{source}.git@v{version}"
    for name, markers in {
        "README.md": [install, f"--branch v{version} ", f"docs/releases/v{version}.md"],
        f"docs/releases/v{version}.md": [install, f"{source}/blob/v{version}/CITATION.cff"],
        "docs/pypi.md": [install],
        "CITATION.cff": [f'version: "{version}"', f"repository-code: {source}",
                         "type: software", f"license: {project['license']}", "title: StatPhys"],
        "CHANGELOG.md": [f"## {version}"],
    }.items():
        text = (ROOT / name).read_text(encoding="utf-8")
        if any(marker not in text for marker in markers):
            raise ValueError(f"Stale release reference in {name}")
    files = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    expected = {f for f in files if f and f != ".gitignore" and not f.startswith(".github/")}
    for name in expected:
        p = ROOT / name
        if (p.is_symlink() or not p.is_file() or p.suffix.lower() in {
                ".tex", ".aux", ".log", ".whl", ".zip", ".pyd", ".so", ".key", ".pem",
                ".bundle", ".pyc"} or p.name.startswith(".env")):
            raise ValueError(f"Unexpected source file {name}")
    print(f"Verified StatPhys {version} source references")
    if directory is None:
        return
    prefix = f"statphys-{version}"
    archive = directory / (prefix+".tar.gz")
    if not archive.is_file() or any(
            p != archive and (not p.is_file() or p.suffix != ".whl") for p in directory.iterdir()):
        raise ValueError("Expected exactly one matching sdist and optional wheels")
    generated = {"PKG-INFO", "setup.cfg"} | {
        "src/statphys.egg-info/"+name for name in
        ("PKG-INFO", "SOURCES.txt", "dependency_links.txt", "requires.txt", "top_level.txt")}
    seen = set()
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            root, _, name = member.name.partition("/")
            if root != prefix or ".." in name.split("/") or name.startswith("/"):
                raise ValueError(f"Invalid archive path {member.name}")
            if member.isdir():
                continue
            if not member.isfile() or name in seen or name not in expected | generated:
                raise ValueError(f"Unexpected archive member {member.name}")
            seen.add(name)
            content = tar.extractfile(member).read()
            if name in expected and content != (ROOT / name).read_bytes():
                raise ValueError(f"Modified archive member {name}")
            if name == "PKG-INFO":
                info = BytesParser().parsebytes(content)
                if (info["Name"], info["Version"], info["License-Expression"]) != (
                        project["name"], version, project["license"]):
                    raise ValueError("Inconsistent source metadata")
    missing = (expected | {"PKG-INFO"}) - seen
    if missing:
        raise ValueError(f"Missing archive files {sorted(missing)}")
    print(f"Verified {len(expected)} tracked files in {archive.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    verify(parser.parse_args().directory)
