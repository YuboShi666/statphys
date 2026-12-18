"""Run every Python example in the repository and package landing pages."""
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def main():
    for name in ("README.md", "docs/pypi.md"):
        text = (ROOT / name).read_text(encoding="utf-8")
        examples = re.findall(r"^```python\n(.*?)\n```$", text, flags=re.S | re.M)
        if not examples:
            raise ValueError(f"No Python examples in {name}")
        for i, example in enumerate(examples, start=1):
            print(f"Checking {name} example {i}", flush=True)
            with TemporaryDirectory() as directory:
                subprocess.run([sys.executable, "-c", example], cwd=directory, check=True,
                               env=dict(os.environ, MPLBACKEND="Agg"), timeout=180)


if __name__ == "__main__":
    main()
