"""Run both teaching paths after checking the HTML against the source checkout.

Use Python 3.12 with the plot extra and a trusted checkout. No network is needed.
"""
import argparse
import io
from contextlib import chdir, redirect_stdout
from html.parser import HTMLParser
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs/_support"))
from content import PLOTS, RECIPES, basic_code, snippet
from lessons import FILES, LESSONS, PAPERS, REFERENCES, source_markdown


class Blocks(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.samples = []
        self.python = False
        self.capture = False
        self.links = []
        self.feed(path.read_text(encoding="utf8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "highlight-python" in attrs.get("class", "").split():
            self.python = True
        if tag == "pre" and self.python:
            self.samples.append("")
            self.capture = True
        if tag == "a":
            self.links.append(attrs.get("href"))

    def handle_data(self, data):
        if self.capture:
            self.samples[-1] += data

    def handle_endtag(self, tag):
        if tag == "pre":
            self.capture = self.python = False


def check(root):
    if (ROOT / "examples/README.md").read_text(encoding="utf8") != source_markdown():
        raise ValueError("Run python docs/_support/lessons.py to update the source index")
    recipes = {r["id"]: r["code"] for r in RECIPES}
    for k in PLOTS:
        recipes["plot-"+k] = ("import numpy as np\nimport statphys as sp\n\n\n" +
                              snippet("gallery.py", k) + f"\n\ndata = {k}()\nprint(data.shape)")
    if set(recipes) | {"ring"} != set(LESSONS):
        raise ValueError("Missing lesson or obsolete example")
    for lang in ["en", "zh"]:
        directory = Blocks(root / lang / "sources.html")
        for name in FILES:
            if not any(link and link.endswith("/"+name+".py") for link in directory.links):
                raise ValueError(f"Missing download for {name}")
    for key, code in recipes.items():
        pair = [code.strip(), basic_code(key).strip()]
        for lang in ["en", "zh"]:
            page = Blocks(root / "generated" / lang / (key+".html"))
            if [s.strip() for s in page.samples] != pair:
                raise ValueError(f"Rendered code differs for {key} in {lang}")
            for kind, text in zip(("solver", "basic"), pair):
                filename = f"{key}-{kind}.py"
                files = [link for link in page.links if link and link.endswith("/"+filename)]
                if len(files) != 1:
                    raise ValueError(f"Missing or duplicate download for {filename}")
                path = root / "generated" / lang / files[0]
                if path.read_text(encoding="utf8").strip() != text:
                    raise ValueError(f"Download differs from rendered code for {filename}")
            for ref in LESSONS[key][3].split():
                url = REFERENCES[ref][2]
                if not any(link and link.endswith(url) for link in page.links):
                    raise ValueError(f"Missing source for {key} in {lang}")
        for i, source in enumerate(pair):
            with redirect_stdout(io.StringIO()):
                exec(compile(source, f"{key}-{i}.py", "exec"), {"__name__": "__main__"})
            plt.close("all")
        print(f"Verified {key}")
    print(f"Ran {2*len(recipes)} independent blocks. Both languages match.")
    for key in [*PAPERS, "ring"]:
        path = "en/quickstart.html" if key == "ring" else f"applications/{key}.html"
        if key == "glauber":
            blocks = Blocks(root / path).samples
            if len(blocks) != 2 or blocks != Blocks(root / "zh/glauber.html").samples:
                raise ValueError("Both constrained Monte Carlo lessons must have matching examples")
            exec(compile(blocks[0], "constrained_glauber.py", "exec"), {"__name__": "__main__"})
        source = basic_code(key)
        if source.strip() != Blocks(root / path).samples[-1].strip():
            raise ValueError(f"Component code differs on {path}")
        exec(compile(source, f"{key}.py", "exec"), {"__name__": "__main__"})
        print(f"Verified {key}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path, nargs="?", default=ROOT / "docs/_build/html")
    site = parser.parse_args().site.resolve()
    with TemporaryDirectory() as tmp, chdir(tmp):
        check(site)
