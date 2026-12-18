"""Verify the static documentation without network access or a running server."""
import argparse
import json
import tomllib
from collections import deque
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit


class Page(HTMLParser):
    def __init__(self, source):
        super().__init__()
        self.ids = set()
        self.links = []
        self.examples = []
        self.author = None
        self.credits = 0
        self.footer = []
        self.in_footer = False
        self.counters = {"entry": 0, "method": 0, "example-card": 0}
        self.feed(source)
        self.close()

    def handle_starttag(self, tag, pairs):
        attrs = dict(pairs)
        if tag == "a" and "example-main" in attrs.get("class", "").split():
            self.examples.append(attrs["href"])
        if tag == "meta" and attrs.get("name") == "author":
            self.author = attrs.get("content")
        if tag == "a" and attrs.get("href") == "https://openai.com/codex/":
            self.credits += 1
        if tag == "footer":
            self.in_footer = True
        if "id" in attrs:
            if attrs["id"] in self.ids:
                raise ValueError(f"Duplicate id {attrs['id']}")
            self.ids.add(attrs["id"])
        for kind in attrs.get("class", "").split():
            if kind in self.counters:
                self.counters[kind] += 1
        for key in ("href", "src", "action", "data-wave"):
            if attrs.get(key):
                self.links.append((tag, attrs[key]))

    def handle_endtag(self, tag):
        if tag == "footer":
            self.in_footer = False

    def handle_data(self, data):
        if self.in_footer:
            self.footer.append(data)


def check_release(root, pages):
    project = Path(__file__).resolve().parents[1]
    info = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf8"))["project"]
    author = ", ".join(person["name"] for person in info["authors"])
    url = f'{info["urls"]["Source"]}/tree/v{info["version"]}'
    for path, page in pages.items():
        if not author or page.author != author or author not in "".join(page.footer):
            raise ValueError(f"Missing developer credit in {path}")
        expected = 2 if path in (root / "index.html", root / "zh/index.html") else 1
        if page.credits != expected or "OpenAI Codex" not in "".join(page.footer):
            raise ValueError(f"Missing or duplicate development assistance credit in {path}")
        if ("a", url) not in page.links:
            raise ValueError(f"Missing release link in {path}")
    install = f'git+{info["urls"]["Source"]}.git@v{info["version"]}'
    for lang in ("en", "zh"):
        if install not in (root / lang / "install.html").read_text(encoding="utf8"):
            raise ValueError(f"Stale installation command in {lang}")
    if (root / "statphys.pdf").read_bytes() != (project / "docs/statphys.pdf").read_bytes():
        raise ValueError("Stale introduction PDF")
    for home, prefix in (("index.html", ""), ("zh/index.html", "../")):
        if ("a", prefix + "statphys.pdf") not in pages[root / home].links:
            raise ValueError(f"Missing PDF link in {home}")


def check_method_citation(root, pages):
    """Keep the article distinct from the software citation and the data DOI."""
    doi = "https://doi.org/10.1038/s41567-026-03317-0"
    bib = Path(__file__).resolve().parents[1] / "docs/_data/Shi2026Hamiltonian.bib"
    guide = root / "licensing.html"
    articles = [guide, root / "applications/glauber.html", root / "zh/glauber.html"]
    names = ("constrained_glauber", "cone_delta_energy", "cone_acceptance", "cone_monte_carlo")
    for page in articles + [root / "generated/api" / f"{name}.html" for name in names]:
        urls = {url for tag, url in pages[page].links if tag == "a"}
        if doi not in urls:
            raise ValueError(f"Missing journal DOI in {page}")
        if page != guide and not any(u.endswith("licensing.html#citing-individual-methods") for u in urls):
            raise ValueError(f"Missing method citation link in {page}")
        if page in articles:
            links = [url for url in urls if url.endswith("/" + bib.name)]
            if len(links) != 1 or (page.parent / links[0]).read_bytes() != bib.read_bytes():
                raise ValueError(f"Missing or stale BibTeX download in {page}")


def verify(root):
    root = root.resolve()
    # Sphinx can leave stale files in an existing output directory.
    for file in root.rglob("*"):
        if file.suffix.lower() == ".tex" and file.is_file():
            raise ValueError(f"TeX source in website export: {file.relative_to(root)}")
    pages = {p: Page(p.read_text(encoding="utf8")) for p in root.rglob("*.html")}
    needed = ["index", "api/index", "atlas", "applications/index", "search", "licensing"]
    for lang in ("en", "zh"):
        needed.extend(f"{lang}/{name}" for name in ("quickstart", "components", "choose", "scaling", "recipes", "paths"))
    for name in needed:
        if root/(name+".html") not in pages:
            raise ValueError(f"Missing {name}")
    check_release(root, pages)
    check_method_citation(root, pages)
    pending = deque([root/"index.html"])
    seen = set()
    count = 0
    while pending:
        path = pending.popleft()
        if path in seen:
            continue
        seen.add(path)
        for tag, url in pages[path].links:
            u = urlsplit(url)
            if unquote(u.path).lower().endswith(".tex"):
                raise ValueError(f"TeX source link in {path.name}")
            if u.netloc or u.scheme:
                if tag != "a" or u.scheme not in ("https", "http", "mailto"):
                    raise ValueError(f"Unexpected external resource in {path.name} {url}")
                continue
            target = (path.parent/unquote(u.path)).resolve() if u.path else path
            count += 1
            if not target.is_relative_to(root) or not target.is_file():
                raise ValueError(f"Missing target from {path} to {url}")
            if target in pages:
                if u.fragment and unquote(u.fragment) not in pages[target].ids:
                    raise ValueError(f"Unknown fragment from {path} to {url}")
                pending.append(target)
    if set(pages) != seen:
        raise ValueError(f"Unreachable pages {set(pages)-seen}")
    index = (root/"_static/directory.js").read_text(encoding="utf8")
    data = json.loads(index.removeprefix("window.StatPhysIndex=").strip().removesuffix(";"))
    searchable = {root/(key+".html") for key, _, _ in data["entries"]}
    if searchable != seen-{root/"search.html"}:
        raise ValueError("Search index differs from the page inventory")
    for mapping in data["bookmarks"].values():
        if not all(root/(page+".html") in pages for page in mapping.values()):
            raise ValueError("A legacy bookmark has no destination")
    api_count = len(list((root/"generated/api").glob("*.html")))
    if not api_count or pages[root/"api/index.html"].counters["entry"] != api_count:
        raise ValueError("API directory differs from generated API pages")
    for lang in ("en", "zh"):
        page = pages[root/lang/"recipes.html"]
        expected = {f"../generated/{lang}/{p.name}" for p in (root/"generated"/lang).glob("*.html")}
        required = expected | {"xy-study.html", "quickstart.html", "paths.html",
                               "glauber.html" if lang == "zh" else "../applications/glauber.html"}
        required.update(f"../applications/{key}.html" for key in ("baoab", "howse", "wolff", "barato"))
        links = {url for tag, url in page.links if tag == "a"}
        if (page.counters["example-card"] != len(required) or set(page.examples) != required
                or len(page.examples) != len(required)):
            raise ValueError(f"Incomplete gallery in {lang}")
        if not {p+"#example-basic" for p in required} <= links or not {
                p+"#example-solver" for p in expected} <= links:
            raise ValueError(f"Missing code shortcut in {lang}")
    print(f"Verified {len(pages)} pages, {count} local references, {api_count} API entries.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path, nargs="?", default=Path("docs/_build/html"))
    verify(parser.parse_args().site)
