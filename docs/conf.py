"""Build a static guide against the installed StatPhys distribution."""
from pathlib import Path
from runpy import run_path
import csv
import sys
import json
import tomllib
from urllib.parse import quote
from html import escape

from docutils import nodes
from docutils.utils.math.latex2mathml import tex2mathml

import statphys as sp

sys.path.insert(0, str(Path(__file__).resolve().parent/"_support"))
from content import API, ALIASES, GROUPS, PLOTS, RECIPES, anchor, generate, raw, tr
from content import basic_code, components, literal, paper_steps, source_index
from figures import draw, example_art
from showcase import FORMATS, TOPICS, catalog

SHOWCASES = {lang: list(catalog(RECIPES, PLOTS, lang)) for lang in ("en", "zh")}

ROOT = Path(__file__).resolve().parent
project = "StatPhys"
metadata = tomllib.loads((ROOT.parent / "pyproject.toml").read_text(encoding="utf8"))["project"]
author = ", ".join(person["name"] for person in metadata["authors"])
release = metadata["version"]
if sp.__version__ != release:
    raise RuntimeError("Install the matching StatPhys build before generating documentation")
version = release
extensions = ["sphinx_copybutton", "sphinx.ext.githubpages"]
exclude_patterns = ["_build", "_data", "_templates"]
source_suffix = ".rst"
html_math_renderer = "mathml"
html_theme = "basic"
html_use_index = False
html_title = f"StatPhys {release}"
html_favicon = "_static/mark.svg"
html_static_path = ["_static"]
html_extra_path = ["statphys.pdf"]
html_context = {
    "developers": author,
    "release_url": f'{metadata["urls"]["Source"]}/tree/v{release}',
    "intro_version": release,
}
templates_path = ["_templates"]
html_css_files = ["statphys.css"]
html_js_files = ["directory.js", "docs.js"]
html_show_sphinx = False
html_copy_source = False
html_show_sourcelink = False
highlight_language = "python"


def heading(text, char):
    return [text, char*(2*len(text)), ""]


def atlas():
    lines, group = [], None
    lines += raw('<div class="filter"><input type="search" data-filter="atlas" aria-label="Search methods" '
                 'placeholder="Search methods, authors or physical questions">'
                 '<select aria-label="Implementation status"><option value="">All statuses</option>'
                 '<option>API</option><option>Example</option><option>Literature</option></select>'
                 '<output></output></div><p class="no-match" hidden>No matching methods. Try clearing a filter.</p>')
    with (ROOT/"methods/catalog.csv").open(encoding="utf8") as f:
        for rec in csv.DictReader(f):
            if group != rec["topic"]:
                group = rec["topic"]
                lines += heading(group, "-")
            status = rec["status"]
            links = []
            if status == "API":
                links = [f'<a href="{ALIASES[k]}.html">sp.{k}</a>' for k in rec["entry"].split()]
            links.append(f'<a href="https://doi.org/{quote(rec["doi"])}">{escape(rec["author"])} ({rec["year"]})</a>')
            lines += raw(f'<div class="method" data-status="{status}"><strong>{escape(rec["method"])}</strong>'
                         f'<span class="status">{status}</span><p>{escape(rec["application"])}. {escape(rec["check"])}</p>'
                         f'{" · ".join(links)}</div>')
    return lines


def comparison(key):
    with (ROOT/"_data/comparison.csv").open(encoding="utf8") as f:
        rows = [r for r in csv.DictReader(f) if r["study"] == key]
    label = {"howse": "Lag (s)", "wolff": "Side", "barato": "States"}.get(key, "Step")
    lines = [".. list-table::", "   :header-rows: 1", "", "   * - "+label, "     - StatPhys ± SEM",
             "     - Reference", "     - Difference"]
    for r in rows:
        ref = f"{float(r['reference']):.6g}"
        lines += ["   * - "+r["parameter"], f"     - {float(r['statphys']):.6g} ± {float(r['sem']):.2g}",
                  "     - "+ref, f"     - {float(r['difference']):+.3g}"]
    return lines+[""]


def gallery(zh):
    """Generate the local interactive plots from the downloadable example."""
    traces = run_path(str(ROOT.parent/"examples/paths.py"))["traces"]
    seeds = (42, 10, 33, 7, 16, 101, 15, 37, 21, 12, 9, 24)
    names = {"ring": "耦合振子" if zh else "Coupled ring",
             "brownian": "自由布朗运动" if zh else "Brownian motion",
             "ou": "奥恩斯坦–乌伦贝克过程" if zh else "Ornstein–Uhlenbeck",
             "bridge": "布朗桥" if zh else "Brownian bridge"}
    runs = {key: {i: traces(key, i).round(5).T.tolist() for i in seeds} for key in names}
    options = "".join(f'<option value="{k}">{v}</option>' for k, v in names.items())
    choices = "".join(f"<option>{i}</option>" for i in seeds)
    return [".. raw:: html", "",
            f'   <div class="sp-paths" lang="{"zh" if zh else "en"}">',
            f'   <label>{"模型" if zh else "Model"} <select>{options}</select></label>',
            f'   <label>{"种子" if zh else "Seed"} <select>{choices}</select></label>',
            f'   <svg viewBox="0 0 704 348" role="img" aria-label="{"位置与时间" if zh else "Position over time"}"></svg>',
            '   <output></output>',
            f'   <script type="application/json">{json.dumps(runs, allow_nan=False, separators=(",", ":"))}</script>',
            '   </div><script src="../_static/paths.js"></script>', ""]


def expand(app, name, source):
    if name in {"en/install", "zh/install"}:
        # Resolve the optional download only in explicitly selected builds.
        bundle = ""
        if app.tags.has("linux_bundle"):
            label = "下载 Linux 安装包和校验清单" if name.startswith("zh/") else "Download Linux builds and checksums"
            filename = f"statphys-{release}-linux-x86_64.zip"
            bundle = f":download:`{label} <../_build/{filename}>`"
        source[0] = source[0].replace(".. insert-LINUX-BUNDLE", bundle)
    for key, fn, dep in [
        ("INSTALL", lambda: [
            ".. code-block:: console", "",
            f'   $ python -m pip install "statphys @ git+{metadata["urls"]["Source"]}.git@v{release}"',
        ], "../pyproject.toml"),
        ("RING", lambda: components("ring", name.startswith("zh/"), root=".."), "../examples/basic.py"),
        ("MIRROR", lambda: literal(basic_code("glauber")), "../examples/basic.py"),
        ("BASIC", lambda: paper_steps(name.split("/")[-1]), "../examples/basic.py"),
        ("SOURCES", lambda: source_index(name.startswith("zh/")), "_support/lessons.py"),
        ("PATHS", lambda: gallery(name.startswith("zh/")), "../examples/paths.py"),
        ("API", lambda: hidden("generated/api/"), "_support/content.py"),
        ("RECIPES", lambda: hidden("generated/"+name[:2]+"/"), "_data/recipes.json"),
        ("ATLAS", atlas, "methods/catalog.csv"),
        *((k, lambda k=k: comparison(k), "_data/comparison.csv")
          for k in ("howse", "wolff", "barato", "baoab", "ring"))
    ]:
        marker = f".. insert-{key}"
        if marker in source[0]:
            app.env.note_dependency(str(ROOT/dep))
            source[0] = source[0].replace(marker, "\n".join(fn()))


def hidden(prefix):
    return [".. toctree::", "   :glob:", "   :hidden:", "", "   /"+prefix+"*", ""]


def context(app, name, template, ctx, doctree):
    zh = name.startswith(("zh/", "generated/zh/"))
    locale = "zh" if zh else "en"
    home = name in ("index", "zh/index")
    def label(value):
        return tr(value, zh)
    if home:
        target = "index" if zh else "zh/index"
    elif name in ("applications/glauber", "zh/glauber"):
        target = "applications/glauber" if zh else "zh/glauber"
    elif name.startswith("applications/"):
        target = "zh/applications"
    elif name == "zh/applications":
        target = "applications/index"
    else:
        target = name.replace(locale+"/", ("en" if zh else "zh")+"/", 1)
        if target == name or target not in app.env.found_docs:
            target = "index" if zh else "zh/index"
    area = "guide"
    if name in API or name == "api/index":
        area = "api"
    elif name.startswith("applications/") or name in ("zh/applications", "zh/glauber"):
        area = "papers"
    elif name == "atlas":
        area = "atlas"
    elif name.endswith(("/recipes", "/paths", "/sources", "/xy-study")) or name.startswith("generated/"):
        area = "examples"
    ctx.update(zh=zh, lang=locale, home=home, area=area, label=label,
               showcase=SHOWCASES[locale], topics=TOPICS, formats=FORMATS,
               directory=name == locale + "/recipes",
               language_target=target, api=API, plots=PLOTS, recipes=RECIPES, groups=GROUPS,
               slug=lambda title: title.lower().replace(" ", "-"))


def finish(app, exc):
    if exc or app.builder.name != "html":
        return
    static = Path(app.outdir)/"_static"
    draw(ROOT, static)
    example_art(ROOT, static)
    example_search = {c["page"]: c["terms"] for cards in SHOWCASES.values() for c in cards}
    entries = []
    for page in sorted(app.env.found_docs):
        title = app.env.titles[page].astext()
        if page in API:
            item = API[page]
            details = item["group"]+" "+" ".join(item["names"])+" "+item["summary"]
        else:
            doc = app.env.get_doctree(page)
            details = " ".join(n.astext() for n in doc.findall(nodes.title))
        if page in example_search:
            details += " " + example_search[page]
        entries.append([page, title, details])
    aliases = {}
    for page, item in API.items():
        aliases.setdefault(nodes.make_id("sp."+item["name"]), page)
    for name, page in ALIASES.items():
        aliases.setdefault(nodes.make_id("api-"+anchor(name)), page)
    for name, page in ALIASES.items():
        aliases.setdefault("api-"+anchor(name), page)
    # Docutils numbered collisions in the original flat 0.1.0 API.
    for number, name in enumerate(
        ["canonical"]*3 + ["CurrentStatistics", "EntropyBudget"] +
        ["GaussianNoise"]*2 + ["GrandCanonical"]*2 + ["microcanonical"]*3, 1
    ):
        aliases[f"id{number}"] = ALIASES[name]
    # Stable bookmarks from the original bilingual recipe lists.
    bookmarks = {"api/index": aliases}
    for lang in ("en", "zh"):
        mapping = {}
        anonymous = 2
        for recipe in RECIPES:
            key = nodes.make_id(tr(recipe["label"], lang=="zh"))
            if not key:
                key = f"id{anonymous}"
                anonymous += 1
            mapping[key] = f"generated/{lang}/"+recipe["id"]
        bookmarks[lang+"/recipes"] = mapping
    (static/"directory.js").write_text("window.StatPhysIndex="+json.dumps(
        {"entries": entries, "bookmarks": bookmarks}, ensure_ascii=False)+";\n", encoding="utf8")


def render_math(writer, node):
    """Use native MathML so an extracted guide needs no external scripts."""
    block = isinstance(node, nodes.math_block)
    tag = "div" if block else "span"
    writer.body.append(writer.starttag(node, tag, "", CLASS="math"))
    writer.body.append(tex2mathml(node.astext(), as_block=block))
    writer.body.append(f"</{tag}>")
    raise nodes.SkipNode


def setup(app):
    app.add_html_math_renderer("mathml", (render_math, None), (render_math, None))
    app.connect("source-read", expand)
    app.connect("builder-inited", generate)
    app.connect("html-page-context", context)
    app.connect("build-finished", finish)
