"""Generate cross-linked, individually addressable API and example pages."""
import ast
from collections import defaultdict
from html import escape
from pathlib import Path
import inspect
import json
import re

import statphys as sp
from lessons import FILES, LESSONS, PAPERS, citations

ROOT = Path(__file__).resolve().parents[1]
RECIPES = json.loads((ROOT/"_data/recipes.json").read_text(encoding="utf8"))
PLOTS = {
    "brownian": ("Brownian motion|布朗运动", "Particle trajectories|粒子轨迹",
                 "The four colors identify independent paths in the plane. Use many paths to check the prediction MSD = 4Dt. The shape of one walk cannot determine D reliably.|四种颜色代表从原点出发的四条独立轨迹。用大量轨迹检查 MSD = 4Dt，单条路径无法可靠地确定 D。", "brownian msd"),
    "ising": ("Ising model|伊辛模型", "Critical spin domains|临界自旋畴",
              "The two colors distinguish spins ±1 on a periodic square. The detail above shows the middle 36 rows. Flip the global sign and the energy stays unchanged. A snapshot alone cannot locate the transition.|两种颜色表示周期方格上的正负自旋。上图截取中间 36 行。整体反转自旋不改变能量。仅凭一张快照无法定位相变。", "sample_ising ising_energy"),
    "fluctuations": ("Colored noise|有色噪声", "Ornstein–Uhlenbeck paths|奥恩斯坦–乌伦贝克轨迹",
                     "Three stationary time series have unit variance. In these units the autocorrelation at lag t is exp(−1.5t). Try doubling the rate and compare the decay times.|三条平稳时间序列的方差均为 1。滞后 t 的自相关为 exp(−1.5t)。尝试把速率加倍，然后比较衰减时间。", "ou_noise autocorrelation"),
    "xy": ("Vision-cone XY|视锥 XY 模型", "Nonreciprocal interactions|非互易相互作用",
           "The arrows show the central 18 rows of a planar magnet. With a 240° vision cone, two neighbors can respond differently to each other. Compare with 360° at the same step size. This short evolution illustrates a transient.|箭头表示平面磁体中间 18 行的自旋。视锥角为 240° 时，相邻自旋对彼此的响应可以不同。保持步长并调整到 360° 做对照。这里展示的是短时间演化的瞬态。", "NonreciprocalXY Langevin vortex_charge"),
    "waves": ("Coupled wave packets|耦合波包", "Underdamped Langevin dynamics|欠阻尼朗之万动力学",
              "Two pulses move toward one another on a periodic chain with unit mass and spring constant. Each line shows 160 displacements at one time. The front is the initial frame. Neighboring lines are 1.2 time units apart. At zero temperature the drag still dissipates energy. Increase the temperature to add thermal fluctuations.|两个波包在单位质量和弹簧常数的周期链上相向传播。每条曲线表示同一时刻的 160 个位移。最前方为初态，相邻曲线间隔 1.2 个时间单位。零温下阻力仍然消耗能量。升高温度可观察热涨落。", "SpringNetwork underdamped coupled_langevin"),
}
GROUPS = {
    "Simulation components": "random integrators interactions operators boundary observables",
    "Langevin dynamics": "coupled langevin gle",
    "Stochastic equations": "sde dynamics",
    "Noise and transport": "noise transport processes",
    "Discrete events": "jump",
    "Interacting systems": "ising models",
    "Monte Carlo": "monte_carlo",
    "Equilibrium": "ensemble statistics equilibrium",
    "Nonequilibrium": "kinetics nonequilibrium",
    "Rare events": "rare_events",
    "Analysis and inference": "analysis inference core",
    "Visualization and backends": "plotting visualization backends",
}
# Parameter details for the main entry points, alongside live signatures.
NOTES = {
    "coupled_langevin": (
        {"force": "SpringNetwork or ``force(t, x, *args)`` with an output matching x. Select numba to compile a compatible custom force on the CPU.",
         "args": "Tuple of runtime parameters for a custom force. Use this for parameter scans.",
         "x0, v0": "Initial positions and velocities of one system. A graph accepts (N,) or (N, d). A ring requires (N,). Omit v0 for overdamped motion.",
         "mode": "Choose underdamped for BAOAB or overdamped for Euler–Maruyama.",
         "temperature, k_b": "The bath energy is k_b times temperature. Individual coordinates receive independent kicks.",
         "mass, gamma": "Common mass and drag coefficient. Overdamped mobility is 1/gamma.",
         "dt, steps, burn_in": "Positive time interval, number of production steps and number of preceding warm-up steps.",
         "stride": "Measure at each stride end after burn-in. Must divide steps.",
         "observables": "Map names to scalar fn(t, x, v) callbacks. The arrays are borrowed read-only views.",
         "store": "Enable scalar traces and times. Online moments and the final state are always returned.",
         "backend, chunk_size": "auto uses native CPU for built-in springs. chunk_size limits the batch of Gaussian noise frames.",
         "seed": "Random seed for the thermal bath."},
        "CoupledResult", "Use final_x and final_v for the terminal configuration. The moments mapping contains time averages. Correlation between frames affects their uncertainty.", "chain"),
    "solve_vector": (
        {"x0, paths": "One initial vector (d,) or a matrix (paths, d). Each row represents a full system.",
         "drift": "A vector or callable f(x, t). It can couple all coordinates within a row.",
         "diffusion": "A dense array, a constant sparse (d, m) matrix, or a callable. Use diagonal=True for scalar or coordinate-wise amplitudes.",
         "method": "Euler uses Itô drift. Heun uses Stratonovich drift. Milstein requires local diagonal noise, independent drivers and diffusion_dx.",
         "driver_cov": "Optional dense driver covariance of shape (m, m). Avoid this at high dimension when a sparse noise factor is available.",
         "dt, steps, stride": "Advance every dt. Store the initial frame and each stride end. stride must divide steps.",
         "seed, noise": "Supply a seed or standard normals of shape (steps, paths, m)."},
        "Trajectory", "The x array has axes (time, path, coordinate). The first row of frames is the initial state.", "correlated_sde"),
    "jump_process": (
        {"initial": "Integer vector for one system.", "changes": "One row per event channel. Use integer CSR or CSC matrices for local transport.",
         "rates": "Return the nonnegative channel hazards at the current state. Forbidden channels must have zero rate.",
         "t_end, max_events": "End time and hard cap on events. Exceeding the cap raises an error.",
         "store": "True saves every event. False integrates residence times online and keeps the last state.",
         "seed": "Random seed. Native affine clocks and NumPy clocks use different streams."},
        "JumpSummary", "With store=False use time_average() for residence-weighted means. With store=True the result is a JumpTrajectory.", "exact_jumps"),
}


def tr(value, zh):
    return value.split("|")[int(zh)]


def heading(text, char="-"):
    return [text, char*(2*len(text)), ""]


def literal(code, language="python"):
    return [f".. code-block:: {language}", "", *["   "+s for s in code.splitlines()], ""]


def anchor(name):
    return "".join("-"+ch.lower() if ch.isupper() else ch for ch in name)


def refs(names):
    return " · ".join(f":ref:`sp.{k} <api-{anchor(k)}>`" for k in names.split())


def raw(html):
    return [".. raw:: html", "", *["   "+line for line in html.splitlines()], ""]


def table(rows):
    lines = [".. list-table::", "   :widths: 28 72", ""]
    for key, value in rows:
        lines += [f"   * - ``{key}``", "     - "+value]
    return lines+[""]


def inventory():
    items = defaultdict(list)
    for name in sp.__all__:
        obj = getattr(sp, name)
        if callable(obj):
            items[obj].append(name)
    for name in sp.__all__:
        mod = getattr(sp, name)
        if inspect.ismodule(mod):
            for key in getattr(mod, "__all__", []):
                obj = getattr(mod, key)
                if callable(obj) and getattr(obj, "__module__", "").startswith("statphys"):
                    items[obj].append(name+"."+key)
    result = {}
    for obj, names in sorted(items.items(), key=lambda pair: pair[1][0].lower()):
        name = names[0]
        family = obj.__module__.split(".")[1]
        group = next(g for g, modules in GROUPS.items() if family in modules.split())
        if obj.__module__ in ("statphys.dynamics.coupled", "statphys.dynamics.langevin"):
            group = "Langevin dynamics"
        if name in ("Langevin", "XYResult"):
            group = "Interacting systems"
        if name in ("JumpPath", "gillespie"):
            group = "Discrete events"
        doc = inspect.getdoc(obj) or ""
        summary = doc.split("\n")[0] or "Select the array implementation for a CPU or CUDA backend."
        if doc.startswith(obj.__name__+"("):
            fields = list(getattr(obj, "__annotations__", {}))
            summary = "Result fields include "+", ".join(fields[:4])+"." if fields else "Simulation result."
            doc = ""
        # Keep class and lowercase function pages distinct on Windows.
        slug = ("class-" if inspect.isclass(obj) else "")+name.lower()
        result["generated/api/"+slug] = dict(name=name, names=names, group=group,
                                             summary=summary, doc=doc, obj=obj)
    return result


API = inventory()
ALIASES = {key: page for page, item in API.items() for key in item["names"]}


def signature(fn):
    return re.sub(r" at 0x[0-9a-fA-F]+", "", str(inspect.signature(fn)))


def snippet(source, name):
    """Extract one runnable function even if nearby examples are rearranged."""
    code = (ROOT.parent/"examples"/source).read_text(encoding="utf8")
    node = next(node for node in ast.parse(code).body
                if isinstance(node, ast.FunctionDef) and node.name == name)
    return ast.get_source_segment(code, node)


def reference(item):
    name, obj = item["name"], item["obj"]
    lines = []
    for alias in item["names"]:
        lines += [f".. _api-{anchor(alias)}:", ""]
    lines += heading("sp."+name, "=") + literal("sp."+name+signature(obj))
    desc, _, references = (item["doc"] or item["summary"]).partition("\n\nReferences\n----------\n")
    lines += raw("".join("<p>"+escape(part)+"</p>" for part in desc.split("\n\n")))
    if len(item["names"]) > 1:
        lines += ["Also available as "+", ".join(f"``sp.{n}``" for n in item["names"][1:])+".", ""]
    if references:
        lines += heading("References") + [references, ""]
    if name in ("constrained_glauber", "cone_delta_energy", "cone_acceptance", "cone_monte_carlo"):
        lines += [":doc:`Constrained Monte Carlo and Fig. 3 </applications/glauber>` · "
                  ":ref:`Cite this method (BibTeX) <citing-individual-methods>`", ""]
    if name in NOTES:
        args, result, detail, sample = NOTES[name]
        lines += heading("Parameters")+table(args.items())+heading("Returns")
        lines += [refs(result), "", detail, ""]
        fn = snippet("high_dimension.py", sample)
        lines += heading("Example")+literal("import numpy as np\nfrom scipy import sparse\nimport statphys as sp\n\n\n"+fn+f"\n\nprint({sample}())")
    if inspect.isclass(obj):
        members = []
        for key in dir(obj):
            member = getattr(obj, key)
            if key.startswith("_") or not (callable(member) or isinstance(member, property)):
                continue
            sig = signature(member) if callable(member) else ""
            members += literal(key+sig)
            if member.__doc__:
                members += raw("<p>"+escape(inspect.getdoc(member))+"</p>")
        if members:
            lines += heading("Methods and properties")+members
    related = [(g["id"], tr(g["title"], False)) for g in RECIPES if name in g["api"].split()]
    related += [("plot-"+k, tr(v[0], False)) for k, v in PLOTS.items() if name in v[3].split()]
    if related:
        lines += heading("Related examples")
        lines += [f"* :doc:`{title} <../en/{key}>`" for key, title in related]
    lines += ["", ":doc:`Browse the API </api/index>`", ""]
    return lines


def basic_code(key):
    functions, run = (PAPERS[key] if key in PAPERS else LESSONS[key])[:2]
    parts = ["import numpy as np\nimport statphys as sp"]
    parts += [snippet("basic.py", name) for name in functions.split()]
    return "\n\n\n".join(parts + [run])


def solver_code(key):
    if key.startswith("plot-"):
        name = key.removeprefix("plot-")
        return ("import numpy as np\nimport statphys as sp\n\n\n"+snippet("gallery.py", name)
                + f"\n\ndata = {name}()\nprint(data.shape)")
    return next(r["code"] for r in RECIPES if r["id"] == key)


def examples_nav(zh):
    actions = (("solver", "Solver|调用求解器"), ("basic", "Basic code|基础代码"),
               ("sources", "Code & sources|代码与出处"))
    links = "".join(f'<a href="#example-{key}">{tr(label, zh)}</a>' for key, label in actions)
    label = tr("Example sections|示例章节", zh)
    return raw(f'<nav class="example-nav" aria-label="{label}">{links}</nav>')


def block(key, kind, zh):
    text = solver_code(key) if kind == "solver" else basic_code(key)
    filename = f"{key}-{kind}.py"
    label = tr("Download|下载", zh)
    return (raw(f'<div class="code-target" id="example-{kind}"></div>')
            + literal(text) + [f":download:`{label} {filename} <../scripts/{filename}>`", ""])


def components(key, zh, *, root="../.."):
    """Each example remains runnable if copied without the preceding block."""
    functions, _, explanation, references = LESSONS[key]
    lines = heading(tr("Build it from basic components|用基础组件实现", zh))
    lines += [tr(explanation, zh), ""]
    if key == "ring":
        lines += literal(basic_code(key))
    else:
        lines += block(key, "basic", zh)
        lines += raw('<div class="code-target" id="example-sources"></div>')
    lines += heading(tr("Code and sources|代码与出处", zh))
    source = ("examples/gallery.py" if key.startswith("plot-") else
              "examples/coupled_chain.py" if key == "ring" else
              "docs/_data/recipes.json")
    lines += [tr("StatPhys teaching example|StatPhys 原创教学示例", zh)
              + f" · ``{source}`` · :download:`basic.py <{root}/../examples/basic.py>`"
              + " · " + ", ".join(f"``{f}``" for f in functions.split()), ""]
    lines += [citations(references), ""]
    lang = "zh" if zh else "en"
    lines += [f":doc:`{tr('All example sources|示例来源索引', zh)} </{lang}/sources>`", ""]
    if key in ("xy", "plot-xy"):
        lines += [f":doc:`{tr('Compare starts and time steps|比较初态与步长', zh)} </{lang}/xy-study>`", ""]
    return lines


def paper_steps(key):
    lines = raw('<div class="code-target" id="example-basic"></div>')
    lines += heading("Build it from basic components")
    lines += [PAPERS[key][2], ""] + literal(basic_code(key))
    return lines + [":download:`basic.py <../../examples/basic.py>` · "
                    ":doc:`Method references </en/sources>`", ""]


def source_index(zh):
    lines = []
    for name, (topic, keys) in FILES.items():
        lines += heading(name + ".py")
        lines += [f":download:`{name}.py <../../examples/{name}.py>` · {topic}", "",
                  citations(keys), ""]
        if name == "paper_applications":
            lines += [":doc:`" + tr("Data and comparisons </applications/index>|论文与数据 </zh/applications>", zh) + "`", ""]
        if name == "constrained_glauber":
            lines += [":doc:`" + tr("Constrained Monte Carlo </applications/glauber>|约束蒙特卡洛 </zh/glauber>", zh) + "`", ""]
    return lines


def recipe(g, zh):
    def t(value):
        return tr(value, zh)
    lines = heading(t(g["title"]), "=")+[t(g["intro"]), ""]
    lines += examples_nav(zh) + heading(t("Use the solver|调用求解器"))
    lines += block(g["id"], "solver", zh)+heading(t("Parameters|参数"))
    lines += table((row.split("|")[0], row.split("|")[1+int(zh)]) for row in g["params"])
    lines += heading(t("Interpret the result|如何解读结果"))
    lines += [t(g["read"]), "", ".. note::", "", "   "+t(g["tip"]), ""]
    lines += components(g["id"], zh)
    return lines+heading(t("Related API|相关接口"))+[refs(g["api"]), ""]


def plot_page(key, zh):
    title, topic, note, names = PLOTS[key]
    lines = heading(tr(title, zh), "=")
    image = "wave-1" if key == "waves" else key
    lines += raw(f'<div class="detail-art {key}"><img src="../../_static/{image}.svg" alt="{tr(topic, zh)}"></div>')
    lines += [tr(note, zh), ""] + examples_nav(zh)
    lines += heading(tr("Run the simulation|运行模拟", zh)) + block("plot-"+key, "solver", zh)
    if key == "waves":
        lines += [tr("The default temperature is 0.0005. Use ``waves(0.)`` or ``waves(0.005)`` for the other two views.|默认温度为 0.0005。可调用 ``waves(0.)`` 或 ``waves(0.005)`` 重现首页的另两种温度。", zh), ""]
    text = ("下载模拟及绘图代码" if zh else "Download simulation and plotting code")
    lines += [f":download:`{text} <../../../examples/gallery.py>`", ""]
    lines += components("plot-"+key, zh)
    return lines+heading(tr("Related API|相关接口", zh))+[refs(names), ""]


def generate(app):
    scripts = ROOT/"generated/scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    for key in [r["id"] for r in RECIPES] + ["plot-"+k for k in PLOTS]:
        for kind, source in (("solver", solver_code(key)), ("basic", basic_code(key))):
            file = scripts / f"{key}-{kind}.py"
            text = source.strip()+"\n"
            if not file.exists() or file.read_text(encoding="utf8") != text:
                file.write_text(text, encoding="utf8")
    pages = {page: reference(obj) for page, obj in API.items()}
    for lang in ["en", "zh"]:
        prefix = f"generated/{lang}/"
        for g in RECIPES:
            pages[prefix+g["id"]] = recipe(g, lang=="zh")
        for key in PLOTS:
            pages[prefix+"plot-"+key] = plot_page(key, lang=="zh")
    for page, lines in pages.items():
        target = ROOT/(page+".rst")
        target.parent.mkdir(parents=True, exist_ok=True)
        text = "\n".join(lines).rstrip()+"\n"
        if not target.exists() or target.read_text(encoding="utf8") != text:
            target.write_text(text, encoding="utf8")
    app.config.exclude_patterns.extend(
        p.relative_to(ROOT).as_posix() for p in (ROOT/"generated").rglob("*.rst")
        if p.relative_to(ROOT).with_suffix("").as_posix() not in pages)
