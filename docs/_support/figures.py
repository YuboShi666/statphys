"""Small, deterministic SVG plots made from the example simulations."""
from runpy import run_path
import numpy as np


def path(x, y):
    return "M" + " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(x, y))


def svg(w, h, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
            f'fill="none" stroke-linejoin="round" stroke-linecap="round">{body}</svg>')


def wave_surface(z):
    # Orthographic view. Curves are constant-time cross sections.
    i = np.arange(z.shape[1])
    floor = 223 + i*0.35
    field = ['<defs><linearGradient id="ocean" x2="1" y2=".16">'
             '<stop stop-color="#103c9b"/><stop offset=".41" stop-color="#1462d1"/>'
             '<stop offset=".72" stop-color="#039bab"/><stop offset="1" stop-color="#10b998"/>'
             '</linearGradient></defs>']
    for j in range(60, -1, -1):
        x = 22 + 3.23*i + 2.45*j
        y = floor + 105 - 2.85*j - z[j]*156
        curve = path(x, y)
        field.append(f'<path d="{curve} L{x[-1]:.1f},{floor[-1]+110-2.85*j:.1f} '
                     f'L{x[0]:.1f},{floor[0]+110-2.85*j:.1f}Z" fill="#f7fcff" fill-opacity=".86"/>')
        field.append(f'<path d="{curve}" stroke="url(#ocean)" stroke-width="1.52"/>')
    return svg(710, 405, "".join(field))


def walk_svg(a):
    origin = (a.min(axis=(0, 1))+a.max(axis=(0, 1)))/2
    scale = min(354, 174) / np.ptp(a, axis=(0, 1)).max()
    curves = []
    for xy, color in zip((a-origin).transpose(1, 0, 2),
                         ("#e67a38", "#3765db", "#00a288", "#7849ba")):
        x, y = xy.T * scale
        curves.append(f'<path d="{path(180+x, 100-y)}" stroke="{color}" stroke-width="1.55"/>')
    return svg(360, 200, "".join(curves))


def domains(a):
    # Central horizontal slice of the full 64 x 64 lattice.
    cells = "".join(f"M{col} {row}h1v1h-1Z" for row, col in np.argwhere(a[14:50] > 0))
    return svg(64, 36, '<rect width="64" height="36" fill="#213e76"/>'
               f'<path d="{cells}" fill="#f3a273" shape-rendering="crispEdges"/>')


def ou_svg(a):
    curves = []
    for values, color in zip(a.T, ("#6784de", "#8e58cc", "#007d83")):
        d = path(np.linspace(0, 360, len(values)), 88-values*27)
        curves.append(f'<path d="{d}" stroke="{color}" stroke-width="1.8"/>')
    return svg(360, 200, "".join(curves))


def spins(a):
    arrows = []
    for j, row in enumerate(a[7:25][::-1]):
        for i, theta in enumerate(row):
            h = (np.cos(theta)*72+192) % 360
            arrows.append(f'<path transform="translate({5.5+11*i} {5.5+11*j}) '
                          f'rotate({-np.degrees(theta):.1f})" d="M-4 0H4M1 -2L4 0L1 2" '
                          f'stroke="hsl({h:.0f},70%,42%)" stroke-width="1.26"/>')
    return svg(352, 198, "".join(arrows))


def draw(root, folder):
    compute = run_path(str(root.parent/"examples/gallery.py"))
    for index, temp in enumerate((0., .0005, .005)):
        surface = wave_surface(compute["waves"](temp))
        (folder/f"wave-{index}.svg").write_text(surface, encoding="utf8")
    for label, renderer in (("ising", domains), ("brownian", walk_svg),
                            ("fluctuations", ou_svg), ("xy", spins)):
        (folder/f"{label}.svg").write_text(renderer(compute[label]()), encoding="utf8")


# Compact plots for the example directory. Use simulation data, saved study
# tables or explicit analytical curves. Each preview has its own scale.
BLUE, TEAL, RED, VIOLET = "#2165c5", "#008775", "#cf5344", "#7754be"


def chart(x, ys, labels, *, colors=(BLUE, TEAL, RED, VIOLET), points=False, bars=False,
          errors=None, fill=False):
    x = np.asarray(x)
    ys = np.array(ys, dtype=float)
    low, high = ys.min(), ys.max()
    if errors is not None:
        low = min(low, np.min(ys[0]-errors))
        high = max(high, np.max(ys[0]+errors))
    if bars or fill:
        low = min(low, 0.)
    u = 49 + 302*(x-x.min())/np.ptp(x)
    def scale(y):
        return 134 - 110*(y-low)/max(high-low, 1e-12)

    parts = ['<g stroke="#829bbc" opacity=".28" stroke-dasharray="3 4">',
             '<path d="M36 24H360M36 79H360M36 134H360M113 20V148M199 20V148M285 20V148"/></g>',
             '<path stroke="#829bbc" d="M36 17V148H363"/>',
             '<g font-family="serif" font-size="17" font-style="italic" fill="#364c68">',
             f'<text x="28" y="30" text-anchor="end">{labels[0]}</text>',
             f'<text x="370" y="153">{labels[1]}</text></g>']
    for j, (y, color) in enumerate(zip(ys, colors)):
        v = scale(y)
        curve = path(u, v)
        if fill:
            parts.append(f'<path d="{curve}L351 134H49Z" fill="{color}" opacity=".11"/>')
        if bars:
            width = min(14, 250/len(u))
            for a, b in zip(u, v):
                parts.append(f'<path d="M{a:.1f} 134V{b:.1f}" stroke="{color}" '
                             f'stroke-width="{width:.1f}" stroke-linecap="butt" opacity=".75"/>')
        else:
            lw = 1.75 if len(x) > 80 else 2.5
            parts.append(f'<path d="{curve}" stroke="{color}" stroke-width="{lw}"/>')
        if j == 0 and errors is not None:
            for a, b, dy in zip(u, v, errors):
                h = 110*dy/(high-low)
                parts.append(f'<path d="M{a-5:.1f} {b-h:.1f}h10m-5 0v{2*h:.1f}m-5 0h10" '
                             f'stroke="{color}" stroke-width="2"/>')
        if points:
            for a, b in zip(u, v):
                parts.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="3.4" fill="white" '
                             f'stroke="{color}" stroke-width="2"/>')
    return svg(392, 172, "".join(parts))


def jump_chart(rates, seed, end):
    import statphys as sp

    r = sp.gillespie(rates, 0, end, seed=seed)
    t = np.repeat(np.append(r.t, end), 2)[1:-1]
    return chart(t, [np.repeat(r.states, 2)], ("s", "t"), colors=[TEAL])


def example_art(root, folder):
    """Draw the directory without rerunning any long paper scans."""
    import csv
    import statphys as sp
    from scipy.stats import skellam

    def save(key, data):
        (folder/f"preview-{key}.svg").write_text(data, encoding="utf8")

    def table(file):
        with (root/"_data"/file).open(encoding="utf8") as f:
            return list(csv.DictReader(f))

    results = table("glauber.csv")
    # The extended cold control is the last row and replaces its baseline point.
    curves = [{float(r["temperature"]): float(r["m"]) for r in results if r["method"] == name}
              for name in ("constrained", "langevin", "selfish")]
    grid = sorted(curves[0])
    save("glauber", chart(grid, [[c[t] for t in grid] for c in curves], ("m", "T/J"),
                          colors=[BLUE, RED, TEAL], points=True))
    results = table("comparison.csv")
    for key, labels in {"wolff": ("C", "L"), "howse": ("r²", "t"), "barato": ("F", "N"),
                        "baoab": ("x²", "h")}.items():
        data = [r for r in results if r["study"] == key]
        x, y, sem, ref = np.array([[float(r[field]) for r in data]
                                   for field in ("parameter", "statphys", "sem", "reference")])
        save(key, chart(x, [y, ref], labels, points=True, errors=sem, colors=[BLUE, RED]))

    examples = root.parent/"examples"
    basic = run_path(str(examples/"basic.py"))
    traces = run_path(str(examples/"paths.py"))["traces"]
    for key, model in (("paths", "bridge"), ("ring", "ring")):
        a = traces(model, seed=42)
        save(key, chart(np.arange(len(a)), a.T, ("x", "t")))
    save("quickstart", jump_chart([[0, 2], [1, 0]], 1, 14))
    save("jump", jump_chart([[0, 2, 1], [1, 0, 2], [2, 1, 0]], 8, 11))
    # Exact current law for the homogeneous three-state ring in the rare-event lesson.
    k = np.arange(-9, 52)
    save("rare", chart(k, [skellam.pmf(k, 40, 20)], ("P", "n"), bars=True, colors=[VIOLET]))
    drive = np.linspace(.5, 3., 81)
    save("thermo", chart(drive, [[basic["ring_rates"](a)[1] for a in drive]],
                         ("σ", "a"), fill=True, colors=[TEAL]))
    t = np.linspace(0, 2, 120)
    save("memory", chart(t, [4*np.exp(-10*t)+.6*np.exp(-t), .6*np.exp(-t)], ("K", "t"), fill=True))
    x = basic["ou"](500, 256, .01, 2., 62)
    lag = np.arange(1, 151)
    save("noise", chart(lag, [[np.mean(x[:-k]*x[k:]) for k in lag], np.exp(-.02*lag)],
                        ("C", "τ"), colors=[VIOLET, TEAL]))
    x = sp.noise.generate("ou", samples=20000, rate=1., dt=.05, seed=90)
    f, power = sp.TimeSeries(x[:, 0], dt=.05).power_spectrum(segment=512)
    # Show the measured low-frequency spectrum on linear axes.
    keep = f <= 1.5
    save("analysis", chart(f[keep], [power[keep]], ("S", "f"), colors=[VIOLET], fill=True))
    chain = sp.metropolis_hastings(lambda x: -.5*x*x, 0., scale=1.5, burn_in=1000,
                                   samples=10000, seed=23)
    density, edges = np.histogram(chain.samples, bins=40, density=True)
    centers = (edges[1:]+edges[:-1])/2
    save("monte", chart(centers, [density], ("p", "x"), bars=True))
    x = sp.fast_langevin("underdamped", np.zeros(3), linear=-2, mass=2, gamma=2,
                         temperature=3, dt=.01, steps=2400, stride=10, seed=42)
    save("langevin", chart(x.t, x.x.T, ("x", "t"), colors=[BLUE, VIOLET, TEAL]))
    x = sp.brownian(500, dt=.01, diffusion=.75, dimensions=2, paths=2048, stride=10, seed=10)
    save("brownian", chart(x.t, [sp.msd(x.x), 3*x.t], ("r²", "t"), colors=[BLUE, RED]))
    x = sp.solve_sde(lambda x, t: .2*x, lambda x, t: .4*x, 1., dt=.005, steps=400,
                     paths=4, stride=2, method="milstein", diffusion_dx=lambda x, t: .4, seed=8)
    save("sde", chart(x.t, x.x.T, ("X", "t")))
    for key, fn, labels in (("scans", "diffusion_scan", ("D̂", "D")),
                            ("plotting", "energy_points", ("e", "T"))):
        x, values, error = np.array(list(basic[fn]())).T
        save(key, chart(x, [values], labels, points=True, errors=error, colors=[TEAL]))
    for key, settings in (("xy", [(240, "random"), (360, "random")]),
                          ("xy-study", [(240, "ordered"), (240, "random")])):
        curves = []
        for angle, start in settings:
            model = sp.NonreciprocalXY((16, 16), vision_angle=angle)
            r = sp.Langevin(model, temperature=.5, dt=.005).run(
                1200, initial=model.initial_state(start, seed=4), observables="magnetization",
                stride=10, seed=22)
            curves.append(r.series["magnetization"])
        save(key, chart(r.t, curves, ("m", "t"), colors=[BLUE, RED]))
