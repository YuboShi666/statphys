"""Method references and standalone invocations for the two teaching paths.

A method citation explains the physics. It never assigns the example code,
simulation parameters or random seeds to the authors of a paper.
"""


# Citation, contribution and persistent identifier.
REFERENCES = {
    "ssa": ("Gillespie (1977)", "direct simulation of reaction events", "10.1021/j100540a008"),
    "bm": ("Einstein (1905)", "diffusion law", "10.1002/andp.19053220806"),
    "ou": ("Gillespie (1996)", "exact Ornstein–Uhlenbeck sampling", "10.1103/PhysRevE.54.2084"),
    "baoab": ("Leimkuhler and Matthews (online 2012)", "BAOAB splitting", "10.1093/amrx/abs010"),
    "sde": ("Higham (2001)", "Euler and Milstein methods", "10.1137/S0036144500378302"),
    "gle": ("Baczewski and Bond (2013)", "positive Prony series", "10.1063/1.4815917"),
    "affine": ("Van Loan (1978)", "integrals of matrix exponentials", "10.1109/TAC.1978.1101743"),
    "mh": ("Hastings (1970)", "acceptance rule", "10.1093/biomet/57.1.97"),
    "mirror": ("Shi, Moessner, Alert and Bukov (2026)", "constrained Glauber Monte Carlo, Eq. (6) and Fig. 3",
               "10.1038/s41567-026-03317-0"),
    "xy": ("Loos et al. (2023)", "vision-cone XY model", "10.1103/PhysRevLett.130.198301"),
    "order": ("Kuramoto (1975)", "coupled phases", "10.1007/BFb0013365"),
    "flux": ("Schnakenberg (1976)", "currents and cycle affinities", "10.1103/RevModPhys.48.571"),
    "path": ("Lebowitz and Spohn (1999)", "irreversibility of path probabilities", "10.1023/A:1004589714161"),
    "tilt": ("Chetrite and Touchette (2015)", "conditioned Markov processes", "10.1007/s00023-014-0375-8"),
    "counts": ("Skellam (1946)", "difference of Poisson counts", "10.2307/2981372"),
    "psd": ("Welch (1967)", "averaged periodograms", "10.1109/TAU.1967.1161901"),
    "ess": ("Geyer (1992)", "initial sequence estimators", "10.1214/ss/1177011137"),
    "wolff": ("Wolff (1989)", "single-cluster updates", "10.1103/PhysRevLett.62.361"),
    "block": ("Flyvbjerg and Petersen (1989)", "blocking correlated data", "10.1063/1.457480"),
    "onsager": ("Onsager (1944)", "square Ising model", "10.1103/PhysRev.65.117"),
    "noise": ("Machlup (1954)", "random telegraph fluctuations", "10.1063/1.1721637"),
    "cov": ("Wood and Chan (1994)", "Gaussian process simulation", "10.2307/1390903"),
    "hawkes": ("Hawkes (1971)", "self-exciting events", "10.1093/biomet/58.1.83"),
    "leap": ("Gillespie (2001)", "tau-leaping", "10.1063/1.1378322"),
    "howse": ("Howse et al. (2007)", "Fig. 3 and Eq. (1)", "10.1103/PhysRevLett.99.048102"),
    "torus": ("Ferdinand and Fisher (1969)", "finite periodic lattice", "10.1103/PhysRev.185.832"),
    "bonds": ("Wolff (2008)", "Table 1, E(21)", "https://arxiv.org/abs/0808.3934v2"),
    "motor": ("Barato and Seifert (2015)", "Eq. (22)", "10.1103/PhysRevLett.114.158101"),
    "osc": ("Leimkuhler and Matthews (2013)", "Table I and Fig. 3", "https://arxiv.org/abs/1304.3269"),
    "seeds": ("NumPy", "parallel random streams", "https://numpy.org/doc/stable/reference/random/parallel.html"),
}

# Source inventory for every distributable example script. Entries are original
# StatPhys demonstrations unless an explicit data comparison is marked.
FILES = {
    "basic": ("Explicit implementations for the lessons below", "sde baoab ssa mirror"),
    "benchmark": ("Local timing experiment on a harmonic oscillator", "baoab"),
    "classical_noise": ("Compare telegraph and Gaussian phase factors and count jumps", "noise ou flux"),
    "compare": ("Enumerate a two-by-two magnet and check its sampled energy", "onsager block"),
    "compiled_force": ("Compare NumPy and JIT execution on a double-well chain", "sde"),
    "constrained_glauber": ("Mirror-constrained Glauber, Langevin and selfish XY dynamics", "mirror seeds"),
    "coupled_chain": ("Thermal second moments derived from ring normal modes", "baoab"),
    "coupled_memory": ("Coupled linear noise, fractional relaxation and bath discretization", "affine gle"),
    "custom_steps": ("Directional phase coupling with a wrapped Euler step", "order sde"),
    "event_currents": ("Event counts, tau-leap error and tilted currents", "hawkes leap tilt counts"),
    "gallery": ("Five demonstrations from the simulation gallery", "bm ou wolff xy baoab"),
    "high_dimension": ("Springs, memory, sparse and diagonal noise, MCMC and transport", "baoab gle sde mh leap ssa"),
    "paper_applications": ("Independent simulations and analytic predictions for four papers", "howse bonds torus motor osc"),
    "paths": ("Ring, free diffusion, relaxation and a Gaussian bridge conditioned on its endpoint", "baoab bm ou"),
    "phase": ("Finite-size temperature scans and Binder crossings", "wolff onsager block"),
    "physics": ("Reduced-unit ensemble identities, free walks and rate equations", "bm flux"),
    "process_gallery": ("Covariance, spectra, persistent walks and strong convergence", "cov psd sde"),
    "vision_cone": ("Reciprocal and directed snapshots with common noise", "xy"),
    "xy_study": ("Independent replicas with matched physical observation windows", "xy path seeds"),
}

# Each record gives the component functions, a runnable driver, what to compare
# and the method citations. The page builder extracts the functions from Python.
LESSONS = {
    "quickstart": ("direct_path", """path = direct_path([[0, 2], [1, 0]], 1000., 1)
dwell = np.diff(path.t, append=path.end)
print(np.bincount(path.states, weights=dwell)/path.end)""",
        "Weight each state by time, including the last incomplete dwell. Counting visits gives a different answer. Expect about one third and two thirds. The native and NumPy random streams differ.|把最后未结束的停留时间也算进去。按停留时长加权应接近 1/3 和 2/3，直接数访问次数会得出不同结果。原生内核和 NumPy 的随机流不同。", "ssa"),
    "brownian": ("free_paths", """x = free_paths(50, .1, .75, 2048, 10)
msd = np.mean(np.sum((x[-1]-x[0])**2, axis=1))
print(x.shape, msd/(4*5.))""",
        "Each saved interval spans ten steps. In two dimensions divide the mean squared displacement by four times the elapsed time. Both estimates should be close to 0.75 within sampling error.|每次保存跨越十步。二维均方位移除以总时间的四倍，两种估计应在抽样误差内接近 0.75。", "bm"),
    "langevin": ("baoab", """zero = np.zeros(2048)
for x, v in baoab(lambda x: -2*x, zero, zero, .01, 5000, 2., 2., 3., 42):
    pass
print(x.var(), v.var())""",
        "The update alternates half kicks, half drifts and one exact thermostat step. Equipartition predicts 1.5 for each variance. Compare ensemble moments because the C++ stream differs. Double the mass and check which variance changes.|半步受力、半步漂移和一次精确热浴更新构成一个完整步。能量均分预言两个方差都是 1.5。C++ 随机流不同，应比较系综统计量。试着把质量加倍，观察哪个方差改变。", "baoab"),
    "noise": ("ou", """x = ou(500, 256, .01, 2., 62)
print(np.mean(x[:-25]*x[25:]), np.exp(-.5))""",
        "Start from the stationary law. The path-major Gaussian array matches the packaged draw order. Check the full signal before comparing the lag-25 covariance with theory.|初值从平稳分布抽取。按轨迹排列高斯随机数，与封装接口的抽样顺序一致。先核对整段信号，再对照滞后 25 步的协方差。", "ou"),
    "sde": ("geometric", """x = geometric()
print(x.mean(), np.exp(.2*2))""",
        "The step takes a Wiener increment of variance dt. Its callbacks take time first. The high-level scalar solver takes state first. Replay the same increments and compare all 4,096 endpoints.|单步接口需要方差为 dt 的维纳增量，回调先传时间。上面的标量求解器先传状态。重放相同增量，核对 4096 个末态。", "sde"),
    "memory": ("embedded_bath", """x = embedded_bath()
print(x.mean(), x.var())""",
        "The two force modes start in thermal equilibrium. Advance by one saved interval using the full covariance Q. Check that the diagonal force damping is negative and that the long-time position variance approaches one. Different Gaussian factorizations need only match in law.|两个辅助力从热平衡抽样。每次用完整协方差 Q 推进一个保存间隔。检查辅助力的对角阻尼为负，长时间位置方差趋于 1。高斯分解方式不同，只需比较分布。", "gle affine"),
    "jump": ("direct_path", """r = [[0, 2, 1], [1, 0, 2], [2, 1, 0]]
path = direct_path(r, 100., 8)
pairs = np.zeros((3, 3), int)
np.add.at(pairs, (path.states[:-1], path.states[1:]), 1)
np.testing.assert_array_equal(pairs, path.counts())
print(pairs, path.occupation())""",
        "The waiting time uses the total exit rate. Select a destination in proportion to its rate. Verify directed counts on this path and check that the three residence fractions sum to one.|等待时间由总离开速率决定，再按各边的速率占比选择终点。在这条路径上核对有向跳数，再检查三个占据比例之和为 1。", "ssa flux"),
    "monte": ("gaussian_chain", """samples, acceptance = gaussian_chain()
print(samples.mean(), samples.var(), acceptance)
print(sp.TimeSeries(samples).effective_sample_size())""",
        "The proposal is symmetric. Store the old state again after a rejection. Compare every post-burn draw on the same stream. The effective sample size reflects serial correlation.|提议分布对称。拒绝后仍需再次记录原状态。用同一随机流逐个核对预热后的样本，有效样本量反映序列相关。", "mh ess"),
    "xy": ("xy_steps", """for angle in (240, 360):
    model = sp.NonreciprocalXY((16, 16), vision_angle=angle)
    initial = model.initial_state("random", seed=4)
    theta, averages = xy_steps(model, initial, .5, .005, 2000, 1000, 10, 22)
    print(angle, averages.round(4))""",
        "Update all sites together. Keep the unwrapped displacement for the Euler path ratio. Accumulate it on every post-burn step, while magnetization and absolute vortex charge use stride endpoints. The source motivates the interaction. These finite-time experiments and the path statistic are StatPhys examples.|所有格点同时更新。计算欧拉路径概率比时保留折回前的角位移。每个预热后的步都累积路径量，磁化和涡旋电荷绝对值只在采样点测量。文献提供相互作用背景，有限时间实验和路径量演示由本项目设计。", "xy sde path"),
    "thermo": ("ring_rates", """for a in (1, 2):
    j, sigma = ring_rates(a)
    print(a, j[0, 1], sigma, (a-1)*np.log(a))""",
        "Each state has one incoming edge of each rate, so the stationary law is uniform. Count each pair once. Equal rates give zero current and zero entropy production.|每个状态各有一条对应两种速率的入边，稳态分布均匀。每对边只计一次，正反速率相同时流和熵产生均为零。", "flux"),
    "rare": ("tilted_counts", """from scipy.stats import skellam
result = tilted_counts()
print(result.probability, result.sem, skellam.sf(69, 40, 20))""",
        "Here both rates are independent of position. Two independent Poisson clocks suffice. Reweight without self-normalization and compare against P(net ≥ 70). One SEM measures sampling uncertainty. This construction is specific to homogeneous rates.|两种速率均与位置无关，可分别用两个独立泊松时钟。直接按似然比加权，和净跳数至少为 70 的精确概率比较。SEM 只反映抽样误差。该简化依赖均匀速率。", "tilt counts"),
    "analysis": ("ou analyze", """x = ou(20000, 1, .05, 1., 90)[:, 0]
ac, f, power, ess = analyze(x, .05)
print(ac.round(3), round(ess), f[-1])""",
        "Compute the first lags by counting all available pairs. For the effective sample size, use a common denominator and stop at the first nonpositive pair sum. The Nyquist frequency is 10 cycles per unit time.|短滞后直接用可用样本对数归一化。计算有效样本量时采用共同分母，在第一组非正的相邻相关系数之和处截断。奈奎斯特频率为每单位时间 10 周。", "ou psd ess"),
    "scans": ("diffusion_scan", """for D, mean, sem in diffusion_scan():
    print(D, mean, sem)""",
        "Assign one child seed per replica in grid order. The error bar is the sample standard deviation of 12 independent diffusion estimates divided by √12. Reordering workers leaves the results unchanged.|按网格顺序为每个副本分配独立子种子。误差条是 12 个独立扩散系数估计的样本标准差除以 √12。改变线程调度不改变结果。", "bm seeds"),
    "plotting": ("energy_points", """import matplotlib.pyplot as plt
T, energy, error = np.array(list(energy_points())).T
with sp.paper_style():
    fig, ax = plt.subplots()
    ax.errorbar(T, energy, yerr=error, fmt="o-", label="$L=8$")
    ax.set(xlabel="Temperature", ylabel="Energy per spin")
    ax.legend()
    fig.savefig("energy-basic.pdf", bbox_inches="tight")
print(energy.round(3))""",
        "Construct the temperature loop and divide total energies by 64. Each error bar uses twenty 100-sample block means. Increase the block size to check residual correlation. Compare the numbers before styling the graph.|手写温度循环，总能量除以 64。每个误差条使用 20 个长度为 100 的分块均值。增大分块检查残余相关，先核对数字再调整图形。", "wolff block"),
    "plot-brownian": ("free_paths", """data = free_paths(800, .01, 1., 4, 25)
print(data.shape, sp.msd(data)[-1])""",
        "Check the shape (801, 4, 2), including the starting point. Native and NumPy walks differ even with the same seed. Increase the path count before comparing the final MSD with 32.|检查含初始点的形状 (801, 4, 2)。相同种子下原生内核与 NumPy 的轨迹也不同。增大轨迹数后再将末态均方位移与 32 比较。", "bm"),
    "plot-fluctuations": ("ou", """data = ou(360, 3, .015, 1.5, 12)
print(data.shape, data[:2])""",
        "Each column uses its own random draws. Keep the stationary initialization to replay the gallery series. Starting all paths at zero introduces a transient.|每列单独抽样，初值也要从平稳分布抽取才能重现图集。全零初态会引入瞬态。", "ou"),
    "plot-ising": ("wolff", """data = np.random.default_rng(10).choice([-1, 1], size=(64, 64))
rng = np.random.default_rng(3)
for _ in range(600+100):
    wolff(data, 2/np.log1p(np.sqrt(2)), rng)
print(data.shape, sp.ising_energy(data)/data.size)""",
        "One step flips one connected cluster. Failed bonds leave a site eligible through another neighbor. The cluster traversal order changes the random draws. Compare the distribution of energy over independent runs, never individual pixels.|一步翻转一个连通簇。一条边未激活时，仍可通过另一相邻格点加入。遍历顺序影响随机数消耗，应比较多次独立模拟的能量分布，单个像素无需相同。", "wolff onsager"),
    "plot-xy": ("xy_steps", """model = sp.NonreciprocalXY((32, 32), vision_angle=240)
initial = model.initial_state("random", seed=8)
data, averages = xy_steps(model, initial, .15, .005, 1400, 0, 100, 22)
print(data.shape, sp.observables.phase_order(data))""",
        "Read the first return value as the final field. Compare angles modulo 2π. Close to a hard cone boundary tiny changes can alter the active bonds. Test one step first.|第一个返回值为末态。比较角度时要考虑 2π 周期。靠近硬视锥边界时，微小误差也可能改变激活的键。先检查单步更新。", "xy sde path"),
    "plot-waves": ("baoab wave_frames", """data = wave_frames(.0005)
print(data.shape, data[0].max(), data[-1].max())""",
        "The two kicks use forces before and after the drift. Store every eighth step and include time zero. With the same Gaussian draws all 61 frames should agree.|两次速度更新分别使用漂移前后的力。每八步保存一次并包含初始帧。使用相同高斯随机数时，61 帧都应一致。", "baoab"),
    "ring": ("baoab pinned_ring", "print(pinned_ring())",
        "The loop discards 500 steps and updates two online moments at steps 550 through 1000. Check the neighbor product and mean square against the numbers above. Change the pinning to explore how the correlation length varies.|预热 500 步，在第 550 至 1000 步之间每 50 步更新两个在线均值。将相邻乘积和均方与上面核对，再改变局域势强度考察关联长度。", "baoab"),
}


def citations(keys):
    links = []
    for key in keys.split():
        author, role, source = REFERENCES[key]
        url = source if source.startswith("https:") else "https://doi.org/" + source
        links.append(f"`{author} — {role} <{url}>`__")
    return " · ".join(links)


PAPERS = {
    "glauber": ("embedded_energy mirror_delta glauber_loop", """model = sp.NonreciprocalXY((4, 4), vision_angle=306)
args = (model, .79, 12, .1, 42)
theta, m = glauber_loop(*args)
other, check = glauber_loop(*args, increment=sp.cone_delta_energy)
np.testing.assert_array_equal(theta, other)
np.testing.assert_array_equal(m, check)
print(m[-1])""",
                "On a tiny grid, replay the same proposals using the two-layer Hamiltonian and the reduced increment. "
                "The Python loop uses a different random stream from the native sampler."),
    "howse": ("colloid_msd", "print(colloid_msd(42))",
              "Draw translation before rotation to replay the packaged path with the same seed. The six values should agree to floating-point precision. For the published comparison average independent batches as described above."),
    "barato": ("motor_fano", "print(motor_fano(4, 42))",
               "The total rate is three, and each forward jump adds one quarter turn. This reduction assumes uniform rates. Compare independent batches with 0.75. The two simulators draw different paths."),
    "wolff": ("wolff", """rng = np.random.default_rng(42)
spins = rng.choice([-1, 1], size=(32, 32))
bonds = sp.OnlineMoments()
for i in range(7000):
    wolff(spins, 2/np.log1p(np.sqrt(2)), rng)
    if i >= 1000:
        bonds.update(-sp.ising_energy(spins)/(2*spins.size))
print(bonds.mean)""",
              "Grow and flip one cluster at a time. The example uses Wolff's 1989 spin update. The 2008 paper measures the same observable with a different sampler. Compare batch means. This Python loop takes longer than the native implementation."),
    "baoab": ("baoab", """x0 = np.zeros(2048)
values = sp.OnlineMoments()
for i, (x, v) in enumerate(baoab(lambda x: -x, x0, x0, .5, 400, 1., 1., 1., 42)):
    if i > 100 and i % 10 == 0:
        values.update(np.mean(x*x))
print(values.mean)""",
              "Measure positions every tenth step after discarding 100 steps. Independent implementations should recover a second moment near one. See the quickstart for a coupled ring."),
}


def source_markdown():
    """Generate the repository index from the same records as the website."""
    def links(keys):
        parts = []
        for key in keys.split():
            author, role, url = REFERENCES[key]
            if not url.startswith("https:"):
                url = "https://doi.org/" + url
            parts.append(f"[{author}, {role}]({url})")
        return " · ".join(parts)

    rows = [
        "# Example code and sources", "",
        "The scripts and teaching parameters are original StatPhys examples. The links identify",
        "methods and physical models. The [paper comparisons](../docs/applications/README.md)",
        "separately identify measured data, theoretical predictions and new simulations.", "",
        "## Start with a solver or build a loop", "",
        "Each [recipe](../docs/_data/recipes.json) or [gallery function](gallery.py) has a",
        "corresponding implementation in [basic.py](basic.py). Use the function names",
        "below to locate the individual steps. The [quickstart](../docs/en/quickstart.rst)",
        "uses the pinned ring. See [xy_study.py](xy_study.py) for an eight-condition scan.", "",
        "| Lesson | Functions in basic.py | Method sources |", "| --- | --- | --- |",
    ]
    for name, (calls, _, _, keys) in LESSONS.items():
        functions = ", ".join(f"`{fn}`" for fn in calls.split())
        rows.append(f"| {name} | {functions} | {links(keys)} |")
    rows += ["", "## Scripts", "", "| Script | Purpose | Sources |", "| --- | --- | --- |"]
    for name, (topic, keys) in FILES.items():
        rows.append(f"| [{name}.py]({name}.py) | {topic} | {links(keys)} |")
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    from pathlib import Path
    destination = Path(__file__).resolve().parents[2] / "examples/README.md"
    destination.write_text(source_markdown(), encoding="utf8")
